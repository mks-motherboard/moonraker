# Git Deployment implementation
#
# Copyright (C) 2021  Eric Callahan <arksine.code@gmail.com>
#
# This file may be distributed under the terms of the GNU GPLv3 license.

from __future__ import annotations
import asyncio
import copy
import os
import pathlib
import shutil
import re
import logging
import shlex
import tempfile
from contextlib import asynccontextmanager
from ...utils import ServerError
from .app_deploy import AppDeploy

# Annotation imports
from typing import (
    TYPE_CHECKING,
    AsyncIterator,
    Any,
    Tuple,
    Optional,
    Dict,
    List,
)
if TYPE_CHECKING:
    from ...confighelper import ConfigHelper
    from ...components import shell_command
    from .update_manager import CommandHelper
    from ..http_client import HttpClient

class GitDeploy(AppDeploy):
    _refresh_status: Optional[Dict[str, Any]] = None

    def __init__(self, config: ConfigHelper, cmd_helper: CommandHelper) -> None:
        super().__init__(config, cmd_helper, "Git Repo")
        self._configure_path(config)
        self._configure_virtualenv(config)
        self._configure_dependencies(config)
        self.origin: str = config.get('origin')
        self.moved_origin: Optional[str] = config.get('moved_origin', None)
        self.primary_branch = config.get("primary_branch", "master")
        self.repo = GitRepo(
            cmd_helper, self.path, self.name, self.origin,
            self.moved_origin, self.primary_branch, self.channel
        )

    async def initialize(self) -> Dict[str, Any]:
        storage = await super().initialize()
        self.repo.restore_state(storage)
        if (not self._is_valid or self.repo.git_status not in
                ("current", "update_available") or
                self.repo.prefer_gitee != is_china_timezone()):
            # Recheck failures and cached results from a different source order.
            self.last_refresh_time = 0.
        if not self.needs_refresh():
            self.repo.log_repo_info()
        return storage

    async def refresh(self) -> None:
        # Other repos can publish a result while this one is switching sources.
        # Publish only complete states, including the previous warnings/commits.
        self._refresh_status = copy.deepcopy(self.get_update_status())
        self.repo.checking_status = True
        try:
            await self._update_repo_state()
        except Exception:
            logging.exception("Error Refreshing git state")
        finally:
            self.repo.checking_status = False
            self._refresh_status = None

    async def _update_repo_state(self, need_fetch: bool = True) -> None:
        # Keep the last completed result visible while a slow fetch is pending.
        try:
            await self.repo.initialize(need_fetch=need_fetch)
        except Exception:
            self._is_valid = False
            self._save_state()
            raise
        # A debug deployment must also respect a detached HEAD, incompatible
        # history and unavailable beta tags when writing to the worktree.
        self._is_valid = self.repo.check_is_valid()
        self.log_info(f"Channel: {self.channel}, git status: {self.repo.git_status}")
        self._save_state()

    async def update(self) -> bool:
        await self.repo.wait_for_init()
        # Refresh before changing files: time zone, remotes and local changes
        # may have changed since the last status request.
        await self._update_repo_state()
        if not self._is_valid:
            raise self.log_exc(
                f"Update aborted, repository status: {self.repo.git_status}", False)
        if self.repo.is_dirty():
            raise self.log_exc(
                "Update aborted, repo has been modified", False)
        if self.repo.is_current():
            self.notify_status("Already up to date", is_complete=True)
            return False
        self.cmd_helper.notify_update_response(
            f"Updating Application {self.name}...")
        dep_info = await self._collect_dependency_info()
        await self._pull_repo()
        self.cmd_helper.check_update_allowed()
        await self._update_dependencies(dep_info)
        # Refresh local repo state
        await self._update_repo_state(need_fetch=False)
        self.cmd_helper.check_update_allowed()
        await self.restart_service()
        self.notify_status("Update Finished...", is_complete=True)
        return True

    async def recover(self,
                      hard: bool = False,
                      force_dep_update: bool = False
                      ) -> None:
        self.notify_status("Attempting Repo Recovery...")
        dep_info = await self._collect_dependency_info()
        self.cmd_helper.check_update_allowed()
        if hard:
            try:
                async with self.repo.clone():
                    await self._finish_recovery(dep_info, force_dep_update)
            except Exception:
                self._is_valid = False
                self._save_state()
                raise
        else:
            # Only explicit soft recovery may reset to a freshly checked ref.
            await self._update_repo_state()
            if (self.repo.git_status in ("ahead", "detached", "no_tag")
                    or (self.repo.diverged and
                        self.repo.git_remote in self.repo._backup_sources())):
                raise self.server.error(
                    f"Cannot reset repository: {self.repo.git_status}")
            self.notify_status("Resetting Git Repo...")
            self.cmd_helper.check_update_allowed()
            await self.repo.reset()
            await self._finish_recovery(dep_info, force_dep_update)
        self.notify_status("Reinstall Complete", is_complete=True)

    async def _finish_recovery(
        self, dep_info: Dict[str, Any], force_dep_update: bool
    ) -> None:
        await self._update_repo_state(need_fetch=False)
        if self.repo.is_dirty() or not self._is_valid:
            raise self.server.error(
                "Recovery attempt failed, repo state not pristine", 500)
        self.cmd_helper.check_update_allowed()
        await self._update_dependencies(dep_info, force=force_dep_update)
        self.cmd_helper.check_update_allowed()
        await self.restart_service()

    async def reinstall(self):
        # Clear the persistent storage prior to a channel swap.
        # After the next update is complete new data will be
        # restored.
        umdb = self.cmd_helper.get_umdb()
        await umdb.pop(self.name, None)
        await self.initialize()
        await self.recover(True, True)

    def get_update_status(self) -> Dict[str, Any]:
        if self._refresh_status is not None:
            return self._refresh_status
        status = super().get_update_status()
        status.update(self.repo.get_repo_status())
        return status

    def get_persistent_data(self) -> Dict[str, Any]:
        storage = super().get_persistent_data()
        storage.update(self.repo.get_persistent_data())
        return storage

    async def _pull_repo(self) -> None:
        self.notify_status("Updating Repo...")
        try:
            if self.repo.is_detached() or await self.repo.check_diverged():
                raise self.server.error(
                    "Repo has diverged or HEAD is detached; manual recovery required")
            self.cmd_helper.check_update_allowed()
            await self.repo.pull()
        except Exception as e:
            if self.repo.repo_corrupt:
                self._is_valid = False
                self._save_state()
                event_loop = self.server.get_event_loop()
                event_loop.delay_callback(
                    .2, self.cmd_helper.notify_update_refreshed
                )
            raise self.log_exc(str(e))

    async def _collect_dependency_info(self) -> Dict[str, Any]:
        pkg_deps = await self._read_system_dependencies()
        pyreqs = await self._read_python_reqs()
        npm_hash = await self._get_file_hash(self.npm_pkg_json)
        logging.debug(
            f"\nApplication {self.name}: Pre-update dependencies:\n"
            f"Packages: {pkg_deps}\n"
            f"Python Requirements: {pyreqs}"
        )
        return {
            "system_packages": pkg_deps,
            "python_modules": pyreqs,
            "npm_hash": npm_hash
        }

    async def _update_dependencies(
        self, dep_info: Dict[str, Any], force: bool = False
    ) -> None:
        packages = await self._read_system_dependencies()
        modules = await self._read_python_reqs()
        logging.debug(
            f"\nApplication {self.name}: Post-update dependencies:\n"
            f"Packages: {packages}\n"
            f"Python Requirements: {modules}"
        )
        if not force:
            packages = list(set(packages) - set(dep_info["system_packages"]))
            modules = list(set(modules) - set(dep_info["python_modules"]))
        logging.debug(
            f"\nApplication {self.name}: Dependencies to install:\n"
            f"Packages: {packages}\n"
            f"Python Requirements: {modules}\n"
            f"Force All: {force}"
        )
        if packages:
            await self._install_packages(packages)
        if modules:
            await self._update_python_requirements(self.python_reqs or modules)
        npm_hash: Optional[str] = dep_info["npm_hash"]
        ret = await self._check_need_update(npm_hash, self.npm_pkg_json)
        if force or ret:
            if self.npm_pkg_json is not None:
                self.notify_status("Updating Node Packages...")
                try:
                    await self.cmd_helper.run_cmd(
                        "npm ci --only=prod", notify=True, timeout=600.,
                        cwd=str(self.path))
                except Exception:
                    self.notify_status("Node Package Update failed")


GIT_ASYNC_TIMEOUT = 300.
GIT_CHECK_IDLE_TIMEOUT = 15.
GIT_ENV_VARS = {
    'GIT_HTTP_LOW_SPEED_LIMIT': "1000",
    'GIT_HTTP_LOW_SPEED_TIME': "20",
    'GIT_TERMINAL_PROMPT': "0"
}
MKS_PROJECTS = {
    "crowsnest": "crowsnest",
    "kiauh": "kiauh.sh",
    "klipper": "klippy/klippy.py",
    "KlipperScreen": "screen.py",
    "mainsail-config": "mainsail.cfg",
    "moonraker": "moonraker/server.py",
    "moonraker-obico": "moonraker_obico/app.py",
}
MKS_HOSTS = {"origin": "github.com", "gitee": "gitee.com"}
CHINA_TIMEZONES = {
    "Asia/Shanghai", "Asia/Urumqi", "PRC", "Asia/Chongqing",
    "Asia/Chungking", "Asia/Harbin", "Asia/Kashgar", "Asia/Beijing",
    "China Standard Time",
}
GIT_MAX_LOG_CNT = 100
GIT_LOG_FMT = (
    "\"sha:%H%x1Dauthor:%an%x1Ddate:%ct%x1Dsubject:%s%x1Dmessage:%b%x1E\""
)
GIT_REF_FMT = (
    "'%(if)%(*objecttype)%(then)%(*objecttype) %(*objectname)"
    "%(else)%(objecttype) %(objectname)%(end) %(refname)'"
)


def is_china_timezone() -> bool:
    """Use the host's named zone. Neither CST nor UTC+8 identifies China."""
    zone = os.environ.get("TZ", "").strip().lstrip(":")
    if not zone or zone == "/etc/localtime":
        # timedatectl updates this link even when /etc/timezone is stale.
        try:
            zone = os.readlink("/etc/localtime").rpartition("/zoneinfo/")[2]
        except OSError:
            zone = ""
        if not zone:
            try:
                zone = pathlib.Path("/etc/timezone").read_text(
                    encoding="utf-8").strip()
            except (OSError, UnicodeError):
                return False
    zone = zone.rsplit("/zoneinfo/", 1)[-1]
    if zone.startswith(("posix/", "right/")):
        zone = zone.split("/", 1)[1]
    return zone in CHINA_TIMEZONES


class GitRepo:
    tag_r = re.compile(r"(v?\d+(?:\.\d+){1,2}(-(alpha|beta)(\.\d+)?)?)(-\d+)?")
    def __init__(self,
                 cmd_helper: CommandHelper,
                 git_path: pathlib.Path,
                 alias: str,
                 origin_url: str,
                 moved_origin_url: Optional[str],
                 primary_branch: str,
                 channel: str
                 ) -> None:
        self.server = cmd_helper.get_server()
        self.cmd_helper = cmd_helper
        self.alias = alias
        self.git_path = git_path
        self.checking_status = False
        git_dir = git_path.parent
        git_base = git_path.name
        self.origin_url = origin_url
        if not self.origin_url.endswith(".git"):
            self.origin_url += ".git"
        self.moved_origin_url = moved_origin_url
        self.primary_branch = primary_branch
        self.recovery_message = \
            f"""
            Manually restore via SSH with the following commands:
            sudo service {self.alias} stop
            cd {git_dir}
            rm -rf {git_base}
            git clone {self.origin_url}
            sudo service {self.alias} start
            """

        self.repo_warnings: List[str] = []
        self.init_evt: Optional[asyncio.Event] = None
        self.initialized: bool = False
        self.git_operation_lock = asyncio.Lock()
        self.fetch_timeout_handle: Optional[asyncio.Handle] = None
        self.fetch_input_recd: bool = False
        self.is_beta = channel == "beta"

    def _mks_project(self) -> Optional[str]:
        names = (self.alias.lower(), self.git_path.name.lower())
        return next((p for name in names for p in MKS_PROJECTS
                     if p.lower() == name), None)

    def _backup_sources(self) -> Dict[str, str]:
        project = self._mks_project()
        if project is None:
            return {}
        return {f"{name}_backup": f"https://{host}/mks-motherboard/{project}"
                for name, host in MKS_HOSTS.items()}

    def _source_order(self, remotes: List[str]) -> List[str]:
        self.prefer_gitee = is_china_timezone()
        preferred = ("gitee", "origin") if self.prefer_gitee else ("origin", "gitee")
        candidates = []
        backups = self._backup_sources()
        for name in preferred:
            if backups:
                candidates.append(f"{name}_backup")
            if name in remotes:
                candidates.append(name)
        return candidates

    async def _select_remote(self, need_fetch: bool) -> None:
        # Keep the branch tracking configuration intact.
        remotes = (await self.remote("")).splitlines()
        previous_remote = self.git_remote
        tracked = previous_remote
        candidates = []
        if not remotes or set(remotes).intersection(MKS_HOSTS):
            candidates = self._source_order(remotes)
        elif not self.head_detached:
            try:
                tracked = await self.get_config_item(
                    f"branch.{self.git_branch}.remote")
            except self.cmd_helper.scmd_error as err:
                if err.return_code != 1:
                    raise
                tracked = "?"
        backups = self._backup_sources()
        if not candidates and tracked in remotes:
            candidates.append(tracked)
        if not need_fetch and previous_remote in candidates:
            # The post-update refresh must keep the source just used by pull.
            candidates = [previous_remote]
        else:
            need_fetch = True
        if not candidates:
            self.git_remote = self.upstream_url = self.recovery_url = "?"
            raise self.server.error(
                f"Git Repo {self.alias}: No valid git remote detected")

        # A diverged source may be used for explicit soft recovery, never for
        # automatic updates. Try the other configured source first.
        diverged_source: Optional[Tuple[str, str]] = None
        self._sources_unavailable = False
        last_error: Optional[Exception] = None
        seen = set()
        for remote in candidates:
            self.git_remote = remote
            try:
                self.upstream_url = backups.get(remote) or await self.remote(
                    f"get-url {shlex.quote(remote)}")
                url = re.sub(r"(?:\.git)?/$|\.git$", "", self.upstream_url)
                if url in seen:
                    continue
                seen.add(url)
                # A Gitee mirror is intentional; do not rewrite its URL.
                moved = (not backups and remote == "origin" and
                         await self._check_moved_origin())
                if need_fetch or moved:
                    await self.fetch()
                if not await self._has_remote_branch():
                    raise self.server.error(
                        f"Remote branch {remote}/{self.git_branch} not found")
                if remote in backups:
                    project = self.upstream_url.rsplit("/", 1)[1]
                    marker = MKS_PROJECTS[project]
                    async with self.git_operation_lock:
                        await self._run_git_cmd(
                            f"cat-file -e refs/remotes/{remote}/{self.git_branch}:{marker}",
                            retries=1)
                if not await self.check_diverged():
                    break
                if diverged_source is None or (
                        diverged_source[0] in backups and remote not in backups):
                    diverged_source = (remote, self.upstream_url)
                logging.info(f"Git Repo {self.alias}: "
                             f"{remote}/{self.git_branch} has diverged")
            except ServerError as err:
                if self.repo_corrupt:
                    raise
                last_error = err
                logging.info(f"Git Repo {self.alias}: "
                             f"Update source {remote} unavailable")
        else:
            if diverged_source is None:
                self._sources_unavailable = True
                raise self.server.error(
                    f"Git Repo {self.alias}: No usable update source") from last_error
            self.git_remote, self.upstream_url = diverged_source
        # Retain the canonical origin for explicit hard recovery when present.
        self.recovery_url = self.upstream_url
        if "origin" in remotes and self.git_remote != "origin":
            try:
                self.recovery_url = await self.remote("get-url origin")
            except ServerError:
                logging.info(f"Git Repo {self.alias}: Cannot read origin URL")
        logging.info(f"Git Repo {self.alias}: Update source "
                     f"{self.git_remote}/{self.git_branch}")

    async def _has_remote_branch(self) -> bool:
        async with self.git_operation_lock:
            try:
                await self._run_git_cmd(
                    f"show-ref --verify --quiet refs/remotes/{self.git_remote}/{self.git_branch}",
                    retries=1)
            except self.cmd_helper.scmd_error as err:
                if err.return_code == 1:
                    return False
                raise
        return True

    def restore_state(self, storage: Dict[str, Any]) -> None:
        self.git_status: str = storage.get("git_status", "invalid")
        self.prefer_gitee: Optional[bool] = storage.get("prefer_gitee")
        self._sources_unavailable = False
        self.valid_git_repo: bool = storage.get('repo_valid', False)
        self.git_owner: str = storage.get('git_owner', "?")
        self.git_repo_name: str = storage.get('git_repo_name', "?")
        self.git_remote: str = storage.get('git_remote', "?")
        self.git_branch: str = storage.get('git_branch', "?")
        self.current_version: str = storage.get('current_version', "?")
        self.upstream_version: str = storage.get('upstream_version', "?")
        self.current_commit: str = storage.get('current_commit', "?")
        self.upstream_commit: str = storage.get('upstream_commit', "?")
        self.upstream_url: str = storage.get('upstream_url', "?")
        self.recovery_url: str = storage.get(
            'recovery_url',
            self.upstream_url if self.git_remote == "origin" else "?"
        )
        self.full_version_string: str = storage.get('full_version_string', "?")
        self.branches: List[str] = storage.get('branches', [])
        self.dirty: bool = storage.get('dirty', False)
        self.head_detached: bool = storage.get('head_detached', False)
        self.git_messages: List[str] = storage.get('git_messages', [])
        self.commits_behind: List[Dict[str, Any]] = storage.get(
            'commits_behind', [])
        self.diverged: bool = storage.get("diverged", False)
        self.repo_corrupt: bool = storage.get('corrupt', False)
        # self._check_warnings()

    def get_persistent_data(self) -> Dict[str, Any]:
        return {
            'git_status': self.git_status,
            'prefer_gitee': self.prefer_gitee,
            'repo_valid': self.valid_git_repo,
            'git_owner': self.git_owner,
            'git_repo_name': self.git_repo_name,
            'git_remote': self.git_remote,
            'git_branch': self.git_branch,
            'current_version': self.current_version,
            'upstream_version': self.upstream_version,
            'current_commit': self.current_commit,
            'upstream_commit': self.upstream_commit,
            'upstream_url': self.upstream_url,
            'recovery_url': self.recovery_url,
            'full_version_string': self.full_version_string,
            'branches': self.branches,
            'dirty': self.dirty,
            'head_detached': self.head_detached,
            'git_messages': self.git_messages,
            'commits_behind': self.commits_behind,
            'diverged': self.diverged,
            'corrupt': self.repo_corrupt
        }

    async def initialize(self, need_fetch: bool = True) -> None:
        if self.init_evt is not None:
            # No need to initialize multiple requests
            await self.init_evt.wait()
            if self.initialized:
                return
        self.initialized = False
        self.init_evt = asyncio.Event()
        self._sources_unavailable = False
        self.git_messages.clear()
        try:
            await self.update_repo_status()
            self._verify_repo()
            await self._select_remote(need_fetch)

            # Populate list of current branches
            blist = await self.list_branches()
            self.branches = []
            for branch in blist:
                branch = branch.strip()
                if branch[0] == "*":
                    branch = branch[2:]
                if branch[0] == "(":
                    continue
                self.branches.append(branch)

            # Parse GitHub Owner from URL
            owner_match = re.match(r"https?://[^/]+/([^/]+)", self.upstream_url)
            self.git_owner = "?"
            if owner_match is not None:
                self.git_owner = owner_match.group(1)

            # Parse GitHub Repository Name from URL
            repo_match = re.match(r".*\/([^\.]*).*", self.upstream_url)
            self.git_repo_name = "?"
            if repo_match is not None:
                self.git_repo_name = repo_match.group(1)
            self.current_commit = await self.rev_parse("HEAD")
            git_desc = await self.describe(
                "--always --tags --long --dirty")
            self.full_version_string = git_desc.strip()
            self.dirty = git_desc.endswith("dirty")
            if self.is_beta:
                await self._get_beta_versions(git_desc)
            else:
                await self._get_dev_versions(git_desc)

            # Get Commits Behind
            self.commits_behind = []
            self.diverged = False
            if self.head_detached:
                self.git_status = "detached"
            elif self.upstream_commit == "?":
                self.git_status = "no_tag"
            elif self.is_current():
                self.git_status = "current"
            elif await self._is_ancestor("HEAD", self.upstream_commit):
                self.git_status = "update_available"
            elif await self._is_ancestor(self.upstream_commit, "HEAD"):
                self.git_status = "ahead"
            else:
                self.diverged = True
                self.git_status = "diverged"
            if self.dirty and self.git_status in ("current", "update_available"):
                self.git_status = "dirty"
            cbh = await self.get_commits_behind()
            if cbh:
                tagged_commits = await self.get_tagged_commits()
                debug_msg = '\n'.join([f"{k}: {v}" for k, v in
                                       tagged_commits.items()])
                logging.debug(f"Git Repo {self.alias}: Tagged Commits\n"
                              f"{debug_msg}")
                for i, commit in enumerate(cbh):
                    tag = tagged_commits.get(commit['sha'], None)
                    if i < 30 or tag is not None:
                        commit['tag'] = tag
                        self.commits_behind.append(commit)
            # self._check_warnings()
            self.log_repo_info()
        except Exception:
            if self.repo_corrupt:
                self.git_status = "corrupt"
            elif self.valid_git_repo and self.head_detached:
                self.git_status = "detached"
            elif self._sources_unavailable:
                self.git_status = "unavailable"
            else:
                self.git_status = "invalid"
            self.upstream_commit = self.upstream_version = "?"
            self.commits_behind = []
            logging.exception(f"Git Repo {self.alias}: Initialization failure")
            raise
        else:
            self.initialized = True
            # If no exception was raised assume the repo is not corrupt
            self.repo_corrupt = False
        finally:
            self.init_evt.set()
            self.init_evt = None

    async def _check_moved_origin(self) -> bool:
        detected_origin = self.upstream_url.lower().strip()
        if not detected_origin.endswith(".git"):
            detected_origin += ".git"
        if (
            self.server.is_debug_enabled() or
            not detected_origin.startswith("http") or
            detected_origin == self.origin_url.lower()
        ):
            # Skip the moved origin check if:
            #  Repo Debug is enabled
            #  The detected origin url is not http(s)
            #  The detected origin matches the expected origin url
            return False
        moved = False
        client: HttpClient = self.server.lookup_component("http_client")
        check_url = detected_origin[:-4]
        logging.info(
            f"Git repo {self.alias}: Performing moved origin check - "
            # f"{check_url}"
        )
        resp = await client.get(check_url, enable_cache=False)
        if not resp.has_error():
            final_url = resp.final_url.lower()
            if not final_url.endswith(".git"):
                final_url += ".git"
            logging.debug(f"Git repo {self.alias}: Resolved url - {final_url}")
            if final_url == self.origin_url.lower():
                logging.info(
                    f"Git Repo {self.alias}: Moved Repo Detected, Moving "
                    f"from {self.upstream_url} to {self.origin_url}")
                moved = True
                await self.remote(
                    f"set-url {self.git_remote} {self.origin_url}")
                self.upstream_url = self.origin_url
                if self.moved_origin_url is not None:
                    moved_origin = self.moved_origin_url.lower().strip()
                    if not moved_origin.endswith(".git"):
                        moved_origin += ".git"
                    if moved_origin != detected_origin:
                        self.server.add_warning(
                            f"Git Repo {self.alias}: Origin URL does not "
                            "not match configured 'moved_origin'option. "
                            f"Expected: {detected_origin}"
                        )
        else:
            logging.debug(f"Move Request Failed: {resp.error}")
        return moved

    async def _get_dev_versions(self, current_version: str) -> None:
        self.upstream_commit = await self.rev_parse(
            f"{self.git_remote}/{self.git_branch}")
        upstream_version = await self.describe(
            f"{self.git_remote}/{self.git_branch} "
            "--always --tags --long")
        # Get the latest tag as a fallback for shallow clones
        commit, tag = await self._parse_latest_tag()
        # Parse Version Info
        versions: List[str] = []
        for ver in [current_version, upstream_version]:
            tag_version = "?"
            ver_match = self.tag_r.match(ver)
            if ver_match:
                tag_version = ver_match.group()
            elif tag != "?":
                if len(versions) == 0:
                    count = await self.rev_list(f"{tag}..HEAD --count")
                    full_ver = f"{tag}-{count}-g{ver}-shallow"
                    self.full_version_string = full_ver
                else:
                    count = await self.rev_list(
                        f"{tag}..{self.upstream_commit} --count")
                tag_version = f"{tag}-{count}"
            versions.append(tag_version)
        self.current_version, self.upstream_version = versions

    async def _get_beta_versions(self, current_version: str) -> None:
        self.upstream_commit, self.upstream_version = await self._parse_latest_tag()
        match = self.tag_r.match(current_version)
        self.current_version = match.group(1) if match else "?"

    async def _parse_latest_tag(self) -> Tuple[str, str]:
        async with self.git_operation_lock:
            tags = await self._run_git_cmd(
                f"for-each-ref --merged={self.git_remote}/{self.git_branch} "
                "--format='%(refname:short)' refs/tags")
        tag = self._best_tag(tags)
        if not tag:
            return "?", "?"
        commit = await self.rev_parse(f"refs/tags/{tag}^{{commit}}")
        return commit, tag

    def _best_tag(self, tags: str) -> Optional[str]:
        valid = (t for t in tags.splitlines() if self.tag_r.fullmatch(t))
        return max(valid, key=self._convert_semver, default=None)

    async def wait_for_init(self) -> None:
        if self.init_evt is not None:
            await self.init_evt.wait()
            if not self.initialized:
                raise self.server.error(
                    f"Git Repo {self.alias}: Initialization failure")

    async def update_repo_status(self) -> bool:
        async with self.git_operation_lock:
            self.valid_git_repo = False
            if not self.git_path.joinpath(".git").exists():
                logging.info(
                    f"Git Repo {self.alias}: path '{self.git_path}'"
                    " is not a valid git repo")
                return False
            await self._wait_for_lock_release()
            retries = 3
            while retries:
                self.git_messages.clear()
                try:
                    resp: Optional[str] = await self._run_git_cmd(
                        "status -u no", retries=1,
                        env=dict(os.environ, LC_ALL="C"))
                except Exception:
                    retries -= 1
                    resp = None
                    # Attempt to recover from "loose object" error
                    if retries and self.repo_corrupt:
                        if not await self._repair_loose_objects():
                            # Since we are unable to recover, immediately
                            # return
                            return False
                else:
                    break
            if resp is None:
                return False
            resp = resp.strip().split('\n', 1)[0]
            self.head_detached = resp.startswith("HEAD detached")
            branch_info = resp.split()[-1]
            if self.head_detached:
                bparts = branch_info.split("/", 1)
                if len(bparts) == 2:
                    self.git_remote, self.git_branch = bparts
                else:
                    if self.git_remote == "?":
                        msg = "Resolve by manually checking out" \
                            " a branch via SSH."
                    else:
                        msg = "Defaulting to previously tracked " \
                            f"{self.git_remote}/{self.git_branch}."
                    logging.info(
                        f"Git Repo {self.alias}: HEAD detached on untracked "
                        f"commit {branch_info}. {msg}")
            else:
                self.git_branch = branch_info
            self.valid_git_repo = True
            return True

    async def _is_ancestor(self, older: str, newer: str) -> bool:
        async with self.git_operation_lock:
            try:
                await self._run_git_cmd(
                    f"merge-base --is-ancestor {older} {newer}", retries=1)
            except self.cmd_helper.scmd_error as err:
                if err.return_code == 1:
                    return False
                raise
            return True

    async def check_diverged(self) -> bool:
        self._verify_repo(check_remote=True)
        return not self.head_detached and not await self._is_ancestor(
            "HEAD", f"refs/remotes/{self.git_remote}/{self.git_branch}")

    def log_repo_info(self) -> None:
        warnings = ""
        if self.repo_warnings:
            warnings = "\nRepo Warnings:\n"
            warnings += '\n'.join([f"  {warn}" for warn in self.repo_warnings])
        logging.info(
            f"Git Repo {self.alias} Detected:\n"
            f"Owner: {self.git_owner}\n"
            f"Repository Name: {self.git_repo_name}\n"
            f"Path: {self.git_path}\n"
            f"Remote: {self.git_remote}\n"
            f"Branch: {self.git_branch}\n"
            # f"Remote URL: {self.upstream_url}\n"
            # f"Recovery URL: {self.recovery_url}\n"
            f"Current Commit SHA: {self.current_commit}\n"
            f"Upstream Commit SHA: {self.upstream_commit}\n"
            f"Current Version: {self.current_version}\n"
            f"Upstream Version: {self.upstream_version}\n"
            f"Is Dirty: {self.dirty}\n"
            f"Is Detached: {self.head_detached}\n"
            f"Commits Behind: {len(self.commits_behind)}\n"
            f"Diverged: {self.diverged}"
            f"{warnings}"
        )

    def _check_warnings(self) -> None:
        if self.upstream_url == "?":
            self.repo_warnings.append("Failed to detect repo url")
            return
        self.repo_warnings.clear()
        upstream_url = self.upstream_url.lower()
        if upstream_url[-4:] != ".git":
            upstream_url += ".git"
        if upstream_url != self.origin_url.lower():
            self.repo_warnings.append("Unofficial remote url: not displayed")
        if self.git_branch != self.primary_branch or self.git_remote != "origin":
            self.repo_warnings.append(
                "Repo not on offical remote/branch, expected: "
                f"origin/{self.primary_branch}, detected: "
                f"{self.git_remote}/{self.git_branch}")
        if self.head_detached:
            self.repo_warnings.append("Detached HEAD detected")
        if self.diverged:
            self.repo_warnings.append("Repo has diverged from remote")

    def check_is_valid(self):
        return (self.initialized and self.valid_git_repo and
                self.git_remote != "?" and not self.head_detached and
                self.git_status in ("current", "update_available", "dirty") and
                not self.diverged and self.upstream_commit != "?")

    def _verify_repo(self, check_remote: bool = False) -> None:
        if not self.valid_git_repo:
            raise self.server.error(
                f"Git Repo {self.alias}: repo not initialized")
        if check_remote:
            if self.git_remote == "?":
                raise self.server.error(
                    f"Git Repo {self.alias}: No valid git remote detected")

    async def reset(self) -> None:
        if self.git_remote == "?" or self.git_branch == "?":
            raise self.server.error("Cannot reset, unknown remote/branch")
        async with self.git_operation_lock:
            if (not self.initialized or self.upstream_commit == "?"
                    or self.git_status in ("ahead", "detached", "no_tag")):
                raise self.server.error("No verified recovery commit")
            reset_cmd = f"reset --hard {self.upstream_commit}"
            await self._run_git_cmd(reset_cmd, retries=2)
            self.repo_corrupt = False

    async def fetch(self) -> None:
        self._verify_repo(check_remote=True)
        # Override legacy configurations mapping gitee into origin/*. Keep
        # refs isolated without changing the user's .git/config.
        source = self._backup_sources().get(self.git_remote, self.git_remote)
        refspec = f"+refs/heads/*:refs/remotes/{self.git_remote}/*"
        async with self.git_operation_lock:
            await self._run_git_cmd_async(
                f"fetch {shlex.quote(source)} --prune --progress "
                f"--refmap= {shlex.quote(refspec)}", retries=1)

    async def clean(self) -> None:
        self._verify_repo()
        async with self.git_operation_lock:
            await self._run_git_cmd("clean -d -f", retries=2)

    async def pull(self) -> None:
        self._verify_repo()
        if not self.check_is_valid() or self.dirty:
            raise self.server.error(
                f"Git Repo {self.alias}: Cannot update, status {self.git_status}")
        async with self.git_operation_lock:
            # Both channels integrate exactly the commit already fetched and
            # verified. Another pull could use a legacy fetch refspec or a
            # branch tip different from the one shown in update status.
            await self._run_git_cmd(f"merge --ff-only {self.upstream_commit}",
                                    timeout=300., retries=1)

    async def list_branches(self) -> List[str]:
        self._verify_repo()
        async with self.git_operation_lock:
            resp = await self._run_git_cmd("branch --list")
            return resp.strip().split("\n")

    async def remote(self, command: str) -> str:
        self._verify_repo()
        async with self.git_operation_lock:
            resp = await self._run_git_cmd(
                f"remote {command}")
            return resp.strip()

    async def describe(self, args: str = "") -> str:
        self._verify_repo()
        async with self.git_operation_lock:
            resp = await self._run_git_cmd(f"describe {args}".strip())
            return resp.strip()

    async def rev_parse(self, args: str = "") -> str:
        self._verify_repo()
        async with self.git_operation_lock:
            resp = await self._run_git_cmd(f"rev-parse {args}".strip())
            return resp.strip()

    async def rev_list(self, args: str = "") -> str:
        self._verify_repo()
        async with self.git_operation_lock:
            resp = await self._run_git_cmd(f"rev-list {args}".strip())
            return resp.strip()

    async def get_config_item(self, item: str) -> str:
        self._verify_repo()
        async with self.git_operation_lock:
            resp = await self._run_git_cmd(f"config --get {item}", retries=1)
            return resp.strip()

    async def checkout(self, branch: Optional[str] = None) -> None:
        self._verify_repo()
        async with self.git_operation_lock:
            if branch is None:
                if self.is_beta:
                    branch = self.upstream_commit
                else:
                    branch = f"{self.git_remote}/{self.git_branch}"
            await self._run_git_cmd(f"checkout -q {branch}")

    async def run_fsck(self) -> None:
        async with self.git_operation_lock:
            await self._run_git_cmd("fsck --full", timeout=300., retries=1)

    async def _recovery_sources(self) -> Dict[str, str]:
        # Hard recovery must still work when status or object traversal fails.
        remotes: Dict[str, str] = {}
        if self.git_path.joinpath(".git").exists():
            for name in MKS_HOSTS:
                try:
                    url = await self._run_git_cmd(
                        f"remote get-url {name}", retries=1)
                except ServerError:
                    continue
                if url.strip():
                    remotes[name] = url.strip()
        if not remotes and self.recovery_url != "?":
            remotes["origin"] = self.recovery_url
        if not remotes and not self._mks_project():
            remotes["origin"] = self.origin_url
        return remotes

    async def _stage_recovery(
        self, path: pathlib.Path, branch: str, name: str, url: str,
        remotes: Dict[str, str]
    ) -> None:
        # Never reuse a partially cloned candidate or validate against refs
        # left behind in the broken working tree.
        primary = name.split("_", 1)[0]
        quoted = shlex.quote(str(path))
        cmd = (f"clone --origin {primary} --branch {shlex.quote(branch)} "
               f"-- {shlex.quote(url)} {quoted}")
        await self._run_git_cmd_async(cmd, 1, False, False)

        async def staged_git(args: str) -> str:
            return (await self.cmd_helper.run_cmd_with_response(
                f"git -C {quoted} {args}", retries=1, timeout=60.)).strip()

        if await staged_git("symbolic-ref HEAD") != f"refs/heads/{branch}":
            raise self.server.error("Unexpected recovery branch")
        if self.is_beta:
            tags = await staged_git(
                "for-each-ref --merged=HEAD --format='%(refname:short)' refs/tags")
            tag = self._best_tag(tags)
            if not tag:
                raise self.server.error("No beta release tag on recovery branch")
            await staged_git(f"reset --hard refs/tags/{tag}")
        project = self._mks_project()
        if project is not None:
            marker = MKS_PROJECTS[project]
            if (await staged_git(f"cat-file -t HEAD:{marker}") != "blob"
                    or not path.joinpath(marker).is_file()):
                raise self.server.error("Wrong recovery project")
        if await staged_git("status --porcelain -uno"):
            raise self.server.error("Recovery checkout is not clean")

        # Retain both configured primary URLs even when a backup was used.
        # Move the backup's tracking ref out of the primary's namespace.
        if name != primary:
            ref = shlex.quote(f"refs/remotes/{primary}/{branch}")
            backup_ref = shlex.quote(f"refs/remotes/{name}/{branch}")
            await staged_git(f"update-ref {backup_ref} {ref}")
            if remotes:
                await staged_git(f"remote remove {primary}")
        for remote, source in remotes.items():
            if name != remote:
                await staged_git(f"remote add {remote} {shlex.quote(source)}")
        if name != primary and remotes:
            # A backup from the other host must not create a new primary.
            tracked = primary if primary in remotes else next(iter(remotes))
            await staged_git(
                f"config {shlex.quote('branch.' + branch + '.remote')} {tracked}")
            await staged_git(
                f"config {shlex.quote('branch.' + branch + '.merge')} "
                f"{shlex.quote('refs/heads/' + branch)}")

    @asynccontextmanager
    async def clone(self) -> AsyncIterator[None]:
        """Swap only a validated checkout. Roll back a failed recovery."""
        previous = self.get_persistent_data()
        root = pathlib.Path(tempfile.mkdtemp(
            prefix=f".{self.git_path.name}_recovery_", dir=str(self.git_path.parent)))
        original = root / "original"
        event_loop = self.server.get_event_loop()
        completed = False
        try:
            async with self.git_operation_lock:
                remotes = await self._recovery_sources()
                sources = {**remotes, **self._backup_sources()}
                branch = self.primary_branch
                if self.git_branch != "?" and not self.head_detached:
                    branch = self.git_branch
                seen = set()
                for name in self._source_order(list(remotes)):
                    url = sources[name]
                    key = re.sub(r"(?:\.git)?/$|\.git$", "", url)
                    if key in seen:
                        continue
                    seen.add(key)
                    self.cmd_helper.check_update_allowed()
                    stage = root / name
                    try:
                        await self._stage_recovery(stage, branch, name, url, remotes)
                    except ServerError:
                        logging.info(f"Git Repo {self.alias}: recovery "
                                     f"source {name} failed validation or clone")
                        continue
                    break
                else:
                    raise self.server.error("No usable recovery source")

                self.cmd_helper.check_update_allowed()
                if self.git_path.exists():
                    self.git_path.rename(original)
                try:
                    stage.rename(self.git_path)
                except BaseException:
                    if original.exists():
                        original.rename(self.git_path)
                    raise
                self.repo_corrupt = False
                self.git_remote = name
            try:
                yield
            except BaseException:
                self.git_path.rename(stage)
                if original.exists():
                    original.rename(self.git_path)
                self.restore_state(previous)
                self.initialized = False
                raise
            completed = True
        finally:
            # Never remove the only remaining copy if rollback itself fails.
            if completed or not original.exists():
                try:
                    await event_loop.run_in_thread(shutil.rmtree, root)
                except OSError:
                    logging.exception("Unable to clean Git recovery staging area")
            else:
                logging.error(f"Original Git checkout retained at {original}")

    async def get_commits_behind(self) -> List[Dict[str, Any]]:
        self._verify_repo()
        if self.is_current() or self.upstream_commit == "?":
            return []
        async with self.git_operation_lock:
            if self.is_beta:
                ref = self.upstream_commit
            else:
                ref = f"{self.git_remote}/{self.git_branch}"
            resp = await self._run_git_cmd(
                f"log {self.current_commit}..{ref} "
                f"--format={GIT_LOG_FMT} --max-count={GIT_MAX_LOG_CNT}")
            commits_behind: List[Dict[str, Any]] = []
            for log_entry in resp.split('\x1E'):
                log_entry = log_entry.strip()
                if not log_entry:
                    continue
                log_items = [li.strip() for li in log_entry.split('\x1D')
                             if li.strip()]
                cbh = [li.split(':', 1) for li in log_items]
                commits_behind.append(dict(cbh))  # type: ignore
            return commits_behind

    async def get_tagged_commits(self) -> Dict[str, Any]:
        self._verify_repo()
        async with self.git_operation_lock:
            resp = await self._run_git_cmd(
                "for-each-ref --count=10 --sort='-creatordate' "
                f"--format={GIT_REF_FMT} 'refs/tags'")
            tagged_commits: Dict[str, Any] = {}
            for line in resp.split('\n'):
                parts = line.strip().split()
                if len(parts) != 3 or parts[0] != "commit":
                    continue
                sha, ref = parts[1:]
                tag = ref.split('/')[-1]
                tagged_commits[sha] = tag
            # Return tagged commits as SHA keys mapped to tag values
            return tagged_commits

    def get_repo_status(self) -> Dict[str, Any]:
        return {
            'git_status': self.git_status,
            'detected_type': "git_repo",
            'remote_alias': self.git_remote,
            'branch': self.git_branch,
            'owner': self.git_owner,
            'repo_name': self.git_repo_name,
            'remote_url': self.upstream_url,
            'recovery_url': self.recovery_url,
            'version': self.current_version,
            'remote_version': self.upstream_version,
            'current_hash': self.current_commit,
            'remote_hash': self.upstream_commit,
            'is_dirty': self.dirty,
            'detached': self.head_detached,
            'commits_behind': self.commits_behind,
            'git_messages': self.git_messages,
            'full_version_string': self.full_version_string,
            'pristine': not self.dirty,
            'corrupt': self.repo_corrupt,
            'warnings': self.repo_warnings
        }

    def get_version(self, upstream: bool = False) -> Tuple[Any, ...]:
        version = self.upstream_version if upstream else self.current_version
        return tuple(re.findall(r"\d+", version))

    def is_detached(self) -> bool:
        return self.head_detached

    def is_dirty(self) -> bool:
        return self.dirty

    def is_current(self) -> bool:
        return self.current_commit != '?' and self.current_commit == self.upstream_commit

    def _convert_semver(self, version: str) -> List[int]:
        ver_match = self.tag_r.match(version)
        if ver_match is None:
            return []
        try:
            tag = ver_match.group(1)
            core = tag.split("-")[0]
            if core[0] == "v":
                core = core[1:]
            base_ver = [int(part) for part in core.split(".")]
            while len(base_ver) < 3:
                base_ver.append(0)
            base_ver.append({"alpha": 0, "beta": 1}.get(ver_match.group(3), 2))
            base_ver.append(int((ver_match.group(4) or ".0")[1:]))
            base_ver.append(int((ver_match.group(5) or "-0")[1:]))
        except Exception:
            return []
        return base_ver

    async def _check_lock_file_exists(self, remove: bool = False) -> bool:
        lock_path = self.git_path.joinpath(".git/index.lock")
        if lock_path.is_file():
            if remove:
                logging.info(f"Git Repo {self.alias}: Git lock file found "
                             "after git process exited, removing")
                try:
                    event_loop = self.server.get_event_loop()
                    await event_loop.run_in_thread(os.remove, lock_path)
                except Exception:
                    pass
            return True
        return False

    async def _wait_for_lock_release(self, timeout: int = 60) -> None:
        while timeout:
            if await self._check_lock_file_exists():
                if not timeout % 10:
                    logging.info(f"Git Repo {self.alias}: Git lock file "
                                 f"exists, {timeout} seconds remaining "
                                 "before removal.")
                await asyncio.sleep(1.)
                timeout -= 1
            else:
                return
        await self._check_lock_file_exists(remove=True)

    async def _repair_loose_objects(self, notify: bool = False) -> bool:
        if notify:
            self.cmd_helper.notify_update_response(
                "Attempting to repair loose objects..."
            )
        try:
            await self.cmd_helper.run_cmd_with_response(
                "find .git/objects/ -type f -empty | xargs rm",
                timeout=10., retries=1, cwd=str(self.git_path))
            await self._run_git_cmd_async(
                "fetch --all -p", retries=1, fix_loose=False)
            await self._run_git_cmd("fsck --full", timeout=300., retries=1)
        except Exception:
            msg = (
                "Attempt to repair loose objects failed, "
                "hard recovery is required"
            )
            logging.exception(msg)
            if notify:
                self.cmd_helper.notify_update_response(msg)
            return False
        if notify:
            self.cmd_helper.notify_update_response("Loose objects repaired")
        self.repo_corrupt = False
        return True

    async def _run_git_cmd_async(self,
                                 cmd: str,
                                 retries: int = 5,
                                 need_git_path: bool = True,
                                 fix_loose: bool = True
                                 ) -> None:
        # Fetch and pull require special handling.  If the request
        # gets delayed we do not want to terminate it while the command
        # is processing.
        await self._wait_for_lock_release()
        event_loop = self.server.get_event_loop()
        env = os.environ.copy()
        env.update(GIT_ENV_VARS)
        if need_git_path:
            git_cmd = f"git -C {shlex.quote(str(self.git_path))} {cmd}"
        else:
            git_cmd = f"git {cmd}"
        scmd = self.cmd_helper.build_shell_command(
            git_cmd, callback=self._handle_process_output,
            env=env)
        while retries:
            self.git_messages.clear()
            self.fetch_input_recd = False
            idle = (GIT_CHECK_IDLE_TIMEOUT if self.checking_status
                    and cmd.startswith("fetch ") else GIT_ASYNC_TIMEOUT)
            self.fetch_timeout_handle = event_loop.delay_callback(
                idle, self._check_process_active, scmd, cmd, idle)
            try:
                await scmd.run(timeout=0)
            except Exception:
                pass
            finally:
                self.fetch_timeout_handle.cancel()
            ret = scmd.get_return_code()
            if ret == 0:
                self.git_messages.clear()
                return
            elif self.repo_corrupt and fix_loose:
                if await self._repair_loose_objects(notify=True):
                    # Only attempt to repair loose objects once. Re-run
                    # the command once.
                    fix_loose = False
                    retries = 2
                else:
                    # since the attept to repair failed, bypass retries
                    # and immediately raise an exception
                    raise self.server.error(
                        f"Unable to repair loose objects, use hard recovery")
            retries -= 1
            await asyncio.sleep(.5)
            await self._check_lock_file_exists(remove=True)
        raise self.server.error(f"Git Command '{cmd}' failed")

    @staticmethod
    def _is_object_corruption(message: str) -> bool:
        # Connection/authentication errors can also start with "fatal:".
        # Only actual object corruption should trigger loose-object repair.
        message = message.lower()
        return ("object" in message and
                any(reason in message for reason in
                    (" is corrupt", " is empty", " is missing",
                     "corrupt loose object", "corrupt object")))

    def _handle_process_output(self, output: bytes) -> None:
        self.fetch_input_recd = True
        out = output.decode().strip()
        if out:
            if self._is_object_corruption(out):
                self.repo_corrupt = True
            self.git_messages.append(out)
            self.cmd_helper.notify_update_response(out)
            logging.debug(
                f"Git Repo {self.alias}: {out}")

    async def _check_process_active(self,
                                    scmd: shell_command.ShellCommand,
                                    cmd_name: str,
                                    idle: float = GIT_ASYNC_TIMEOUT
                                    ) -> None:
        ret = scmd.get_return_code()
        if ret is not None:
            logging.debug(f"Git Repo {self.alias}: {cmd_name} returned")
            return
        if self.fetch_input_recd:
            # Received some input, reschedule timeout
            logging.debug(
                f"Git Repo {self.alias}: {cmd_name} active, rescheduling")
            event_loop = self.server.get_event_loop()
            self.fetch_input_recd = False
            self.fetch_timeout_handle = event_loop.delay_callback(
                idle, self._check_process_active, scmd, cmd_name, idle)
        else:
            # Request has timed out with no input, terminate it
            logging.debug(f"Git Repo {self.alias}: {cmd_name} timed out")
            # Cancel with SIGKILL
            await scmd.cancel(2)

    async def _run_git_cmd(self,
                           git_args: str,
                           timeout: float = 20.,
                           retries: int = 5,
                           env: Optional[Dict[str, str]] = None
                           ) -> str:
        try:
            return await self.cmd_helper.run_cmd_with_response(
                f"git -C {shlex.quote(str(self.git_path))} {git_args}",
                timeout=timeout, retries=retries, env=env, sig_idx=2)
        except self.cmd_helper.scmd_error as e:
            stdout = e.stdout.decode().strip()
            stderr = e.stderr.decode().strip()
            msg_lines: List[str] = []
            if stdout:
                msg_lines.extend(stdout.split("\n"))
                self.git_messages.append(stdout)
            if stderr:
                msg_lines.extend(stderr.split("\n"))
                self.git_messages.append(stderr)
            for line in msg_lines:
                if self._is_object_corruption(line):
                    self.repo_corrupt = True
                    break
            raise
