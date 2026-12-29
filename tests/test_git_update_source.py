"""Offline regression tests for time zone based Git update sources."""
import os
import pathlib
import shlex
import subprocess
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

from moonraker.components.update_manager.git_deploy import (
    GitDeploy, GitRepo, is_china_timezone,
)
from moonraker.utils import ServerError


class GitError(ServerError):
    def __init__(self, result):
        self.return_code = result.returncode
        super().__init__(result.stderr)


def git(path, *args):
    result = subprocess.run(
        ["git", "-C", str(path), *args], capture_output=True, text=True)
    if result.returncode:
        raise GitError(result)
    return result.stdout.strip()


class LocalHelper:
    scmd_error = GitError

    def check_update_allowed(self):
        pass

    def get_event_loop(self):
        return self

    async def run_in_thread(self, func, *args):
        return func(*args)

    async def run_cmd_with_response(self, cmd, **kwargs):
        git_cmd, option, path, *args = shlex.split(cmd)
        assert (git_cmd, option) == ("git", "-C")
        return git(path, *args)

    def get_server(self):
        return self

    def is_debug_enabled(self):
        return False

    def error(self, message):
        return ServerError(message)


class LocalGitRepo(GitRepo):
    """Use real Git objects and refs; replace only the remote network transport."""
    def __init__(self, *args):
        super().__init__(*args)
        self.remote_heads = {}
        self.transport_commands = []
        self.failed_remotes = set()
        self.corrupt_remotes = set()

    async def _run_git_cmd(self, git_args, **kwargs):
        return git(self.git_path, *shlex.split(git_args))

    async def _run_git_cmd_async(self, cmd, *args, **kwargs):
        self.transport_commands.append(cmd)
        parts = shlex.split(cmd)
        if parts[0] != "fetch":
            raise AssertionError(f"Unexpected transport command: {cmd}")
        remote = parts[1]
        for alias, url in self._backup_sources().items():
            if remote == url:
                remote = alias
                break
        if remote in self.corrupt_remotes:
            self.repo_corrupt = True
            raise ServerError("object is corrupt")
        if remote in self.failed_remotes:
            raise ServerError("remote unavailable")
        # Model Git's explicit refmap, not the configured legacy refspec.
        assert parts[2:5] == ["--prune", "--progress", "--refmap="]
        assert parts[5] == f"+refs/heads/*:refs/remotes/{remote}/*"
        prefix = f"refs/remotes/{remote}/"
        heads = self.remote_heads[remote]
        for ref in git(self.git_path, "for-each-ref", "--format=%(refname)",
                       prefix).splitlines():
            if ref[len(prefix):] not in heads:
                git(self.git_path, "update-ref", "-d", ref)
        for branch, head in heads.items():
            git(self.git_path, "update-ref", prefix + branch, head)


class TestHostTimezone(unittest.TestCase):
    def test_named_zones(self):
        for zone in ("Asia/Shanghai", "PRC", "Asia/Urumqi", "Asia/Chongqing",
                     "Asia/Harbin", ":/usr/share/zoneinfo/Asia/Shanghai"):
            with self.subTest(zone=zone), patch.dict(os.environ, TZ=zone):
                self.assertTrue(is_china_timezone())
        for zone in ("UTC", "Asia/Singapore", "CST", "America/Chicago",
                     "Australia/Perth", "Unknown"):
            with self.subTest(zone=zone), patch.dict(os.environ, TZ=zone):
                self.assertFalse(is_china_timezone())

    @patch.dict(os.environ, TZ="")
    def test_localtime_precedes_stale_timezone_file(self):
        with patch("os.readlink", return_value="../usr/share/zoneinfo/Etc/UTC"), \
                patch.object(pathlib.Path, "read_text", return_value="PRC"):
            self.assertFalse(is_china_timezone())
        with patch("os.readlink", return_value="/usr/share/zoneinfo/Asia/Shanghai"):
            self.assertTrue(is_china_timezone())

    @patch.dict(os.environ, TZ="")
    @patch("os.readlink", side_effect=OSError)
    def test_timezone_file_and_unknown_host(self, readlink):
        with patch.object(pathlib.Path, "read_text", return_value="Asia/Shanghai\n"):
            self.assertTrue(is_china_timezone())
        with patch.object(pathlib.Path, "read_text", side_effect=OSError):
            self.assertFalse(is_china_timezone())


class TestUpdateSource(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = pathlib.Path(self.tmp.name)
        self.origin = root / "origin"
        self.mirror = root / "mirror"
        self.client = root / "client"
        self.client.mkdir()
        git(self.client, "init", "-b", "main")
        self.commit(self.client, "base")
        git(self.client, "tag", "v1.0.0")
        git(self.client, "checkout", "-b", "origin-source")
        self.origin_head = self.commit(self.client, "origin update")
        git(self.client, "checkout", "main")
        git(self.client, "checkout", "-b", "mirror-source")
        self.mirror_head = self.commit(self.client, "mirror update")
        git(self.client, "checkout", "main")
        git(self.client, "remote", "add", "origin", str(self.origin))
        git(self.client, "config", "branch.main.remote", "origin")
        git(self.client, "config", "branch.main.merge", "refs/heads/main")
        environment = patch.dict(os.environ, TZ="UTC")
        environment.start()
        self.addCleanup(environment.stop)
        self.repo = LocalGitRepo(LocalHelper(), self.client, "test-client",
                                 str(self.origin), None, "main", "dev")
        self.repo.restore_state({})
        self.repo.remote_heads["origin"] = {"main": self.origin_head}

    @staticmethod
    def commit(path, message):
        (path / "file.txt").write_text(message, encoding="utf-8")
        git(path, "add", "file.txt")
        git(path, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "commit", "-m", message)
        return git(path, "rev-parse", "HEAD")

    @staticmethod
    def timezone(zone):
        os.environ["TZ"] = zone

    def add_mirror(self):
        git(self.client, "remote", "add", "gitee", str(self.mirror))
        self.repo.remote_heads["gitee"] = {"main": self.mirror_head}

    async def test_mks_order_and_backup_refresh(self):
        self.repo.alias = "klipperscreen"
        self.add_mirror()
        self.commit_marker()
        urls = self.repo._backup_sources()
        for backup in urls:
            self.repo.remote_heads[backup] = {"main": self.marker_head}
        for zone, order in (
            ("Asia/Shanghai", ["gitee_backup", "gitee", "origin_backup", "origin"]),
            ("America/New_York", ["origin_backup", "origin", "gitee_backup", "gitee"]),
        ):
            self.timezone(zone)
            for index, selected in enumerate(order):
                with self.subTest(zone=zone, selected=selected):
                    self.repo.transport_commands.clear()
                    self.repo.failed_remotes = set(order[:index])
                    await self.repo.initialize()
                    self.assertEqual(self.repo.git_remote, selected)
                    self.assertTrue(self.repo.check_is_valid())
                    await self.repo.initialize(need_fetch=False)
                    self.assertEqual(self.repo.git_remote, selected)
                    self.assertEqual(
                        [shlex.split(c)[1] for c in self.repo.transport_commands],
                        [urls.get(r, r) for r in order[:index + 1]])
        self.assertEqual(git(self.client, "remote"), "gitee\norigin")

    async def test_mks_backups_without_primary_remotes(self):
        self.repo.alias = "KlipperScreen"
        self.timezone("Asia/Shanghai")
        self.commit_marker()
        git(self.client, "remote", "remove", "origin")
        self.repo.failed_remotes = {"gitee_backup"}
        self.repo.remote_heads["origin_backup"] = {"main": self.marker_head}
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin_backup")
        self.assertTrue(self.repo.check_is_valid())
        self.assertEqual(git(self.client, "remote"), "")

    def commit_marker(self):
        (self.client / "screen.py").write_text("# screen")
        git(self.client, "add", "screen.py")
        self.marker_head = self.commit(self.client, "screen")
        git(self.client, "bundle", "create", str(self.mirror), "main")
        git(self.client, "reset", "--hard", "HEAD~1")

    async def test_real_backup_fetch_and_fast_forward(self):
        self.repo.alias = "KlipperScreen"
        self.commit_marker()
        git(self.client, "config", "--unset", "branch.main.remote")
        config = self.client / ".git" / "config"
        before = config.read_bytes()

        async def local_fetch(cmd, **kwargs):
            args = shlex.split(cmd)
            self.assertEqual(args[1], "https://github.com/mks-motherboard/KlipperScreen")
            args[1] = str(self.mirror)
            git(self.client, *args)

        self.repo._run_git_cmd_async = local_fetch
        await self.repo.initialize()
        self.assertTrue(self.repo.check_is_valid())
        self.assertEqual(self.repo.git_remote, "origin_backup")
        await self.repo.pull()
        await self.repo.initialize(need_fetch=False)
        self.assertTrue(self.repo.is_current())
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), self.marker_head)
        self.assertEqual(config.read_bytes(), before)

    async def test_missing_primary_and_wrong_project(self):
        self.repo.alias = "KlipperScreen"
        self.timezone("Asia/Shanghai")
        self.repo.remote_heads["gitee_backup"] = {"main": self.mirror_head}
        self.repo.failed_remotes = {"origin_backup"}
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertTrue(self.repo.check_is_valid())
        self.assertIn("https://gitee.com/mks-motherboard/KlipperScreen",
                      self.repo.transport_commands[0])

    async def test_china_zone_origin_only(self):
        self.timezone("Asia/Shanghai")
        await self.repo.initialize()
        self.assertTrue(self.repo.check_is_valid())
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertEqual(self.repo.upstream_commit, self.origin_head)
        await self.repo.pull()
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), self.origin_head)
        self.assertEqual(len(self.repo.transport_commands), 1)

    async def test_china_zone_mirror_uses_same_branch_and_hash(self):
        self.add_mirror()
        self.timezone("Asia/Urumqi")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "gitee")
        self.assertEqual(self.repo.git_branch, "main")
        self.assertEqual(self.repo.upstream_commit, self.mirror_head)
        self.assertEqual(self.repo.commits_behind[0]["sha"], self.mirror_head)
        self.assertEqual(self.repo.recovery_url, str(self.origin))
        await self.repo.pull()
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), self.mirror_head)
        self.assertEqual(len(self.repo.transport_commands), 1)
        self.assertEqual(git(self.client, "config", "branch.main.remote"), "origin")

    async def test_timezone_switch_without_restart(self):
        self.add_mirror()
        self.timezone("Asia/Shanghai")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "gitee")
        self.timezone("UTC")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertEqual(self.repo.upstream_commit, self.origin_head)

    async def test_cached_order_invalidates_on_migration_or_zone_change(self):
        deploy = GitDeploy.__new__(GitDeploy)
        deploy.repo = self.repo
        deploy.name = "test-client"
        deploy.refresh_interval = 3600
        deploy.cfg_hash = "unchanged"
        deploy.cmd_helper = Mock()
        deploy.cmd_helper.get_umdb.return_value = AsyncMock()
        self.timezone("Asia/Shanghai")
        await self.repo.initialize()
        storage = dict(self.repo.get_persistent_data(), is_valid=True,
                       last_refresh_time=time.time(), last_config_hash="unchanged")
        deploy.cmd_helper.get_umdb.return_value.get.return_value = storage
        await deploy.initialize()
        self.assertFalse(deploy.needs_refresh())
        self.timezone("UTC")
        await deploy.initialize()
        self.assertTrue(deploy.needs_refresh())
        del storage["prefer_gitee"]
        await deploy.initialize()
        self.assertTrue(deploy.needs_refresh())

    async def test_only_gitee_with_stale_origin_tracking(self):
        self.add_mirror()
        git(self.client, "remote", "remove", "origin")
        git(self.client, "config", "branch.main.remote", "origin")
        # Existing machines may have this historical mapping.
        git(self.client, "config", "remote.gitee.fetch",
            "+refs/heads/*:refs/remotes/origin/*")
        for zone in ("Asia/Shanghai", "UTC"):
            with self.subTest(zone=zone):
                self.timezone(zone)
                await self.repo.initialize()
                self.assertTrue(self.repo.check_is_valid())
                self.assertEqual(self.repo.git_remote, "gitee")
                self.assertEqual(self.repo.upstream_commit, self.mirror_head)
                self.assertEqual(self.repo.recovery_url, str(self.mirror))
        self.assertEqual(git(self.client, "config", "remote.gitee.fetch"),
                         "+refs/heads/*:refs/remotes/origin/*")
        self.assertEqual(git(self.client, "config", "branch.main.remote"),
                         "origin")
        await self.repo.pull()
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), self.mirror_head)

    async def test_only_gitee_without_tracking_configuration(self):
        self.add_mirror()
        git(self.client, "remote", "remove", "origin")
        await self.repo.initialize()
        self.assertTrue(self.repo.check_is_valid())
        self.assertEqual(self.repo.git_remote, "gitee")

    async def test_utc_origin_only(self):
        await self.repo.initialize()
        self.assertTrue(self.repo.check_is_valid())
        self.assertEqual(self.repo.git_remote, "origin")

    async def test_dual_source_legacy_refs_stay_separate(self):
        self.add_mirror()
        git(self.client, "config", "remote.gitee.fetch",
            "+refs/heads/*:refs/remotes/origin/*")
        git(self.client, "config", "branch.main.remote", "gitee")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin")
        self.timezone("PRC")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "gitee")
        self.assertEqual(git(self.client, "rev-parse", "origin/main"),
                         self.origin_head)
        self.assertEqual(git(self.client, "rev-parse", "gitee/main"),
                         self.mirror_head)
        self.assertEqual(git(self.client, "config", "remote.gitee.fetch"),
                         "+refs/heads/*:refs/remotes/origin/*")
        # The refresh after merge must keep using the chosen source.
        self.timezone("UTC")
        await self.repo.pull()
        await self.repo.initialize(need_fetch=False)
        self.assertEqual(self.repo.git_remote, "gitee")
        self.assertEqual(len(self.repo.transport_commands), 2)

    async def test_no_remote_is_invalid(self):
        git(self.client, "remote", "remove", "origin")
        with self.assertRaises(ServerError):
            await self.repo.initialize()
        self.assertFalse(self.repo.check_is_valid())
        self.assertEqual(self.repo.git_remote, "?")
        self.assertEqual(self.repo.git_status, "invalid")

    async def test_preferred_fetch_failure_falls_back(self):
        self.add_mirror()
        for zone, failed, expected in (("PRC", "gitee", "origin"),
                                       ("UTC", "origin", "gitee")):
            with self.subTest(zone=zone):
                self.timezone(zone)
                self.repo.failed_remotes = {failed}
                await self.repo.initialize()
                self.assertEqual(self.repo.git_remote, expected)
                self.assertTrue(self.repo.check_is_valid())

    async def test_corruption_does_not_trigger_source_fallback(self):
        self.add_mirror()
        self.timezone("Asia/Shanghai")
        self.repo.corrupt_remotes = {"gitee"}
        with self.assertRaises(ServerError):
            await self.repo.initialize()
        self.assertFalse(self.repo.check_is_valid())
        self.assertEqual(len(self.repo.transport_commands), 1)
        self.assertTrue(self.repo.repo_corrupt)
        self.assertEqual(self.repo.git_status, "corrupt")

    def test_network_error_is_not_object_corruption(self):
        self.assertFalse(self.repo._is_object_corruption(
            "fatal: Could not read from remote repository"))
        self.assertFalse(self.repo._is_object_corruption(
            "fatal: Authentication failed"))
        self.assertTrue(self.repo._is_object_corruption(
            "fatal: loose object abc is corrupt"))
        self.assertTrue(self.repo._is_object_corruption(
            "error: object file abc is empty"))

    async def test_mirror_missing_branch(self):
        self.add_mirror()
        self.repo.remote_heads["gitee"] = {"other": self.mirror_head}
        self.timezone("Asia/Shanghai")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertTrue(self.repo.check_is_valid())

    async def test_incompatible_mirror_uses_origin(self):
        git(self.client, "merge", "--ff-only", "origin-source")
        self.add_mirror()
        self.timezone("Asia/Shanghai")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertTrue(self.repo.check_is_valid())

    async def test_origin_without_tracking_configuration(self):
        self.timezone("Asia/Shanghai")
        git(self.client, "config", "--unset", "branch.main.remote")
        git(self.client, "config", "--unset", "branch.main.merge")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertTrue(self.repo.check_is_valid())

    async def test_beta_tag_must_belong_to_selected_remote(self):
        self.add_mirror()
        self.timezone("Asia/Shanghai")
        self.repo.is_beta = True
        git(self.client, "tag", "v1.2.0", self.origin_head)
        git(self.client, "tag", "v1.1.0", self.mirror_head)
        await self.repo.initialize()
        self.assertEqual(self.repo.upstream_commit, self.mirror_head)
        self.assertEqual(self.repo.upstream_version, "v1.1.0")
        await self.repo.pull()
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), self.mirror_head)

    async def test_local_commit_keeps_invalid(self):
        self.timezone("Asia/Shanghai")
        local_head = self.commit(self.client, "local change")
        await self.repo.initialize()
        self.assertFalse(self.repo.check_is_valid())
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), local_head)

    async def test_dirty_and_detached_are_not_hidden(self):
        (self.client / "file.txt").write_text("dirty", encoding="utf-8")
        await self.repo.initialize()
        self.assertTrue(self.repo.is_dirty())
        self.assertEqual(self.repo.git_status, "dirty")
        git(self.client, "restore", "file.txt")
        git(self.client, "checkout", "--detach", "HEAD")
        await self.repo.initialize()
        self.assertFalse(self.repo.check_is_valid())
        self.assertEqual(self.repo.git_status, "detached")

    async def test_git_status_distinguishes_ahead_and_divergence(self):
        await self.repo.initialize()
        self.assertEqual(self.repo.get_repo_status()["git_status"], "update_available")
        await self.repo.pull()
        await self.repo.initialize(need_fetch=False)
        self.assertEqual(self.repo.git_status, "current")
        head = self.commit(self.client, "locally ahead")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_status, "ahead")
        self.assertFalse(self.repo.check_is_valid())
        with self.assertRaises(ServerError):
            await self.repo.reset()
        with self.assertRaises(ServerError):
            await self.repo.pull()
        self.repo.remote_heads["origin"]["main"] = self.mirror_head
        await self.repo.initialize()
        self.assertEqual(self.repo.git_status, "diverged")
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), head)

    async def test_failure_clears_stale_results(self):
        await self.repo.initialize()
        self.repo.failed_remotes.add("origin")
        with self.assertRaises(ServerError):
            await self.repo.initialize()
        status = self.repo.get_repo_status()
        self.assertEqual(status["git_status"], "unavailable")
        self.assertEqual(status["remote_hash"], "?")
        self.assertFalse(status["commits_behind"])
        self.assertFalse(self.repo.check_is_valid())

    async def test_beta_missing_tags_and_first_release(self):
        self.repo.is_beta = True
        git(self.client, "tag", "-d", "v1.0.0")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_status, "no_tag")
        self.assertFalse(self.repo.is_current())
        self.assertFalse(self.repo.check_is_valid())
        git(self.client, "tag", "v1.10.0", self.origin_head)
        await self.repo.initialize()
        self.assertEqual(self.repo.upstream_commit, self.origin_head)
        self.assertEqual(self.repo.git_status, "update_available")
        self.assertEqual(self.repo._best_tag(
            "v1.10.0-beta.2\nv1.10.0\nv1.9.0\nv1.10.0-alpha.8"), "v1.10.0")
        self.assertEqual(self.repo._best_tag(
            "v1.10.0-beta.2\nv1.10.0-beta.10"), "v1.10.0-beta.10")

    async def test_already_current_reports_completion(self):
        git(self.client, "merge", "--ff-only", "origin-source")
        deploy = GitDeploy.__new__(GitDeploy)
        deploy.repo = self.repo
        deploy.channel = "dev"
        deploy.notify_status = Mock()
        deploy.log_info = Mock()
        deploy._save_state = Mock()
        self.assertFalse(await deploy.update())
        deploy.notify_status.assert_called_once_with(
            "Already up to date", is_complete=True)

    def setup_hard_recovery(self, zone, success_on=4):
        self.timezone(zone)
        self.repo.alias = "KlipperScreen"
        self.add_mirror()
        self.commit_marker()
        self.clones = []

        async def local_clone(cmd, *args):
            parts = shlex.split(cmd)
            self.assertEqual(parts[0], "clone")
            url = parts[-2]
            self.clones.append(url)
            if len(self.clones) < success_on:
                raise ServerError("network down")
            parts[-2] = str(self.mirror)
            git(self.client, *parts)
            git(parts[-1], "remote", "set-url", parts[2], url)

        self.repo._run_git_cmd_async = local_clone

    async def test_hard_recovery_validates_before_replacement(self):
        self.setup_hard_recovery("Asia/Shanghai")
        async with self.repo.clone():
            await self.repo.initialize(need_fetch=False)
            self.assertEqual(self.repo.git_status, "current")
        backups = self.repo._backup_sources()
        self.assertEqual(self.clones, [
            backups["gitee_backup"], str(self.mirror),
            backups["origin_backup"], str(self.origin)])
        self.assertEqual(git(self.client, "remote", "get-url", "origin"),
                         str(self.origin))
        self.assertEqual(git(self.client, "remote", "get-url", "gitee"),
                         str(self.mirror))
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), self.marker_head)

    async def test_backup_recovery_preserves_single_primary(self):
        self.setup_hard_recovery("Asia/Shanghai", success_on=1)
        git(self.client, "remote", "remove", "gitee")
        async with self.repo.clone():
            await self.repo.initialize(need_fetch=False)
            self.assertEqual(self.repo.git_remote, "gitee_backup")
            self.assertEqual(self.repo.git_status, "current")
        self.assertEqual(self.clones, [self.repo._backup_sources()["gitee_backup"]])
        self.assertEqual(git(self.client, "remote"), "origin")
        self.assertEqual(git(self.client, "remote", "get-url", "origin"),
                         str(self.origin))
        self.assertEqual(git(self.client, "config", "branch.main.remote"), "origin")

    async def test_hard_recovery_restores_original_after_failure(self):
        self.setup_hard_recovery("UTC")
        head = git(self.client, "rev-parse", "HEAD")
        (self.client / "local.txt").write_text("preserve me")
        with self.assertRaisesRegex(ServerError, "dependency failure"):
            async with self.repo.clone():
                await self.repo.initialize(need_fetch=False)
                raise ServerError("dependency failure")
        backups = self.repo._backup_sources()
        self.assertEqual(self.clones, [
            backups["origin_backup"], str(self.origin),
            backups["gitee_backup"], str(self.mirror)])
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), head)
        self.assertEqual((self.client / "local.txt").read_text(), "preserve me")

    async def test_hard_recovery_aborts_when_print_starts(self):
        self.setup_hard_recovery("Asia/Shanghai")
        def refuse_after_download():
            if len(self.clones) == 4:
                raise ServerError("print started")
        self.repo.cmd_helper.check_update_allowed = refuse_after_download
        head = git(self.client, "rev-parse", "HEAD")
        with self.assertRaisesRegex(ServerError, "print started"):
            async with self.repo.clone():
                self.fail("Unexpected working tree replacement")
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), head)
        self.assertFalse((self.client / "screen.py").exists())

    async def test_hard_recovery_rejects_wrong_project(self):
        self.setup_hard_recovery("UTC")
        git(self.client, "bundle", "create", str(self.mirror), "main")
        head = git(self.client, "rev-parse", "HEAD")
        with self.assertRaisesRegex(ServerError, "No usable recovery source"):
            async with self.repo.clone():
                self.fail("A checkout without screen.py must not be installed")
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), head)


if __name__ == "__main__":
    unittest.main()
