"""Offline regression tests for language-dependent Git update sources."""
import pathlib
import shlex
import subprocess
import tempfile
import unittest

from moonraker.components.update_manager.git_deploy import GitRepo, read_screen_language


class GitError(Exception):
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

    def __init__(self, data_path):
        self.data_path = data_path

    def get_server(self):
        return self

    def get_app_args(self):
        return {"data_path": str(self.data_path)}

    def is_debug_enabled(self):
        return False

    def error(self, message):
        return RuntimeError(message)


class LocalGitRepo(GitRepo):
    """Use real Git objects and refs; replace only the remote network transport."""
    def __init__(self, *args):
        super().__init__(*args)
        self.remote_heads = {}
        self.transport_commands = []

    async def _run_git_cmd(self, git_args, **kwargs):
        return git(self.git_path, *shlex.split(git_args))

    async def _run_git_cmd_async(self, cmd, *args, **kwargs):
        self.transport_commands.append(cmd)
        parts = shlex.split(cmd)
        if parts[0] == "fetch":
            remote = parts[1]
            for branch, head in self.remote_heads[remote].items():
                git(self.git_path, "update-ref", f"refs/remotes/{remote}/{branch}", head)
        elif parts[0] == "pull":
            assert parts[:3] == ["pull", "--ff-only", "--progress"]
            remote, branch = parts[3:]
            git(self.git_path, "merge", "--ff-only", f"refs/remotes/{remote}/{branch}")
        else:
            raise AssertionError(f"Unexpected transport command: {cmd}")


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
        self.config = root / "config" / "KlipperScreen.conf"
        self.config.parent.mkdir()
        self.repo = LocalGitRepo(LocalHelper(root), self.client, "KlipperScreen",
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

    def language(self, lang):
        self.config.write_text(f"[main]\nlanguage = {lang}\n", encoding="utf-8")

    def add_mirror(self):
        git(self.client, "remote", "add", "gitee", str(self.mirror))
        self.repo.remote_heads["gitee"] = {"main": self.mirror_head}

    async def test_chinese_origin_only(self):
        self.language("zh_CN")
        await self.repo.initialize()
        self.assertTrue(self.repo.check_is_valid())
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertEqual(self.repo.upstream_commit, self.origin_head)
        await self.repo.pull()
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), self.origin_head)
        self.assertIn("pull --ff-only --progress origin main", self.repo.transport_commands)

    async def test_chinese_mirror_uses_same_branch_and_hash(self):
        self.add_mirror()
        self.language("zh_TW")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "gitee")
        self.assertEqual(self.repo.git_branch, "main")
        self.assertEqual(self.repo.upstream_commit, self.mirror_head)
        self.assertEqual(self.repo.commits_behind[0]["sha"], self.mirror_head)
        self.assertEqual(self.repo.recovery_url, str(self.origin))
        await self.repo.pull()
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), self.mirror_head)
        self.assertIn("pull --ff-only --progress gitee main", self.repo.transport_commands)
        self.assertEqual(git(self.client, "config", "branch.main.remote"), "origin")

    async def test_language_switch_without_restart(self):
        self.add_mirror()
        self.language("zh_CN")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "gitee")
        self.language("en")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertEqual(self.repo.upstream_commit, self.origin_head)

    async def test_mirror_missing_branch(self):
        self.add_mirror()
        self.repo.remote_heads["gitee"] = {"other": self.mirror_head}
        self.language("zh_CN")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertTrue(self.repo.check_is_valid())

    async def test_incompatible_mirror_uses_origin(self):
        git(self.client, "merge", "--ff-only", "origin-source")
        self.add_mirror()
        self.language("zh_CN")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertTrue(self.repo.check_is_valid())

    async def test_origin_without_tracking_configuration(self):
        self.language("zh_CN")
        git(self.client, "config", "--unset", "branch.main.remote")
        git(self.client, "config", "--unset", "branch.main.merge")
        await self.repo.initialize()
        self.assertEqual(self.repo.git_remote, "origin")
        self.assertTrue(self.repo.check_is_valid())

    async def test_beta_tag_must_belong_to_selected_remote(self):
        self.add_mirror()
        self.language("zh_CN")
        self.repo.is_beta = True
        git(self.client, "tag", "v1.2.0", self.origin_head)
        git(self.client, "tag", "v1.1.0", self.mirror_head)
        await self.repo.initialize()
        self.assertEqual(self.repo.upstream_commit, self.mirror_head)
        self.assertEqual(self.repo.upstream_version, "v1.1.0")
        await self.repo.pull()
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), self.mirror_head)

    async def test_local_commit_keeps_invalid(self):
        self.language("zh_CN")
        local_head = self.commit(self.client, "local change")
        await self.repo.initialize()
        self.assertFalse(self.repo.check_is_valid())
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), local_head)

    async def test_dirty_and_detached_are_not_hidden(self):
        self.language("en")
        (self.client / "file.txt").write_text("dirty", encoding="utf-8")
        await self.repo.initialize()
        self.assertTrue(self.repo.is_dirty())
        git(self.client, "restore", "file.txt")
        git(self.client, "checkout", "--detach", "HEAD")
        await self.repo.initialize()
        self.assertFalse(self.repo.check_is_valid())

    def test_saved_language_overrides_user_setting(self):
        self.config.write_text(
            "[main]\nlanguage = en\n"
            "#~# --- Do not edit below this line. This section is auto generated --- #~#\n"
            "#~# [main]\n#~# language = zh_CN\n", encoding="utf-8")
        self.assertEqual(read_screen_language(self.config), "zh_CN")


if __name__ == "__main__":
    unittest.main()
