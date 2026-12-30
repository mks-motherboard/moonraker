"""Offline timing and isolation tests for the update check endpoints."""
import asyncio
from functools import partial
import pathlib
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

from moonraker.common import WebRequest
from moonraker.components.update_manager.git_deploy import GitDeploy, GitRepo
from moonraker.components.update_manager.update_manager import UpdateManager


class TestRefreshProjects(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.um = um = UpdateManager.__new__(UpdateManager)
        um.initial_refresh_complete = True
        um.cmd_request_lock = asyncio.Lock()
        um.server = Mock()
        um.server.lookup_component.return_value.validation_enabled.return_value = False
        um.cmd_helper = Mock()
        um.cmd_helper.get_rate_limit_stats.side_effect = dict
        um.cmd_helper.is_update_busy.return_value = False
        um._print_job_active = Mock(return_value=False)
        um.updaters = {}
        for name in ("klipper", "KlipperScreen", "moonraker", "mainsail-config", "moonraker-obico"):
            repo = um.updaters[name] = Mock(spec=GitDeploy)
            repo.path = pathlib.Path(name)
            repo.get_last_refresh_time.return_value = 0.
            repo.get_update_status.return_value = {"git_status": "current"}

    async def test_notify_before_slow_repo_finishes(self):
        slow, fast, third, *queued = self.um.updaters.values()
        release, notified = asyncio.Event(), asyncio.Event()
        started = []

        async def check(repo):
            started.append(repo)
            if repo is fast:
                while len(started) < 3:
                    await asyncio.sleep(0)
                repo.get_update_status.return_value = {"git_status": "update_available"}
                self.um._print_job_active.return_value = True
            else:
                await release.wait()

        for repo in self.um.updaters.values():
            repo.refresh = AsyncMock(side_effect=partial(check, repo))
        self.um.cmd_helper.notify_update_refreshed.side_effect = notified.set
        request = WebRequest("/machine/update/refresh", {})
        task = asyncio.create_task(self.um._handle_refresh_request(request))
        try:
            await asyncio.wait_for(notified.wait(), 2.)
            self.assertFalse(task.done())
            self.assertEqual(len(started), 3)
            self.assertEqual(fast.get_update_status()["git_status"], "update_available")
        finally:
            release.set()
            result = await task
        self.assertEqual(len(result["version_info"]), 5)
        for repo in queued:
            repo.refresh.assert_not_awaited()

    async def test_named_error_releases_lock(self):
        self.um.updaters["klipper"].refresh.side_effect = RuntimeError("offline")
        request = WebRequest("/machine/update/refresh", {"name": "klipper"})
        with self.assertLogs(level="ERROR"), self.assertRaisesRegex(RuntimeError, "offline"):
            await self.um._handle_refresh_request(request)
        self.assertFalse(self.um.cmd_request_lock.locked())

    async def test_project_cooldown_and_named_check(self):
        repos = list(self.um.updaters.values())
        repos[0].get_last_refresh_time.return_value = time.time()
        repos[1].get_last_refresh_time.return_value = time.time() - 10.
        await self.um._handle_status_request(WebRequest("/machine/update/status", {"refresh": True}))
        repos[0].refresh.assert_not_awaited()
        for repo in repos[1:]:
            repo.refresh.assert_awaited_once()
        await self.um._handle_refresh_request(WebRequest("/machine/update/refresh", {"name": "klipper"}))
        for repo in repos:
            repo.refresh.assert_awaited_once()

    async def test_same_checkout_never_overlaps(self):
        active = peak = 0

        async def check():
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1

        for repo in self.um.updaters.values():
            repo.path = pathlib.Path("same")
            repo.refresh.side_effect = check
        await self.um._refresh_projects(list(self.um.updaters.items()))
        self.assertEqual(peak, 1)

    async def test_refresh_snapshot(self):
        deploy = GitDeploy.__new__(GitDeploy)
        deploy.repo = Mock()
        messages = ["old"]
        deploy.repo.get_repo_status.side_effect = lambda: {"messages": messages}

        async def switch_source():
            messages.append("new")
            self.assertEqual(deploy.get_update_status()["messages"], ["old"])

        deploy._update_repo_state = switch_source
        with patch("moonraker.components.update_manager.app_deploy.AppDeploy.get_update_status",
                   side_effect=dict):
            await deploy.refresh()
            self.assertEqual(deploy.get_update_status()["messages"], ["old", "new"])
            self.assertFalse(deploy.repo.checking_status)

    async def test_fetch_watchdog_does_not_shorten_install(self):
        repo = GitRepo.__new__(GitRepo)
        repo._wait_for_lock_release = AsyncMock()
        repo.git_path = pathlib.Path("test")
        repo.server = Mock()
        repo.cmd_helper = Mock()
        repo.git_messages = []
        command = repo.cmd_helper.build_shell_command.return_value
        command.run = AsyncMock()
        command.get_return_code.return_value = 0
        delay = repo.server.get_event_loop.return_value.delay_callback
        for checking, cmd, expected in ((True, "fetch origin", 15.), (False, "fetch origin", 300.),
                                        (False, "pull", 300.)):
            repo.checking_status = checking
            await repo._run_git_cmd_async(cmd)
            self.assertEqual(delay.call_args[0][0], expected)
