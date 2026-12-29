"""Offline checks for the two-way print/update gate, without live services."""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

from moonraker.common import WebRequest
from moonraker.components.job_state import JobState
from moonraker.components.klippy_apis import KlippyAPI
from moonraker.components.update_manager.update_manager import (
    CommandHelper, UpdateManager, AppDeploy
)
from moonraker.klippy_connection import KlippyConnection
from moonraker.utils import ServerError


class TestUpdateInterlock(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.server = server = Mock()
        server.error = ServerError
        self.job = job = JobState.__new__(JobState)
        job.last_print_stats = {"state": "standby"}
        job.recovering = False
        self.api = api = KlippyAPI.__new__(KlippyAPI)
        self.conn = conn = KlippyConnection.__new__(KlippyConnection)
        conn.server = api.server = server
        conn._guard_lock = asyncio.Lock()
        conn.update_in_progress = conn.update_guard_failed = False
        conn._guard_supported = True
        conn._state = "ready"
        conn.writer = Mock()
        conn.closing = False
        api.klippy = conn
        server.lookup_component.side_effect = {
            "job_state": job, "klippy_apis": api
        }.__getitem__
        self.events = []

        async def klippy_rpc(req):
            if req.get_endpoint() == "gcode/update_guard":
                value = req.get_args()["acquire"]
                self.events.append(value)
                return {"locked": value}
            return "ok"

        conn._request_standard = AsyncMock(side_effect=klippy_rpc)
        self.um = um = UpdateManager.__new__(UpdateManager)
        um.kconn, um.server = conn, server
        um.cmd_request_lock = asyncio.Lock()
        um.cmd_helper = helper = CommandHelper.__new__(CommandHelper)
        helper.print_job_active = um._print_job_active
        helper.server = server
        helper.pending_service_restarts = set()
        helper.clear_update_info()
        helper.notify_update_response = Mock()
        um.updaters = {"klipper": Mock(spec=AppDeploy)}
        self.req = WebRequest("/machine/update/klipper", {})

    async def test_reject_print_pause_and_recovery(self):
        for state, recovering in (("printing", False), ("paused", False),
                                  ("standby", True)):
            self.job.last_print_stats["state"] = state
            await self.job._status_update({"virtual_sdcard": {"recovering": recovering}})
            for method in (self.um._handle_update_request,
                           self.um._handle_full_update_request):
                with self.assertRaises(ServerError):
                    await method(self.req)
            self.assertEqual(self.events, [])
            self.assertFalse(self.conn.update_in_progress)

    async def test_guard_rejects_start_but_allows_stop(self):
        for supported in (True, False):
            self.events.clear()
            self.conn._guard_supported = supported
            async with self.um._update_session():
                for script in ("SDCARD_PRINT_FILE FILENAME=a.gcode",
                               "G90\n  sdcard_recover_file FILEHEX=ab",
                               "N23 M24", "RESUME", "MKS_CHECK_CALIBRATION"):
                    with self.assertRaises(ServerError):
                        await self.api.run_gcode(script)
                with self.assertRaises(ServerError):
                    await self.api.resume_print()
                for script in ("M112", "TURN_OFF_HEATERS", "CANCEL_PRINT"):
                    self.assertEqual(await self.api.run_gcode(script), "ok")
            self.assertEqual(self.events, [True, False] if supported else [])
            self.assertEqual(await self.api.run_gcode("M24"), "ok")

    async def test_late_print_aborts_before_klipper_step(self):
        async def race():
            self.job.last_print_stats["state"] = "printing"

        self.um.updaters["system"] = SimpleNamespace(update=race)
        with self.assertRaises(ServerError):
            await self.um._handle_full_update_request(self.req)
        self.um.updaters["klipper"].update.assert_not_called()
        self.assertFalse(self.conn.update_in_progress)
        self.assertFalse(self.um.cmd_helper.is_update_busy())
        self.assertEqual(self.events, [True, False])

    async def test_full_update_waits_for_ready_or_aborts(self):
        klipper = self.um.updaters["klipper"]
        klipper.managed_services = ["klipper"]
        klipper.update = AsyncMock(return_value=True)
        moon = self.um.updaters["moonraker"] = Mock(spec=AppDeploy)
        moon.update = AsyncMock(return_value=False)
        wait_for = asyncio.wait_for

        async def short_wait(coro, timeout):
            self.assertEqual(timeout, 120.)
            return await wait_for(coro, .01)

        with patch.object(asyncio, "wait_for", short_wait):
            with self.assertRaisesRegex(ServerError, "did not become ready"):
                await self.um._handle_full_update_request(self.req)
            moon.update.assert_not_called()
            self.assertFalse(self.conn.update_in_progress)
            self.assertIsNone(self.um.klippy_ready_evt)

            async def restarted():
                self.um._on_klippy_ready()
                return True

            klipper.update.side_effect = restarted
            self.assertEqual(await self.um._handle_full_update_request(self.req), "ok")
            moon.update.assert_awaited_once()
            self.assertEqual(self.events, [True, False, True, False])

    async def test_no_changes_or_failure_releases_guard(self):
        self.um.updaters["klipper"] = SimpleNamespace(
            update=AsyncMock(side_effect=[False, ServerError("offline")]))
        self.assertEqual(await self.um._handle_update_request(self.req), "ok")
        with self.assertRaises(ServerError):
            await self.um._handle_update_request(self.req)
        self.assertEqual(self.events, [True, False, True, False])
        self.assertFalse(self.conn.update_in_progress)
        self.assertEqual(self.um.cmd_helper.notify_update_response.call_args_list, [
            call("Already up to date", is_complete=True),
            call("Error updating klipper: offline", is_complete=True)
        ])

    async def test_guard_rejection_does_not_wedge_updates(self):
        self.conn._request_standard.side_effect = [
            ServerError("manual probe"), {"locked": False}]
        with self.assertRaises(ServerError):
            await self.um._handle_update_request(self.req)
        self.assertFalse(self.conn.update_in_progress)
        self.um.updaters["klipper"].update.assert_not_called()

    async def test_deferred_startup_refresh_leaves_manual_refresh_available(self):
        self.job.recovering = True
        self.um.initial_refresh_complete = False
        await self.um._handle_auto_refresh(0.)
        self.assertTrue(self.um.initial_refresh_complete)
        self.um.updaters["klipper"].refresh.assert_not_called()


if __name__ == "__main__":
    unittest.main()
