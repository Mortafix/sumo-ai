import asyncio
import json
import os
import subprocess
import unittest
from contextlib import ExitStack
from unittest.mock import AsyncMock, Mock, patch

from httpx import ASGITransport, AsyncClient
from yt_dlp import YoutubeDL

from app.main import app, video_downloads, video_progress
from app.services.video_service import VideoProgress, _yt_dlp_env, stream_video


class VideoDownloadTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.addCleanup(video_downloads.clear)
        self.client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        self.ffmpeg = mocks.enter_context(patch("shutil.which", return_value="ffmpeg"))
        mocks.enter_context(patch("app.services.video_service._ffmpeg_input_args", return_value=()))
        self.spawn = mocks.enter_context(patch("asyncio.create_subprocess_exec"))
        self.process = Mock(
            stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(),
            wait=AsyncMock(return_value=0), returncode=0,
        )
        self.process.stderr.feed_data(b"SUMO 60 3840 2160\nout_time_us=30000000\n")
        self.process.stderr.feed_eof()
        self.spawn.return_value = self.process

    async def test_streams_one_mp4_without_a_summary(self):
        data = b"\x00\x00\x00\x18ftypisom" + b"x" * 100000
        self.process.stdout.feed_data(data)
        self.process.stdout.feed_eof()
        response = await self.client.get("/video/YE7VzlLtp-4.mp4?ticket=42")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, data)
        self.assertEqual(response.headers["content-type"], "video/mp4")
        self.assertEqual(
            response.headers["content-disposition"], 'attachment; filename="video-YE7VzlLtp-4.mp4"'
        )
        status = await self.client.get("/api/video/progress/42")
        self.assertEqual(
            status.json(),
            {"status": "done", "resolution": "3840 × 2160", "bytes_sent": len(data),
             "percent": 100, "error": None},
        )
        args = self.spawn.call_args.args
        self.assertEqual(args[-1], "https://www.youtube.com/watch?v=YE7VzlLtp-4")
        self.assertIn("--no-playlist", args)
        self.assertIn("--format-sort-force", args)
        self.assertTrue(args[args.index("--format-sort") + 1].startswith("res,fps"))
        self.assertNotIn("avc1", args[args.index("--format") + 1])

    async def test_lists_distinct_resolutions_without_downloading(self):
        formats = [
            {"width": 48, "height": 27, "vcodec": "none", "acodec": "none"},
            {"vcodec": "none", "acodec": "aac"},
            {"width": 1280, "height": 720, "vcodec": "avc1", "acodec": "none"},
            {"width": 1280, "height": 720, "vcodec": "vp9", "acodec": "none"},
            {"width": 1080, "height": 1920, "vcodec": "av01", "acodec": "none"},
            {"width": 3840, "height": 2160, "vcodec": "av01", "has_drm": True},
        ]
        with patch("app.services.video_service.subprocess.run") as probe:
            probe.return_value.stdout = json.dumps(formats)
            response = await self.client.get("/api/video/YE7VzlLtp-4/qualities")
        self.assertEqual(response.json(), {"qualities": [1080, 720]})
        self.assertIn("--simulate", probe.call_args.args[0])
        self.spawn.assert_not_called()

    async def test_quality_lookup_failure_does_not_block_default_download(self):
        with patch("app.services.video_service.subprocess.run", side_effect=subprocess.TimeoutExpired("yt-dlp", 20)):
            response = await self.client.get("/api/video/YE7VzlLtp-4/qualities")
        self.assertEqual(response.status_code, 503)
        self.process.stdout.feed_data(b"\x00\x00\x00\x18ftypisom")
        self.process.stdout.feed_eof()
        response = await self.client.get("/video/YE7VzlLtp-4.mp4")
        self.assertEqual(response.status_code, 200)

    async def test_quality_and_download_share_proxy_without_credentials_in_argv(self):
        config = {
            "PROXY_IP": "proxy.example.com", "PROXY_PORT": "443",
            "PROXY_USER": "my:user", "PROXY_PWD": "a@secret/password",
        }
        proxy = "https://my%3Auser:a%40secret%2Fpassword@proxy.example.com:443"
        self.process.stdout.feed_data(b"\x00\x00\x00\x18ftypisom")
        self.process.stdout.feed_eof()
        with patch.dict(os.environ, config), patch("app.services.video_service.subprocess.run") as probe:
            probe.return_value.stdout = b"[]"
            await self.client.get("/api/video/YE7VzlLtp-4/qualities")
            await self.client.get("/video/YE7VzlLtp-4.mp4?quality=480")
            for command in (probe, self.spawn):
                self.assertEqual(command.call_args.kwargs["env"]["https_proxy"], proxy)
                self.assertNotIn("secret", str(command.call_args.args))
            self.assertNotEqual(os.getenv("https_proxy"), proxy)

    def test_without_config_keeps_default_network_settings(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(_yt_dlp_env())

    async def test_verification_error_reaches_menu_download_and_progress_safely(self):
        stderr = (
            b"ERROR: [youtube] YE7VzlLtp-4: Sign in to confirm you're not a bot. "
            b"https://user:secret@example.com/video?token=private\n"
        )
        failure = subprocess.CalledProcessError(1, ["yt-dlp"], stderr=stderr)
        with self.assertLogs("app.services.video_service", level="WARNING") as logs:
            with patch("app.services.video_service.subprocess.run", side_effect=failure):
                choices = await self.client.get("/api/video/YE7VzlLtp-4/qualities")
            self.process.stdout.feed_eof()
            self.process.stderr = asyncio.StreamReader()
            self.process.stderr.feed_data(stderr)
            self.process.stderr.feed_eof()
            video = await self.client.get("/video/YE7VzlLtp-4.mp4?quality=480&ticket=8")
        status = await self.client.get("/api/video/progress/8")
        self.assertEqual(choices.status_code, 503)
        self.assertEqual(video.status_code, 503)
        self.assertIn("verifica di accesso", video.text)
        self.assertEqual(choices.json()["detail"], video.text)
        self.assertEqual(status.json()["error"], video.text)
        for output in (choices.text, video.text, status.text, *logs.output):
            self.assertNotIn("secret", output)
            self.assertNotIn("token=", output)

    async def test_quality_parameter_selects_exact_short_side_and_audio(self):
        self.process.stdout.feed_data(b"\x00\x00\x00\x18ftypisom")
        self.process.stdout.feed_eof()
        response = await self.client.get("/video/YE7VzlLtp-4.mp4?quality=720")
        self.assertEqual(response.status_code, 200)
        args = self.spawn.call_args.args
        selector = args[args.index("--format") + 1]

        def track(name, width, height):
            return dict(
                format_id=name, format=name, width=width, height=height,
                vcodec="avc1" if width else "none", acodec="none" if width else "aac",
                ext="mp4" if width else "m4a", protocol="https", url="https://example.com",
            )

        with YoutubeDL({"quiet": True}) as ydl:
            select = ydl.build_format_selector(selector)
            for width, height in ((1280, 720), (720, 1280)):
                formats = [
                    track("audio", None, None), track("selected", width, height),
                    track("maximum", 1920, 1080),
                ]
                picked = list(select({"formats": formats, "incomplete_formats": False}))
                self.assertEqual([fmt["format_id"] for fmt in picked], ["selected+audio"])

    async def test_invalid_quality_or_id_is_rejected_before_probe_or_download(self):
        with patch("app.services.video_service.subprocess.run") as probe:
            response = await self.client.get("/api/video/invalid/qualities")
            self.assertEqual(response.status_code, 400)
            probe.assert_not_called()
        for value in ("0", "-1", "720p", "50000", "bv*"):
            response = await self.client.get("/video/YE7VzlLtp-4.mp4", params={"quality": value})
            self.assertEqual(response.status_code, 422)
        self.spawn.assert_not_called()

    async def test_progress_stream_reports_transfer_before_completion(self):
        data = b"\x00\x00\x00\x18ftypisom"
        self.process.stdout.feed_data(data)
        download = asyncio.create_task(self.client.get("/video/YE7VzlLtp-4.mp4?ticket=7"))
        try:
            response = await video_progress(7)
            events = response.body_iterator
            active = json.loads(await asyncio.wait_for(anext(events), timeout=2))
            if active["status"] == "preparing" or not active["bytes_sent"]:
                active = json.loads(await asyncio.wait_for(anext(events), timeout=2))
            self.assertEqual(active["status"], "downloading")
            self.assertEqual(active["percent"], 50)
            self.assertEqual(active["bytes_sent"], len(data))
        finally:
            self.process.stdout.feed_eof()
            await download
        final = json.loads(await asyncio.wait_for(anext(events), timeout=2))
        self.assertEqual(final["status"], "done")
        self.assertEqual(final["percent"], 100)
        with self.assertRaises(StopAsyncIteration):
            await anext(events)

    async def test_percent_tracks_muxed_time_and_waits_for_the_last_bytes(self):
        progress = VideoProgress()
        await progress.read_metadata(self.process.stderr)
        self.assertEqual(progress.percent, 50)
        stderr = asyncio.StreamReader()
        stderr.feed_data(b"SUMO 60 3840 2160\nout_time_us=60000123\nout_time_us=0\n")
        stderr.feed_eof()
        await progress.read_metadata(stderr)
        self.assertEqual(progress.percent, 99)

    async def test_unknown_duration_keeps_progress_indeterminate(self):
        progress = VideoProgress()
        stderr = asyncio.StreamReader()
        stderr.feed_data(b"SUMO NA 1080 1920\nout_time_us=1234567\n")
        stderr.feed_eof()
        await progress.read_metadata(stderr)
        self.assertEqual(progress.resolution, "1080 × 1920")
        self.assertIsNone(progress.percent)

    async def test_invalid_id_never_reaches_downloader(self):
        for video_id in ("short", "YE7VzlLtp-4%0A", "example.com"):
            response = await self.client.get(f"/video/{video_id}.mp4")
            self.assertIn(response.status_code, (400, 404))
        self.spawn.assert_not_called()

    async def test_unavailable_video_does_not_download_an_error_page(self):
        self.process.stdout.feed_data(b"<html>not available</html>")
        self.process.stdout.feed_eof()
        response = await self.client.get("/video/YE7VzlLtp-4.mp4?ticket=1")
        self.assertEqual(response.status_code, 503)
        self.assertIn("non disponibile", response.text)
        self.assertNotIn("content-disposition", response.headers)
        self.assertNotIn("set-cookie", response.headers)
        status = await self.client.get("/api/video/progress/1")
        self.assertEqual(status.json()["status"], "error")
        self.assertEqual(status.json()["error"], response.text)

    async def test_failed_transfer_never_reports_completion(self):
        self.process.stdout.feed_data(b"\x00\x00\x00\x18ftypisom")
        self.process.stdout.feed_eof()
        self.process.wait.return_value = 1
        self.process.returncode = 1
        progress = VideoProgress()
        with self.assertRaises(OSError):
            async for _ in stream_video("YE7VzlLtp-4", progress):
                pass
        self.assertNotEqual(progress.percent, 100)
        self.assertNotEqual(progress.status, "done")

    async def test_empty_output_is_not_a_successful_download(self):
        self.process.stdout.feed_eof()
        response = await self.client.get("/video/YE7VzlLtp-4.mp4")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("content-disposition", response.headers)

    async def test_missing_ffmpeg(self):
        self.ffmpeg.return_value = None
        response = await self.client.get("/video/YE7VzlLtp-4.mp4")
        self.assertEqual(response.status_code, 503)
        self.spawn.assert_not_called()

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    async def test_cancelling_stops_download_and_reaps_process(self):
        self.process.stdout.feed_data(b"\x00\x00\x00\x18ftyp")
        self.process.stdout.feed_eof()
        self.process.returncode = None
        with patch("app.services.video_service.os.killpg") as kill_group:
            chunks = stream_video("YE7VzlLtp-4", VideoProgress())
            await anext(chunks)
            await chunks.aclose()
            kill_group.assert_called_once()
            self.process.wait.assert_awaited_once()
