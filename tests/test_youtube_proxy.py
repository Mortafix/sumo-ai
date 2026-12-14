import asyncio
import base64
import ssl
import unittest
from unittest.mock import AsyncMock, Mock, patch

from app.services.youtube_proxy import ffmpeg_proxy


class YouTubeProxyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        server = Mock(wait_closed=AsyncMock(), sockets=[Mock()])
        server.sockets[0].getsockname.return_value = ("127.0.0.1", 12345)
        with patch("asyncio.start_server", return_value=server) as listen:
            relay = ffmpeg_proxy("https://user:p%40ss@proxy.example.com:8443")
            await relay.__aenter__()
            self.addAsyncCleanup(relay.__aexit__, None, None, None)
            self.accept = listen.await_args.args[0]
        self.remote = asyncio.StreamReader()
        self.upstream = Mock(drain=AsyncMock())
        self.connect = AsyncMock(return_value=(self.remote, self.upstream))

    async def request(self, data):
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        done = asyncio.Event()
        writer = Mock(drain=AsyncMock(), is_closing=Mock(return_value=False))
        writer.close.side_effect = done.set
        with patch("asyncio.open_connection", self.connect):
            self.accept(reader, writer)
            await asyncio.wait_for(done.wait(), 1)
        return b"".join(call.args[0] for call in writer.write.call_args_list)

    async def test_authenticated_tls_tunnel_forwards_only_media(self):
        self.remote.feed_data(b"HTTP/1.1 200 OK\r\n\r\nmedia")
        self.remote.feed_eof()
        response = await self.request(
            b"CONNECT rr1---sn-a.googlevideo.com:443 HTTP/1.1\r\nX-Extra: ignored\r\n\r\nhello"
        )
        self.assertEqual(self.connect.await_args.args, ("proxy.example.com", 8443))
        tls = self.connect.await_args.kwargs["ssl"]
        self.assertTrue(tls.check_hostname)
        self.assertEqual(tls.verify_mode, ssl.CERT_REQUIRED)
        sent = b"".join(call.args[0] for call in self.upstream.write.call_args_list)
        self.assertEqual(sent, (
            b"CONNECT rr1---sn-a.googlevideo.com:443 HTTP/1.1\r\n"
            b"Host: rr1---sn-a.googlevideo.com:443\r\nProxy-Authorization: Basic "
            + base64.b64encode(b"user:p@ss") + b"\r\n\r\nhello"
        ))
        self.assertEqual(response, b"HTTP/1.1 200 Connection established\r\n\r\nmedia")
        self.upstream.close.assert_called_once()

    async def test_unrelated_destinations_are_rejected_before_connection(self):
        for request in (
            b"CONNECT rr.googlevideo.com.example.org:443",
            b"CONNECT rr.googlevideo.com:80",
            b"CONNECT 127.0.0.1:443",
            b"GET https://rr.googlevideo.com/",
        ):
            response = await self.request(request + b" HTTP/1.1\r\n\r\n")
            self.assertIn(b"403 Forbidden", response)
        self.connect.assert_not_awaited()

    async def test_proxy_refusal_stops_transfer_without_direct_retry_or_private_headers(self):
        self.remote.feed_data(b"HTTP/1.1 407 Proxy Authentication Required\r\nX-Extra: private\r\n\r\n")
        with self.assertLogs("app.services.youtube_proxy", level="WARNING") as logs:
            response = await self.request(b"CONNECT rr.googlevideo.com:443 HTTP/1.1\r\n\r\n")
        self.connect.assert_awaited_once()
        self.assertEqual(self.connect.await_args.args, ("proxy.example.com", 8443))
        self.assertEqual(response, b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
        self.assertIn("407", logs.output[0])
        self.assertNotIn("private", logs.output[0])
        self.upstream.close.assert_called_once()
