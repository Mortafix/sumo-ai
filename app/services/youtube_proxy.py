import asyncio
import base64
import logging
import re
import ssl
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import getenv
from urllib.parse import quote, unquote, urlsplit

import anyio
import certifi

logger = logging.getLogger(__name__)


def youtube_proxy_url() -> str | None:
    host = getenv("PROXY_IP")
    port = getenv("PROXY_PORT")
    if not host or not port:
        return None

    user = getenv("PROXY_USER")
    password = getenv("PROXY_PWD", "")
    auth = f"{quote(user, safe='')}:{quote(password, safe='')}@" if user else ""
    return f"https://{auth}{host}:{port}"


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while block := await reader.read(64 * 1024):
        writer.write(block)
        await writer.drain()


@asynccontextmanager
async def ffmpeg_proxy(proxy_url: str | None) -> AsyncIterator[str | None]:
    """Adapt FFmpeg's HTTP CONNECT client to the configured HTTPS proxy."""
    if not proxy_url:
        yield None
        return

    proxy = urlsplit(proxy_url)
    tls = ssl.create_default_context(cafile=certifi.where())
    auth = b""
    if proxy.username:
        credentials = f"{unquote(proxy.username)}:{unquote(proxy.password or '')}"
        auth = b"Proxy-Authorization: Basic " + base64.b64encode(credentials.encode()) + b"\r\n"

    connections = set()

    async def connect(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        upstream = None
        transfers = []
        try:
            request = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            # Only YouTube media tunnels are allowed. Never forward arbitrary headers.
            match = re.fullmatch(
                rb"CONNECT ((?:[a-zA-Z0-9-]+\.)+googlevideo\.com:443) HTTP/1\.[01]",
                request.split(b"\r\n", 1)[0],
            )
            if not match:
                writer.write(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                return

            target = match[1]
            remote, upstream = await asyncio.wait_for(
                asyncio.open_connection(proxy.hostname, proxy.port, ssl=tls), 15,
            )
            upstream.write(b"CONNECT " + target + b" HTTP/1.1\r\nHost: " + target + b"\r\n" + auth + b"\r\n")
            await upstream.drain()
            reply = await asyncio.wait_for(remote.readuntil(b"\r\n\r\n"), 15)
            status = re.match(rb"HTTP/1\.[01] (\d{3})\b", reply)
            code = int(status[1]) if status else None
            if code != 200:
                logger.warning("media_proxy CONNECT failed status=%s", code)
                writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                return

            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await writer.drain()
            transfers = [
                asyncio.create_task(_copy(reader, upstream)),
                asyncio.create_task(_copy(remote, writer)),
            ]
            await asyncio.wait(transfers, return_when=asyncio.FIRST_COMPLETED)
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError) as exc:
            if not writer.is_closing():
                logger.warning("media_proxy connection failed error=%s", type(exc).__name__)
                writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
        finally:
            for transfer in transfers:
                transfer.cancel()
            writer.close()
            if upstream:
                upstream.close()
            await asyncio.gather(*transfers, return_exceptions=True)

    def accept(reader, writer):
        task = asyncio.create_task(connect(reader, writer))
        connections.add(task)
        task.add_done_callback(connections.discard)

    # One ephemeral listener per download. Never expose it on an external interface.
    server = await asyncio.start_server(accept, "127.0.0.1", 0, limit=8192)
    try:
        port = server.sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.close()
        with anyio.CancelScope(shield=True):
            for task in connections:
                task.cancel()
            await asyncio.gather(*connections, return_exceptions=True)
            await server.wait_closed()
