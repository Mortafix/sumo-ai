import asyncio
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache

import anyio

from app.services.youtube_proxy import ffmpeg_proxy, youtube_proxy_url

logger = logging.getLogger(__name__)
_downloads = asyncio.BoundedSemaphore(4)
_quality_lookups = asyncio.BoundedSemaphore(3)
_READ_TIMEOUT = 45
_YT_DLP = (
    sys.executable, "-m", "yt_dlp",
    "--ignore-config", "--no-cache-dir", "--no-playlist",
    "--quiet", "--no-warnings", "--match-filter", "!is_live",
    "--socket-timeout", "15", "--retries", "1", "--extractor-retries", "1",
)


class VideoDownloadError(Exception):
    pass


def _yt_dlp_env(media_proxy: str | None = None) -> dict[str, str] | None:
    proxy = youtube_proxy_url()
    if not proxy:
        return None
    # Keep proxy credentials out of argv and leave other application requests alone.
    env = {
        **os.environ, "https_proxy": proxy, "HTTPS_PROXY": proxy,
        "no_proxy": "", "NO_PROXY": "",
    }
    if media_proxy:
        # FFmpeg uses http_proxy even for HTTPS inputs and their redirects.
        env.update(http_proxy=media_proxy, HTTP_PROXY=media_proxy)
    return env


def _extractor_error(stderr: bytes) -> str | None:
    # Never forward raw stderr: it can contain signed media URLs or credentials.
    message = stderr.lower()
    if b"sign in to confirm" in message or b"login required" in message:
        return "YouTube richiede una verifica di accesso per questo video sul server."
    if b"no module named yt_dlp" in message:
        return "yt-dlp non è installato nell'ambiente Python del server."
    if b"proxyerror" in message or b"proxy authentication" in message:
        return "Impossibile collegarsi al proxy YouTube del server."
    if b"private video" in message:
        return "Il video è privato."
    if b"http error 429" in message:
        return "YouTube ha limitato le richieste. Riprova più tardi."
    if b"http error 403" in message:
        return "YouTube ha negato l'accesso al video."
    return None


async def video_qualities(video_id: str) -> list[int]:
    if _quality_lookups.locked():
        raise VideoDownloadError("Qualità video non disponibili. Riprova tra poco.")

    async with _quality_lookups:
        try:
            result = await asyncio.to_thread(
                subprocess.run,
                [*_YT_DLP, "--simulate", "--print",
                 "%(formats.:.{width,height,vcodec,acodec,has_drm})j",
                 f"https://www.youtube.com/watch?v={video_id}"],
                capture_output=True, timeout=20, check=True, env=_yt_dlp_env(),
            )
            formats = json.loads(result.stdout)
            if not isinstance(formats, list):
                raise ValueError("Invalid format list")
        except subprocess.CalledProcessError as exc:
            detail = _extractor_error(exc.stderr or b"") or "Impossibile leggere le qualità del video."
            logger.warning("video_qualities video_id=%s exit=%s detail=%s", video_id, exc.returncode, detail)
            raise VideoDownloadError(detail) from exc
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise VideoDownloadError("Impossibile leggere le qualità del video.") from exc

    playable = [fmt for fmt in formats if isinstance(fmt, dict) and not fmt.get("has_drm")]
    has_audio = any(
        fmt.get("vcodec") == "none" and fmt.get("acodec") != "none" for fmt in playable
    )
    # Match yt-dlp's resolution ordering for both landscape and portrait videos.
    return sorted({
        min(fmt["width"], fmt["height"]) for fmt in playable
        if fmt.get("width") and fmt.get("height") and fmt.get("vcodec") not in (None, "none")
        and (has_audio or fmt.get("acodec") != "none")
    }, reverse=True)


def _video_format(quality: int | None) -> str:
    if quality is None:
        return "bv*+ba[ext=m4a]/bv*+ba/b"

    def at_resolution(selector: str) -> str:
        return (
            f"({selector}[height={quality}][width>={quality}]/"
            f"{selector}[width={quality}][height>{quality}])"
        )

    return f"{at_resolution('bv*')}+(ba[ext=m4a]/ba)/{at_resolution('b')}"


@dataclass
class VideoProgress:
    status: str = "preparing"
    resolution: str | None = None
    percent: int | None = None
    bytes_sent: int = 0
    error: str | None = None

    async def read_metadata(self, stderr: asyncio.StreamReader) -> str | None:
        # yt-dlp sends --print to stderr when the MP4 itself goes to stdout.
        duration = 0.0
        failure = None
        async for line in stderr:
            if line.startswith(b"SUMO "):
                fields = line.split()
                if len(fields) != 4:
                    continue
                _, length, width, height = fields
                if width.isdigit() and height.isdigit():
                    self.resolution = f"{int(width)} × {int(height)}"
                with suppress(ValueError):
                    duration = float(length)
            elif duration > 0 and line.startswith(b"out_time_us="):
                with suppress(ValueError):
                    seconds = int(line.partition(b"=")[2]) / 1_000_000
                    # The muxer can reach the end before the final bytes are sent.
                    percent = min(99, int(seconds / duration * 100))
                    self.percent = max(self.percent or 0, percent)
            elif line.startswith(b"ERROR:") or b"No module named yt_dlp" in line:
                failure = _extractor_error(line) or failure
        return failure


@lru_cache(maxsize=1)
def _ffmpeg_input_args(executable: str) -> str:
    # Bounded HTTP requests speed up long downloads on FFmpeg builds that support them.
    try:
        info = subprocess.run(
            [executable, "-hide_banner", "-h", "protocol=http"],
            capture_output=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if b"-request_size " in info.stdout:
        return "-request_size 8388608 -multiple_requests 1"
    return ""


async def stream_video(
    video_id: str, progress: VideoProgress, quality: int | None = None
) -> AsyncIterator[bytes]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise VideoDownloadError("Download video non configurato sul server.")
    if _downloads.locked():
        raise VideoDownloadError("Troppi download in corso. Riprova tra poco.")

    async with _downloads, ffmpeg_proxy(youtube_proxy_url()) as media_proxy:
        options = await asyncio.to_thread(_ffmpeg_input_args, ffmpeg)
        if media_proxy:
            options = f"-http_proxy {media_proxy} {options}".rstrip()
        input_args = ("--downloader-args", f"ffmpeg_i:{options}") if options else ()
        process = await asyncio.create_subprocess_exec(
            *_YT_DLP,
            "--format-sort-force", "--format-sort", "res,fps,hdr:12",
            "--format", _video_format(quality),
            "--print", "before_dl:SUMO %(duration)s %(width)s %(height)s",
            "--no-simulate", "--downloader", "ffmpeg",
            *input_args,
            # FFmpeg normally writes MPEG-TS to stdout. Fragmented MP4 is seek-free.
            "--downloader-args",
            "ffmpeg_o:-progress pipe:2 -f mp4 -movflags frag_keyframe+empty_moov+default_base_moof",
            "--output", "-", f"https://www.youtube.com/watch?v={video_id}",
            env=_yt_dlp_env(media_proxy),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        metadata = asyncio.create_task(progress.read_metadata(process.stderr))
        try:
            # Check the container before the response commits its attachment headers.
            try:
                header = await asyncio.wait_for(process.stdout.readexactly(8), _READ_TIMEOUT)
            except asyncio.TimeoutError as exc:
                raise VideoDownloadError("YouTube non risponde. Riprova tra poco.") from exc
            except asyncio.IncompleteReadError:
                # The child can close stdout before we receive its final error on stderr.
                failure = await metadata
                if failure:
                    logger.warning("video_download video_id=%s detail=%s", video_id, failure)
                    raise VideoDownloadError(failure)
                header = b""
            if header[4:] != b"ftyp":
                if media_proxy and progress.resolution:
                    raise VideoDownloadError(
                        "Qualità individuata, ma il download tramite proxy non è partito."
                    )
                if quality is not None:
                    raise VideoDownloadError(
                        f"Download a {quality}p non disponibile. Prova un'altra qualità."
                    )
                raise VideoDownloadError("MP4 non disponibile per questo video. Riprova più tardi.")
            progress.status = "downloading"
            yield header
            progress.bytes_sent += len(header)
            while chunk := await asyncio.wait_for(process.stdout.read(64 * 1024), _READ_TIMEOUT):
                yield chunk
                progress.bytes_sent += len(chunk)
            if await process.wait() != 0:
                # Abort the HTTP transfer instead of marking a truncated file complete.
                raise OSError("Download video interrotto.")
            progress.status = "done"
            progress.percent = 100
        finally:
            if process.returncode is None:
                # Stop both yt-dlp and its FFmpeg child when the browser cancels.
                with suppress(ProcessLookupError):
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
            with anyio.CancelScope(shield=True):
                # The metadata reader owns stderr, so drain only stdout here.
                await process.stdout.read()
                await process.wait()
                await metadata
