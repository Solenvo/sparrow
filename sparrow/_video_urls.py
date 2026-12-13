"""HTTPS video capture and optional resolution of individual YouTube videos."""

from __future__ import annotations

import os
from pathlib import Path
import re
import ssl
import threading
from typing import Any
from urllib.parse import parse_qs, urlsplit


_capture_lock = threading.Lock()


def _ca_file() -> str | None:
    """Find a CA bundle when the wheel's FFmpeg looks outside the OS trust paths."""
    bundle = ssl.get_default_verify_paths().cafile
    if bundle is None and Path("/etc/ssl/certs/ca-certificates.crt").is_file():
        bundle = "/etc/ssl/certs/ca-certificates.crt"
    if bundle is None:
        try:
            import certifi
        except ImportError:
            return None
        bundle = certifi.where()
    return bundle if not set(";|").intersection(bundle) else None


def open_https_capture(cv2: Any, url: str, *args):
    """Set FFmpeg's trust bundle only while opening an HTTPS capture."""
    # OpenCV exposes FFmpeg options only through a process-wide variable.
    # Keep user settings intact and serialize our opens, never frame reads.
    key = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    with _capture_lock:
        if key in os.environ or "SSL_CERT_FILE" in os.environ or "SSL_CERT_DIR" in os.environ:
            return cv2.VideoCapture(url, *args)
        bundle = _ca_file()
        if not bundle:
            return cv2.VideoCapture(url, *args)
        options = f"ca_file;{bundle}|tls_verify;1"
        os.environ[key] = options
        try:
            return cv2.VideoCapture(url, *args)
        finally:
            if os.environ.get(key) == options:
                del os.environ[key]


def youtube_video_id(source: Any) -> str | None:
    """Recognize video pages without loading the optional extractor or contacting YouTube."""
    if not isinstance(source, str) or not source.strip().lower().startswith(("https://", "http://")):
        return None
    url = urlsplit(source.strip())
    host = url.netloc.lower().removeprefix("www.")
    parts = url.path.strip("/").split("/")
    if host == "youtu.be":
        video_id = parts[0] if len(parts) == 1 else ""
    elif host in {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        if parts == ["watch"]:
            video_id = parse_qs(url.query).get("v", [""])[0]
        elif len(parts) == 2 and parts[0] in {"shorts", "embed", "live"}:
            video_id = parts[1]
        else:
            video_id = ""
    else:
        return None
    if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id):
        raise ValueError("Provide a link to one YouTube video, such as https://www.youtube.com/watch?v=VIDEO_ID.")
    return video_id


class _VideoCapture:
    """Return the test frame once and keep release from racing a network read."""

    def __init__(self, cap: Any, first: Any) -> None:
        self._cap = cap
        self._first = first
        self._lock = threading.Lock()

    def read(self):
        with self._lock:
            if self._first is not None:
                first, self._first = self._first, None
                return True, first
            return self._cap.read()

    def release(self):
        with self._lock:
            self._cap.release()

    def get(self, prop):
        return self._cap.get(prop)


def _stream_urls(info: dict) -> list[str]:
    # OpenCV may open an AV1 stream but fail to decode it. Prefer H.264 and
    # try a different transport before falling back to another codec.
    candidates = {}
    for fmt in info.get("formats") or [info]:
        url = fmt.get("url") or ""
        codec = fmt.get("vcodec") or "none"
        protocol = fmt.get("protocol")
        if not url.startswith("https://") or codec == "none" or fmt.get("has_drm"):
            continue
        if protocol not in {"https", "m3u8", "m3u8_native"}:
            continue
        height = fmt.get("height") or 0
        if height > 720:
            continue
        key = (not codec.startswith(("avc", "h264")), protocol == "https")
        if key not in candidates or height > candidates[key][0]:
            candidates[key] = (height, url)
    return [candidates[key][1] for key in sorted(candidates)]


def open_youtube(video_id: str, cv2: Any) -> tuple[_VideoCapture, bool]:
    """Open the first decodable rendition without saving media or publishing its signed URL."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise ImportError('YouTube links require yt-dlp. Install with pip install -U "yt-dlp[default]".') from exc

    options = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": 12,
        "extractor_retries": 1,
        "js_runtimes": {"deno": {}, "node": {}},
        "format": "best/bestvideo",
    }
    try:
        with yt_dlp.YoutubeDL(options) as dl:
            info = dl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    except yt_dlp.utils.DownloadError:
        raise RuntimeError(
            "Could not resolve this YouTube video. Check public availability, update yt-dlp[default] "
            "and install a supported JavaScript runtime such as Deno or Node.js."
        ) from None

    params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 12000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 12000]
    for url in _stream_urls(info):
        cap = None
        try:
            cap = open_https_capture(cv2, url, cv2.CAP_FFMPEG, params)
            if cap.isOpened():
                ok, first = cap.read()
                if ok and first is not None:
                    return _VideoCapture(cap, first), bool(info.get("is_live"))
        except cv2.error:
            pass
        if cap is not None:
            cap.release()
    raise RuntimeError(
        "No readable YouTube stream found. Check that OpenCV supports FFmpeg or use a local video file."
    )
