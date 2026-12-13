"""Network-free checks for video URL routing, frame decoding and public results."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sparrow import Sparrow
from sparrow import _video_urls as urls
from sparrow.cli import _normalize_argv
from sparrow.video import is_video_or_stream_source


VIDEO_ID = "Abcd-1234_X"
WATCH = f"https://www.youtube.com/watch?v={VIDEO_ID}"


@pytest.mark.parametrize("url", [
    WATCH + "&list=ignored",
    f"https://youtu.be/{VIDEO_ID}?si=ignored",
    f"https://m.youtube.com/shorts/{VIDEO_ID}",
    f"https://www.youtube-nocookie.com/embed/{VIDEO_ID}",
    f"https://youtube.com/live/{VIDEO_ID}#t=10",
])
def test_video_page_recognition(url):
    assert urls.youtube_video_id(url) == VIDEO_ID
    assert is_video_or_stream_source(url)


def test_only_single_youtube_pages_and_direct_video_links():
    assert is_video_or_stream_source("https://cdn.example/clip.MP4?signature=abc")
    assert is_video_or_stream_source("https://cdn.example/clip.mp4#t=10")
    assert not is_video_or_stream_source("https://cdn.example/image.jpg?file=a.mp4")
    assert not is_video_or_stream_source(f"https://youtube.com.example/watch?v={VIDEO_ID}")
    assert not is_video_or_stream_source(f"https://youtube.com@example.org/watch?v={VIDEO_ID}")
    for path in ("playlist?list=abc", "watch?v=bad", "shorts/", "@channel"):
        with pytest.raises(ValueError, match="one YouTube video"):
            is_video_or_stream_source("https://youtube.com/" + path)


def test_cli_preserves_video_query_parameters():
    for source in (WATCH + "&list=ignored", "https://cdn.example/clip.mp4?key=value&x=3"):
        expected = ["track", "--source", source, "--max-frames", "5"]
        assert _normalize_argv(expected) == expected
        assert _normalize_argv(["track", "source=" + source, "max_frames=5"]) == expected


def test_https_capture_preserves_trust_configuration(monkeypatch):
    key = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    for item in (key, "SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.delenv(item, raising=False)
    monkeypatch.setattr(urls, "_ca_file", lambda: "/etc/example.pem")
    seen = []

    def fail(url):
        seen.append(os.environ.get(key))
        raise RuntimeError("decoder error")

    cv = SimpleNamespace(VideoCapture=fail)
    with pytest.raises(RuntimeError, match="decoder"):
        urls.open_https_capture(cv, "https://cdn.example/clip.mp4")
    assert key not in os.environ
    assert seen == ["ca_file;/etc/example.pem|tls_verify;1"]
    monkeypatch.setenv(key, "ca_file;custom.pem")
    with pytest.raises(RuntimeError, match="decoder"):
        urls.open_https_capture(cv, "https://cdn.example/clip.mp4")
    assert seen[-1] == os.environ[key] == "ca_file;custom.pem"


def test_youtube_optional_dependency_and_unbounded_list(monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "yt_dlp", None)
    model = Sparrow("sparrow", pretrained=False, num_classes=1, task="detect", device="cpu", quiet=True)
    with pytest.raises(ValueError, match="stream=True"):
        model.track(WATCH)
    gen = model(WATCH, stream=True)
    with pytest.raises(ImportError, match="yt-dlp"):
        next(gen)


def test_youtube_prediction_tracking_and_first_frame_fallback(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    captures = []
    calls = []

    class Extractor:
        def __init__(self, opts):
            assert opts["noplaylist"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, url, download):
            calls.append((url, download))
            return {"is_live": False, "formats": [
                {"vcodec": "none", "protocol": "https", "url": "https://cdn.example/audio"},
                {"vcodec": "avc1", "height": 720, "protocol": "https", "url": "file:///excluded"},
                {"vcodec": "avc1", "height": 720, "protocol": "https", "url": "https://cdn.example/video?sig=private"},
                {"vcodec": "avc1", "height": 720, "protocol": "m3u8_native", "url": "https://cdn.example/broken"},
            ]}

    class Capture:
        def __init__(self, url, *args):
            captures.append(self)
            self.url = url
            self.count = 0
            self.closed = False

        def isOpened(self):
            return True

        def read(self):
            if self.url.endswith("/broken") or self.count == 6:
                return False, None
            self.count += 1
            return True, np.full((96, 128, 3), self.count, dtype=np.uint8)

        def get(self, prop):
            return 25 if prop == cv2.CAP_PROP_FPS else 6

        def release(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=Extractor))
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    model = Sparrow("sparrow", pretrained=False, num_classes=1, task="detect", device="cpu", quiet=True)
    stream = model.track(WATCH + "&list=other", stream=True, max_frames=3, vid_stride=2, imgsz=128)
    assert not calls
    results = list(stream)
    assert calls == [(WATCH, False)]
    assert [r.path for r in results] == [f"{WATCH}#frame={i}" for i in [1, 3, 5]]
    assert [r.orig_img.getpixel((0, 0))[0] for r in results] == [1, 3, 5]
    assert all(r.boxes.id is not None for r in results)
    assert captures[0].url.endswith("/broken") and captures[1].url.endswith("sig=private")
    assert len(captures) == 2 and all(c.closed for c in captures)
    pred = model(f"https://youtu.be/{VIDEO_ID}", max_frames=1, imgsz=128)
    assert len(pred) == 1 and pred[0].boxes.id is None
    direct = model("https://cdn.example/clip.mp4?sig=private", max_frames=1, imgsz=128)
    assert direct[0].path == "https://cdn.example/clip.mp4#frame=1"
    assert captures[-1].url.endswith("?sig=private")
    assert calls == [(WATCH, False)] * 2
    assert all(c.closed for c in captures)
