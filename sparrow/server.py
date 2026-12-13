"""Lightweight Production HTTP Server for Sparrow (`sparrow serve`).

Uses `FastAPI` + `uvicorn` automatically when installed, and falls back seamlessly to Python's
built-in multi-threaded `http.server.ThreadingHTTPServer` so `sparrow serve` works with **zero**
extra dependencies out of the box!

Endpoints:
  - `GET  /health`  -> `{"status": "ok", "model": ..., "backend": ...}`
  - `GET  /info`    -> Full model/hardware metadata JSON
  - `POST /predict` -> Accepts raw image bytes (`image/jpeg`, `image/png`) or `multipart/form-data`
                       (`file=...`), with optional query params:
                       `?conf=0.38&iou=0.50&classes=person,car&masks=true&mode=standard&render=false&anonymize=`
"""

from __future__ import annotations

from email.parser import BytesParser
from email.policy import default as _email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageOps

from . import __version__
from .api import Sparrow


def _extract_multipart_file(raw_body: bytes, content_type: str) -> bytes:
    """Extract the first uploaded file payload from `multipart/form-data` using Python 3.13+ safe stdlib."""
    if not raw_body:
        return b""
    mime_blob = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1", errors="ignore") + raw_body
    msg = BytesParser(policy=_email_default_policy).parsebytes(mime_blob)
    if msg.is_multipart():
        fallback: bytes | None = None
        for part in msg.iter_parts():
            payload = part.get_payload(decode=True)
            if not payload:
                continue
            if part.get_filename() is not None:
                return bytes(payload)
            if fallback is None:
                fallback = bytes(payload)
        if fallback is not None:
            return fallback
    return raw_body


def _decode_image_bytes(raw: bytes) -> Image.Image:
    if not raw:
        raise ValueError("Empty image payload.")
    with Image.open(io.BytesIO(raw)) as im:
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:
            pass
        return im.convert("RGB")


def _execute_predict_request(
    sp: Sparrow,
    raw_bytes: bytes,
    params: dict[str, str],
) -> tuple[bytes, str]:
    pil_im = _decode_image_bytes(raw_bytes)
    conf_s = params.get("conf")
    conf = float(conf_s) if conf_s not in (None, "") else None
    iou = float(params.get("iou") or 0.50)
    mode = str(params.get("mode") or "standard")
    masks_s = str(params.get("masks") or "true").strip().lower()
    want_masks = masks_s not in ("false", "0", "no")
    cls_raw = params.get("classes")
    classes = [c.strip() for c in cls_raw.split(",") if c.strip()] if cls_raw else None
    anon_mode = str(params.get("anonymize") or "").strip().lower()
    render = str(params.get("render") or "false").strip().lower() in ("true", "1", "yes")

    res = sp.predict(
        pil_im,
        conf=conf,
        iou=iou,
        classes=classes,
        mode=mode,
        masks=want_masks,
        quiet=True,
    )[0]

    if render or anon_mode in ("blur", "pixelate", "solid"):
        out_im = res.anonymize(mode=anon_mode or "blur") if anon_mode in ("blur", "pixelate", "solid") else res.plot(masks=want_masks)
        buf = io.BytesIO()
        out_im.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), "image/jpeg"

    payload = res.to_dict()
    if want_masks and res.masks is not None and len(res.masks) == len(res.boxes):
        polys = res.masks.xy
        for i, det in enumerate(payload["detections"]):
            if i < len(polys) and len(polys[i]) >= 3:
                det["polygon"] = [[round(float(x), 2), round(float(y), 2)] for x, y in polys[i]]
    return (json.dumps(payload) + "\n").encode("utf-8"), "application/json"


def create_fastapi_app(sp: Sparrow) -> Any:
    """Create an ASGI `FastAPI` app around a thread-safe `Sparrow` model instance."""
    from fastapi import FastAPI, Request, Response  # type: ignore

    app = FastAPI(title="Sparrow Vision API", version=__version__, license_info={"name": "Apache-2.0"})

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": sp.metadata.get("preset", sp.model_spec), "backend": sp.engine.active_tier}

    @app.get("/info")
    def info() -> dict[str, Any]:
        return sp.info()

    @app.post("/predict")
    async def predict_endpoint(request: Request) -> Response:
        ctype = request.headers.get("content-type", "")
        raw_bytes = b""
        if "multipart/form-data" in ctype.lower():
            form = await request.form()
            for val in form.values():
                if hasattr(val, "read"):
                    raw_bytes = await val.read()  # type: ignore[misc]
                    break
        else:
            raw_bytes = await request.body()
        try:
            q_params = {k: str(v) for k, v in request.query_params.items()}
            body_out, media_type = _execute_predict_request(sp, raw_bytes, q_params)
            return Response(content=body_out, media_type=media_type)
        except Exception as exc:
            err = json.dumps({"error": str(exc)}).encode("utf-8")
            return Response(content=err, status_code=400, media_type="application/json")

    return app


def make_stdlib_http_server(sp: Sparrow, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create a zero-dependency multi-threaded HTTP server exposing `/health`, `/info`, and `/predict`."""

    class SparrowHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                payload = {"status": "ok", "model": sp.metadata.get("preset", sp.model_spec), "backend": sp.engine.active_tier}
                self._send(200, (json.dumps(payload) + "\n").encode("utf-8"))
            elif parsed.path == "/info":
                self._send(200, (json.dumps(sp.info()) + "\n").encode("utf-8"))
            else:
                self._send(404, b'{"error":"Not found"}\n')

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/predict":
                self._send(404, b'{"error":"Not found"}\n')
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                ctype = self.headers.get("Content-Type", "")
                raw_body = self.rfile.read(length) if length > 0 else b""
                img_bytes = raw_body
                if "multipart/form-data" in ctype.lower():
                    img_bytes = _extract_multipart_file(raw_body, ctype)
                q_raw = parse_qs(parsed.query)
                params = {k: v[0] for k, v in q_raw.items() if v}
                out_bytes, out_ct = _execute_predict_request(sp, img_bytes, params)
                self._send(200, out_bytes, out_ct)
            except Exception as exc:
                self._send(400, (json.dumps({"error": str(exc)}) + "\n").encode("utf-8"))

    return ThreadingHTTPServer((host, int(port)), SparrowHandler)


def run_server(
    model: str = "sparrow",
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    device: str = "auto",
    backend: str = "auto",
    pretrained: bool = True,
    quiet: bool = False,
) -> None:
    """Launch the Sparrow HTTP inference server (FastAPI/uvicorn if installed, else stdlib HTTP)."""
    sp = Sparrow(model, pretrained=pretrained, device=device, backend=backend, quiet=quiet)
    if not quiet:
        print(f"Sparrow Serve ready at http://{host}:{port}  [model={sp.model_spec}, backend={sp.engine.active_tier}]")
        print("  GET  /health   | GET /info | POST /predict?conf=0.38&classes=person,car&render=false")
    try:
        import uvicorn  # type: ignore

        app = create_fastapi_app(sp)
        uvicorn.run(app, host=host, port=int(port), log_level="warning" if quiet else "info")
        return
    except ImportError:
        pass

    httpd = make_stdlib_http_server(sp, host=host, port=int(port))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
