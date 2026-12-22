"""A single-user, loopback-only browser for running a real Sparrow fine-tune."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zipfile import BadZipFile

from PIL.Image import DecompressionBombError
from yaml import YAMLError

from . import _lesson_data as data
from .trainer import run_training

_SIZE = 192
_CONF = 0.25


def _predictions(boxes, scores, classes, w, h, matches=None):
    rows = []
    for i, (box, score, label) in enumerate(zip(boxes, scores, classes)):
        if score < _CONF:
            continue
        x, y, r, b = map(float, box)
        rows.append(dict(box=[int(label), (x+r)/(2*w), (y+b)/(2*h), (r-x)/w, (b-y)/h],
                         score=round(float(score), 4), hit=None if matches is None else bool(matches[i] >= 0)))
    return rows


class Lesson:
    def __init__(self, model, device, example):
        self.model, self.device, self.example = model, device, example
        self.lock = threading.RLock()
        self.workspace = self.dataset = self.worker = None
        self.cancel = threading.Event()
        self.generation = 0
        self.run = None
        self.state = dict(status="empty")
        self.issued = {}
        self.review = None
        if data.example_path(example).is_file():
            self.prepare("example", b"")

    def prepare(self, kind, body):
        previous = None
        if kind == "extend":
            if not self.review or body != self.review[0]:
                raise ValueError("The reviewed batch changed. Choose the project backup again.")
            # Only an append preserves the exact check images, boxes and ordering.
            best = self.state["history"][self.state["best"]]
            previous = dict(photos=len(self.dataset["train"]), rounds=len(self.state["history"]) - 1,
                            hits=best["hits"], extra=best["extra"])
        elif kind == "example":
            names, rows = data.raccoons(self.example)
        elif kind == "zip":
            names, rows = data.from_zip(body)
        elif kind == "photos":
            obj = json.loads(body)
            names = [obj["name"]]
            rows = [(p["split"], data.decode_photo(p["image"]), p["boxes"]) for p in obj["photos"]]
        else:
            raise ValueError("Choose the example, your photos or a YOLO ZIP.")
        # Commit only after the entire upload passes, so an invalid file cannot
        # destroy an existing run. No user filenames become filesystem paths.
        fresh = tempfile.TemporaryDirectory(prefix="sparrow-learn-")
        try:
            root = Path(fresh.name) / "data"
            if kind == "extend":
                dataset = data.extend_dataset(root, Path(self.workspace.name) / "data", self.dataset, self.review[1])
            else:
                dataset = data.write_dataset(root, names, rows)
        except Exception:
            fresh.cleanup()
            raise
        self._clear()
        self.workspace, self.dataset = fresh, dataset
        self.generation += 1
        self.run = None
        self.issued.clear()
        self.review = None
        settings = {k: self.state[k] for k in ("rounds", "repeat") if previous and k in self.state}
        self.state = dict(status="ready", kind=kind, previous=previous, **settings)

    def snapshot(self):
        with self.lock:
            view = dict(self.state, id=self.generation, dataset=self.dataset, cutoff=_CONF, size=_SIZE,
                        maxImages=data.MAX_IMAGES, issued=bool(self.issued))
            if self.state["status"] == "running":
                view["elapsed"] = round(time.monotonic() - self.started, 1)
                view["stopping"] = self.cancel.is_set()
                try:
                    progress = json.loads((self.run / "progress.json").read_text())
                    view["progress"] = {k: progress.get(k) for k in ("epoch", "batch", "total_batches", "status")}
                except (OSError, ValueError):
                    pass
            return json.dumps(view, allow_nan=False).encode()

    def start(self, rounds, repeat=False):
        if not self.dataset or type(rounds) is not int or rounds not in (8, 12, 24):
            raise ValueError("Choose the photos and a run length first.")
        self.run = Path(self.workspace.name) / "fit"
        self.review = None
        if self.run.exists():
            # Only this lesson's own previous, temporary training output.
            shutil.rmtree(self.run)
        self.cancel.clear()
        self.started = time.monotonic()
        self.state = dict(status="running", kind=self.state["kind"], rounds=rounds, repeat=repeat, history=[], best=None,
                          previous=self.state.get("previous"))
        self.worker = threading.Thread(target=self._train, args=(repeat,), name="sparrow-learn")
        self.worker.start()

    def _check(self, epoch, images, predictions, matches):
        grouped = {}
        for im in images:
            iid = im["id"]
            grouped[Path(im["file_name"]).name] = _predictions(
                *predictions[iid], im["width"], im["height"], matches.get(iid, []))
        by_photo = [grouped[p["file"]] for p in self.dataset["val"]]
        hits = sum(row["hit"] for rows in by_photo for row in rows)
        record = dict(epoch=epoch, boxes=by_photo, hits=hits, extra=sum(map(len, by_photo))-hits)
        # Expose an epoch only after its checkpoint was committed.
        if epoch:
            self.pending = record
        else:
            with self.lock:
                self.state["history"].append(record)

    def _event(self, event):
        with self.lock:
            if event["event"] == "start":
                self.state["device"] = event["device"]
            elif event["event"] == "epoch":
                self.state["best"] = event["best_epoch"]
                self.state["history"].append(dict(self.pending, loss=event["loss"]))
                if self.cancel.is_set() and event["epoch"] < self.state["rounds"]:
                    raise KeyboardInterrupt

    def _train(self, repeat):
        final = "complete"
        error = None
        try:
            run_training(
                model_or_path=self.model, data=self.run.parent / "data/data.yaml",
                output_dir=self.run, device=self.device, task="detect",
                epochs=self.state["rounds"], imgsz=_SIZE, batch=min(3, len(self.dataset["train"])),
                workers=0, amp=False, seed=42, lr=0.0015, warmup_epochs=2, mosaic=0, close_mosaic=0,
                audit="off", previews=0, val_every=1, quiet=True, on_event=self._event, _on_validation=self._check,
                _min_train_views=24 if repeat else 0,
            )
        except KeyboardInterrupt:
            final = "stopped"
        except Exception as exc:
            final, error = "failed", str(exc)
            traceback.print_exc()
        with self.lock:
            self.state.update(status=final, error=error, elapsed=round(time.monotonic()-self.started, 1))

    def detector(self):
        from .api import Sparrow

        if not self.state.get("best"):
            raise ValueError("Finish training first.")
        model = Sparrow(self.run / "weights/best.pt", device=self.device, backend="pytorch", quiet=True)

        def predict(image):
            boxes = model(image, imgsz=_SIZE, rect=False, conf=_CONF, iou=0.5, max_det=60, masks=False)[0].boxes
            return _predictions(boxes.xyxy, boxes.conf, boxes.cls, *image.size)

        return predict

    def project(self, body):
        if not self.state.get("best"):
            raise ValueError("Finish training first.")
        if body:
            photos = json.loads(body)
            if not isinstance(photos, list) or not 1 <= len(photos) <= data.MAX_IMAGES:
                raise ValueError("Choose a small batch of new photos.")
            blobs = [data.decode_photo(p) for p in photos]
        elif self.state.get("kind") == "example":
            blobs = data.raccoons(self.example, review=True)
        else:
            raise ValueError("Choose new photos to label.")
        archive, issued, suggestions = data.review_project(
            Path(self.workspace.name) / "data", self.dataset, blobs, self.detector())
        self.issued.update(issued)
        self.review = None
        return archive, len(issued), suggestions

    def preview(self, body):
        self.review = None
        if not self.issued:
            raise ValueError("Make a review project from this run first.")
        rows, skipped = data.reviewed_photos(body, self.dataset, self.issued)
        token = secrets.token_hex(16)
        self.review = token.encode(), rows
        return dict(token=token, photos=len(rows), boxes=sum(len(b) for _, b in rows),
                    empty=sum(not b for _, b in rows), skipped=skipped)

    def _clear(self):
        if not self.workspace:
            return
        if os.environ.get("SPARROW_CACHE_DIR"):
            # The normal dataset importer honors a global cache override. Remove
            # only this unique temporary workspace's converted box labels.
            from .datasets import _user_dataset_cache

            folder = _user_dataset_cache(Path(self.workspace.name) / "data/.sparrow_cache")
            for split in ("train", "val"):
                for path in folder.glob(f"{split}_yolo_*.json"):
                    path.unlink(missing_ok=True)
        self.workspace.cleanup()

    def close(self):
        self.cancel.set()
        if self.worker:
            self.worker.join()
        self._clear()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body, mime="application/json", status=200, name=None, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; "
                         "img-src 'self' blob: data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                         "base-uri 'none'; form-action 'none'")
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        for key, value in (headers or {}).items():
            self.send_header(key, str(value))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _allowed(self, write=False):
        host = f"127.0.0.1:{self.server.server_port}"
        return (self.headers.get("Host") == host and self.headers.get("Origin", "http://" + host) == "http://" + host
                and (not write or self.headers.get("X-Sparrow") == self.server.token))

    def do_GET(self):
        if not self._allowed():
            return self.send_error(403)
        if self.path in ("/", "/index.html"):
            return self._send(self.server.page, "text/html; charset=utf-8")
        app = self.server.lesson
        if self.path == "/state":
            return self._send(app.snapshot())
        with app.lock:
            if app.dataset:
                root = Path(app.workspace.name) / "data"
                if self.path == "/dataset.zip":
                    return self._send(data.dataset_zip(root), "application/zip", name="sparrow-data.zip")
                if self.path == "/best.pt" and app.state.get("best") and app.state["status"] != "running":
                    return self._send((app.run / "weights/best.pt").read_bytes(),
                                      "application/octet-stream", name="best.pt")
                for split in ("val", "train"):
                    for i, p in enumerate(app.dataset[split]):
                        if self.path == f"/photo/{app.generation}/{split}/{i}":
                            return self._send((root / split / "images" / p["file"]).read_bytes(), "image/jpeg")
        self.send_error(404)

    def do_POST(self):
        if not self._allowed(write=True):
            return self.send_error(403)
        app = self.server.lesson
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= data.MAX_BYTES:
                raise ValueError("Choose fewer photos. The lesson accepts up to 64 MB per upload.")
            body = self.rfile.read(length)
            with app.lock:
                if self.headers.get("X-Dataset") != str(app.generation):
                    raise ValueError("Your dataset changed in another tab. Refresh this page.")
                if self.path == "/stop":
                    app.cancel.set()
                elif app.state["status"] == "running":
                    raise ValueError("Training is running. Stop after the current round to make changes.")
                elif self.path == "/start":
                    settings = json.loads(body)
                    app.start(settings["rounds"], settings.get("repeat") is True)
                elif self.path == "/predict":
                    image = data.open_photo(body)
                    return self._send(json.dumps(app.detector()(image)).encode())
                elif self.path == "/project":
                    archive, photos, suggestions = app.project(body)
                    return self._send(archive, "application/zip", name="sparrow-review.zip",
                                      headers={"X-Photos": photos, "X-Suggestions": suggestions})
                elif self.path == "/reviewed":
                    return self._send(json.dumps(app.preview(body)).encode())
                else:
                    app.prepare(self.path[1:], body)
                reply = app.snapshot()
            self._send(reply)
        except (BrokenPipeError, ConnectionResetError):
            return
        except ValueError as exc:
            self._send(json.dumps({"error": str(exc)}).encode(), status=400)
        except (KeyError, TypeError, BadZipFile, OSError, RuntimeError, DecompressionBombError,
                YAMLError, OverflowError, RecursionError):
            reason = ("Could not load the raccoons. Check your connection or use --example with a local ZIP."
                      if self.path == "/example" else "Check the photo or ZIP and try again.")
            self._send(json.dumps({"error": reason}).encode(), status=400)


def serve(port, model, device, example, open_browser):
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    with ThreadingHTTPServer(("127.0.0.1", port), _Handler) as server:
        server.token = secrets.token_hex(24)
        page = Path(__file__).with_name("learn.html").read_text(encoding="utf-8")
        server.page = page.replace("__SESSION__", server.token).encode()
        server.lesson = Lesson(model, device, example)
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"Train Sparrow at {address}\nKeep this terminal open. Ctrl+C ends the temporary session.", flush=True)
        try:
            if open_browser:
                webbrowser.open(address)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.lesson.close()
