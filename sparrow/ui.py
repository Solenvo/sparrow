"""Zero-pollution, resize-proof terminal UI for Sparrow training, evaluation, and inference.

Design guarantees:
1. Never soft-wraps: visible character length (excluding 0-width ANSI escapes) is strictly
   clamped to `terminal_columns - 2` on every render tick across 3 responsive layouts.
2. Resize-safe: uses ANSI `\\r\\033[2K` (erase entire line) when supported or exact space
   overwriting when ANSI is unavailable, preventing smeared orphan lines on window resize.
3. Non-TTY clean: automatically switches to sparse milestone logging (`25%, 50%, 75%, 100%`)
   when stdout/stderr is redirected to a file, CI runner, or background daemon.
4. Rate-limited (`<= 10 Hz`): adds near-zero overhead even at >1,800 FPS inference speeds.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
from typing import TextIO

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_VT_INITIALIZED = False


def _enable_windows_vt() -> bool:
    global _VT_INITIALIZED
    if os.name != "nt":
        return True
    if _VT_INITIALIZED:
        return True
    _VT_INITIALIZED = True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        for std_id in (-11, -12):  # STD_OUTPUT_HANDLE, STD_ERROR_HANDLE
            handle = kernel32.GetStdHandle(std_id)
            mode = ctypes.c_uint32(0)
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
        return True
    except Exception:
        return bool(os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM"))


def supports_ansi(stream: TextIO | None = None) -> bool:
    s = stream or sys.stdout
    if os.environ.get("NO_COLOR") or os.environ.get("TERM", "").lower() == "dumb":
        return False
    if not hasattr(s, "isatty") or not s.isatty():
        return False
    return _enable_windows_vt()


def supports_unicode(stream: TextIO | None = None) -> bool:
    s = stream or sys.stdout
    enc = (getattr(s, "encoding", None) or "").lower()
    return "utf" in enc


def visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def clamp_to_width(text: str, max_width: int) -> str:
    """Truncate `text` to `max_width` visible characters while preserving ANSI resets."""
    if max_width <= 0:
        return ""
    if visible_len(text) <= max_width:
        return text
    has_ansi = "\x1b[" in text
    if not has_ansi:
        return text[: max_width - 1] + "…" if max_width >= 2 and supports_unicode() else text[:max_width]
    out: list[str] = []
    vis = 0
    idx = 0
    limit = max(1, max_width - 1)
    while idx < len(text) and vis < limit:
        m = _ANSI_RE.match(text, idx)
        if m:
            out.append(m.group(0))
            idx = m.end()
        else:
            out.append(text[idx])
            vis += 1
            idx += 1
    out.append("\x1b[0m")
    return "".join(out)


def fmt_seconds(sec: float) -> str:
    if not sec or sec < 0 or sec != sec:
        return "00:00"
    s = int(round(sec))
    if s < 3600:
        return f"{s // 60:02d}:{s % 60:02d}"
    h = s // 3600
    m = (s % 3600) // 60
    return f"{h:d}h{m:02d}m"


class Style:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)


class AdaptiveProgressBar:
    """Single-line resize-proof progress bar with non-TTY milestone fallback."""

    def __init__(
        self,
        total: int,
        prefix: str = "",
        *,
        stream: TextIO | None = None,
        min_interval: float = 0.10,
        leave: bool = False,
        quiet: bool = False,
    ):
        self.total = max(1, int(total))
        self.prefix = prefix.strip()
        self.stream = stream or sys.stderr
        self.min_interval = float(min_interval)
        self.leave = bool(leave)
        self.quiet = bool(quiet)
        self.is_tty = bool(hasattr(self.stream, "isatty") and self.stream.isatty())
        self.ansi = supports_ansi(self.stream)
        self.unicode = supports_unicode(self.stream)
        self.style = Style(self.ansi)
        self.start_t = time.perf_counter()
        self.last_draw_t = 0.0
        self.last_width = 0
        self.current = 0
        self._next_milestone = 0.25

    def _term_cols(self) -> int:
        try:
            cols = shutil.get_terminal_size((88, 24)).columns
            return max(32, int(cols))
        except Exception:
            return 88

    def _bar_str(self, frac: float, width: int) -> str:
        frac = max(0.0, min(1.0, frac))
        filled = int(round(frac * width))
        if self.unicode:
            bar = "━" * filled + "─" * (width - filled)
        else:
            bar = "#" * filled + "-" * (width - filled)
        return self.style.cyan(bar[:filled]) + self.style.dim(bar[filled:]) if self.ansi else bar

    def format_line(self, step: int, metrics: dict[str, str | float] | None = None, cols: int | None = None) -> str:
        cols = self._term_cols() if cols is None else max(32, int(cols))
        budget = max(24, cols - 2)
        elapsed = max(1e-6, time.perf_counter() - self.start_t)
        frac = min(1.0, max(0.0, step / float(self.total)))
        rate = step / elapsed if step > 0 else 0.0
        eta = (self.total - step) / rate if rate > 1e-9 else 0.0
        pct = int(round(frac * 100))

        kv_parts: list[str] = []
        if metrics:
            for k, v in metrics.items():
                if isinstance(v, float):
                    kv_parts.append(f"{k}={v:.3f}" if abs(v) < 100 else f"{k}={v:.1f}")
                else:
                    kv_parts.append(f"{k}={v}")

        rate_s = f"{rate:.1f}it/s" if rate >= 1.0 else (f"{1.0 / rate:.2f}s/it" if rate > 0 else "--")
        eta_s = fmt_seconds(eta)

        if budget >= 104:
            bar = self._bar_str(frac, 16)
            meta_s = "  ".join(kv_parts)
            dot = "•" if self.unicode else "|"
            sep = "│" if self.unicode else "|"
            base = f"{self.prefix} [{bar}] {pct:3d}% {step}/{self.total} {dot} {rate_s} {dot} ETA {eta_s}"
            line = f"{base} {sep} {meta_s}" if meta_s else base
        elif budget >= 68:
            bar = self._bar_str(frac, 10)
            short_kv = " ".join(kv_parts[:3])
            base = f"{self.prefix} [{bar}] {pct:3d}% ETA {eta_s}"
            line = f"{base} | {short_kv}" if short_kv else base
        else:
            short_kv = kv_parts[0] if kv_parts else ""
            base = f"{self.prefix} {pct:3d}% ({eta_s})"
            line = f"{base} {short_kv}".strip()

        return clamp_to_width(line.strip(), budget)

    def update(self, step: int, metrics: dict[str, str | float] | None = None, *, force: bool = False) -> None:
        if self.quiet:
            return
        self.current = int(step)
        now = time.perf_counter()
        is_done = self.current >= self.total

        if not self.is_tty:
            frac = self.current / float(self.total)
            if force or is_done or frac >= self._next_milestone:
                while self._next_milestone <= frac:
                    self._next_milestone += 0.25
                line = self.format_line(self.current, metrics, cols=110)
                self.stream.write(_ANSI_RE.sub("", line) + "\n")
                self.stream.flush()
            return

        if not force and not is_done and (now - self.last_draw_t) < self.min_interval:
            return
        self.last_draw_t = now
        cols = self._term_cols()
        line = self.format_line(self.current, metrics, cols=cols)
        vis = visible_len(line)
        if self.ansi:
            self.stream.write(f"\r\x1b[2K{line}")
        else:
            pad = max(0, min(cols - 2, self.last_width) - vis)
            self.stream.write("\r" + line + (" " * pad))
        self.stream.flush()
        self.last_width = vis

    def close(self) -> None:
        if self.quiet or not self.is_tty:
            return
        if self.leave:
            self.stream.write("\n")
        else:
            if self.ansi:
                self.stream.write("\r\x1b[2K")
            else:
                cols = self._term_cols()
                self.stream.write("\r" + (" " * min(cols - 2, self.last_width)) + "\r")
        self.stream.flush()


class TrainingTable:
    """Keep the validation measures visible even on narrow terminals."""

    def __init__(self, stream: TextIO | None = None, quiet: bool = False, *, segment: bool = False):
        self.stream = stream or sys.stdout
        self.quiet = quiet
        self.segment = segment
        self.style = Style(supports_ansi(self.stream))
        self.unicode = supports_unicode(self.stream)
        self._layout = None
        self._validating = False

    def _cols(self) -> int:
        return min(116, max(1, shutil.get_terminal_size((110, 24)).columns - 2))

    def print_banner(self, title: str, subtitle: str = "") -> None:
        if self.quiet:
            return
        cols = self._cols()
        self.stream.write(self.style.bold(clamp_to_width(title, cols)) + "\n")
        if subtitle:
            self.stream.write(self.style.dim(clamp_to_width(subtitle, cols)) + "\n")
        self.stream.flush()

    def start_validation(self, epoch: int, total: int) -> None:
        if self.quiet or not self.style.enabled:
            return
        self._validating = True
        self.stream.write("\r\x1b[2K" + self.style.dim(clamp_to_width(f"Epoch {epoch}/{total}  Validating", self._cols())))
        self.stream.flush()

    def _columns(self) -> list[tuple[str, int]]:
        cols = self._cols()
        fields = [("Epoch", 9)]
        if cols >= 60:
            fields.append(("Time", 6))
        if cols >= 76:
            fields.append(("LR", 8))
        fields.append(("Loss", 7))
        if cols >= (102 if self.segment else 94):
            fields.extend([("Cls", 6), ("Box", 6)])
            if self.segment:
                fields.append(("Mask", 6))
        fields.append(("Box AP", 7))
        if self.segment:
            fields.append(("Mask AP", 7))
        if cols >= 60:
            fields.append(("AP50", 7))
        if cols >= 76:
            fields.append(("F1@50", 7))
        return fields

    def print_header(self) -> None:
        if self.quiet:
            return
        fields = self._columns()
        if self._layout == fields:
            return
        self._layout = fields
        header = "  ".join(name.rjust(width) for name, width in fields)
        cols = min(len(header) + 7, self._cols())
        rule = ("─" if self.unicode else "-") * cols
        self.stream.write(self.style.bold(clamp_to_width(header, cols)) + "\n" + self.style.dim(rule) + "\n")
        self.stream.flush()

    def print_epoch(
        self,
        epoch: int,
        total_epochs: int,
        sec: float,
        lr: float,
        loss: float,
        cls_loss: float,
        box_loss: float,
        map50: float | None = None,
        map50_95: float | None = None,
        f1_50: float | None = None,
        is_best: bool = False,
        note: str = "",
        mask_loss: float | None = None,
        mask_ap: float | None = None,
    ) -> None:
        if self.quiet:
            return
        if self._validating:
            self.stream.write("\r\x1b[2K")
            self._validating = False
        self.print_header()

        def percent(v):
            return f"{v:.2f}%" if v is not None else "-"

        values = {
            "Epoch": f"{epoch}/{total_epochs}", "Time": f"{sec:.1f}s" if sec < 600 else fmt_seconds(sec),
            "LR": f"{lr:.2e}", "Loss": f"{loss:.3f}", "Cls": f"{cls_loss:.3f}", "Box": f"{box_loss:.3f}",
            "Mask": f"{mask_loss:.3f}" if mask_loss is not None else "-", "AP50": percent(map50),
            "Box AP": percent(map50_95), "Mask AP": percent(mask_ap), "F1@50": percent(f1_50),
        }
        row = "  ".join(values[name].rjust(width) for name, width in self._columns())
        cols = self._cols()
        if is_best:
            row += self.style.green("  best" if len(row) + 6 <= cols else " *")
        elif note:
            row += "  " + note
        self.stream.write(clamp_to_width(row, cols) + "\n")
        self.stream.flush()

    def finish(self, completed: int, best_epoch: int | None, report) -> None:
        if self.quiet:
            return
        choice = f"Best validation at epoch {best_epoch}" if best_epoch else "Using final weights"
        checkpoint = "best.pt" if best_epoch else "last.pt"
        unit = "epoch" if completed == 1 else "epochs"
        self.stream.write(self.style.green(f"Training complete ({completed} {unit})") + f"  {choice}\n")
        self.stream.write(f"Weights  {report.parent / 'weights' / checkpoint}\nReport   {report}\n")
        self.stream.flush()
