"""Deterministic Headless Chromium Guard for self-contained Three.js / WebGL HTML scenes.

Runs 5 grounded, zero-bloat checks using CPU SwiftShader Chromium + Playwright
(CPU-only; never touches a discrete GPU):
  1. Static HTML/JS pre-check: complete ``</html>``, zero placeholder stubs,
     zero banned addon imports when ``core_only=True``, valid JS syntax via ``node --check``.
  2. Headless Chromium runtime: 0 ``pageerror``, 0 non-favicon ``console.error``,
     0 non-favicon failed requests, active WebGL ``<canvas>`` >= 300x200, >= 1 WebGL draw call.
  3. Bare-canvas 3D framing & orbit: hides all non-canvas DOM overlays first, measures bare
     WebGL foreground coverage (flags <2% blank, <5% tiny hero, >92% wall-clipped) and
     foreground edge clipping, and simulates mouse drag (dx=+180, dy=-40) to verify live orbit.
  4. Lighting contrast & HUD collision: bare-canvas luminance spread (p90 - p10), then
     re-shows DOM overlays to flag HUD overlap >15% against the 3D subject bbox, viewport
     border clipping, and dead ``--`` / ``NaN`` readout text.
  5. Actionable Cortheon repair feedback + scalar ``0.0-1.0`` score for Turn-2 repair & RL.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import shutil
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

_CHROMIUM_CANDIDATES = (
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
)

_SWIFTSHADER_ARGS = [
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-webgl",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
    "--no-sandbox",
    "--disable-dev-shm-usage",
]

# Placeholder / truncated-stub patterns
_STUB_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("continues_below", re.compile(r"continues\s+below", re.IGNORECASE)),
    (
        "rest_of_scene",
        re.compile(r"rest\s+of\s+(?:the\s+)?(?:scene|code|file|script|implementation)", re.IGNORECASE),
    ),
    ("todo_marker", re.compile(r"\b(?:TODO|FIXME)\b")),
    (
        "omitted_for_brevity",
        re.compile(r"(?:omitted|truncated)\s+for\s+brevity", re.IGNORECASE),
    ),
    (
        "ellipsis_more_code",
        re.compile(r"\.\.\.\s*(?:more|remaining)\s+(?:code|scene|meshes|geometry)", re.IGNORECASE),
    ),
)

_BANNED_ADDON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("examples/jsm", re.compile(r"examples/jsm(?:/|['\"`])", re.IGNORECASE)),
    ("examples/js", re.compile(r"examples/js(?:/|['\"`])", re.IGNORECASE)),
    ("three/addons", re.compile(r"three/addons(?:/|['\"`])", re.IGNORECASE)),
)

_SCRIPT_TAG_RE = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.DOTALL | re.IGNORECASE)
_SCRIPT_OPEN_RE = re.compile(r"<script\b([^>]*)>", re.IGNORECASE)
_NON_JS_SCRIPT_TYPES = frozenset(
    {
        "importmap",
        "application/json",
        "application/ld+json",
        "x-shader/x-vertex",
        "x-shader/x-fragment",
        "text/plain",
        "text/html",
        "text/template",
    }
)

_DEAD_READOUT_RE = re.compile(
    r"(?:^|[\s:=(\[])(?:--+|NaN|undefined|Infinity|-Infinity)(?:$|[\s,;°%)\]])"
)

# Injected before page scripts to count WebGL contexts, draw calls, and rAF frames deterministically.
_WEBGL_HOOK_JS = r"""
(() => {
  const stats = {
    webglContexts: 0,
    webglContextLost: false,
    drawCalls: 0,
    rafFrames: 0,
    contexts: [],
  };
  Object.defineProperty(window, '__WEB_GUARD_STATS__', {
    value: stats,
    writable: false,
    configurable: false,
  });

  const origRAF = window.requestAnimationFrame;
  if (typeof origRAF === 'function') {
    window.requestAnimationFrame = function(cb) {
      return origRAF.call(this, function(ts) {
        stats.rafFrames += 1;
        return cb(ts);
      });
    };
  }

  const origGetContext = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(type, ...args) {
    const ctx = origGetContext.call(this, type, ...args);
    if (ctx && typeof type === 'string' && type.toLowerCase().includes('webgl')) {
      if (!ctx.__webGuardHooked) {
        ctx.__webGuardHooked = true;
        stats.webglContexts += 1;
        stats.contexts.push(ctx);
        for (const fn of ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced', 'multiDrawArraysWEBGL', 'multiDrawElementsWEBGL']) {
          if (typeof ctx[fn] === 'function') {
            const orig = ctx[fn].bind(ctx);
            ctx[fn] = function(...dargs) {
              stats.drawCalls += 1;
              return orig(...dargs);
            };
          }
        }
      }
    }
    return ctx;
  };
})();
"""


@dataclass
class WebGuardFinding:
    check: str
    severity: str  # "fail" | "warn"
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }

    def repair_line(self) -> str:
        prefix = "FAIL" if self.severity == "fail" else "WARN"
        return f"{prefix} [{self.check}]: {self.message}"


@dataclass
class StaticCheckResult:
    passed: bool
    html_complete: bool
    html_chars: int
    script_blocks_checked: int
    stub_matches: list[str] = field(default_factory=list)
    banned_imports: list[str] = field(default_factory=list)
    js_syntax_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "html_complete": self.html_complete,
            "html_chars": self.html_chars,
            "script_blocks_checked": self.script_blocks_checked,
            "stub_matches": list(self.stub_matches),
            "banned_imports": list(self.banned_imports),
            "js_syntax_errors": list(self.js_syntax_errors),
        }


@dataclass
class RuntimeCheckResult:
    passed: bool
    page_errors: list[str] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    failed_requests: list[str] = field(default_factory=list)
    canvas_exists: bool = False
    canvas_width: int = 0
    canvas_height: int = 0
    canvas_bbox: Optional[dict[str, int]] = None
    webgl_contexts: int = 0
    webgl_context_lost: bool = False
    draw_calls: int = 0
    raf_frames: int = 0
    nav_error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "page_errors": list(self.page_errors),
            "console_errors": list(self.console_errors),
            "failed_requests": list(self.failed_requests),
            "canvas_exists": self.canvas_exists,
            "canvas_width": self.canvas_width,
            "canvas_height": self.canvas_height,
            "canvas_bbox": dict(self.canvas_bbox) if self.canvas_bbox else None,
            "webgl_contexts": self.webgl_contexts,
            "webgl_context_lost": self.webgl_context_lost,
            "draw_calls": self.draw_calls,
            "raf_frames": self.raf_frames,
            "nav_error": self.nav_error,
        }


@dataclass
class FramingOrbitResult:
    passed: bool
    bare_non_bg_frac: float = 0.0
    bg_rgb: list[int] = field(default_factory=lambda: [0, 0, 0])
    fg_bbox_norm: Optional[dict[str, float]] = None
    fg_edge_touches: int = 0
    edge_clipped: bool = False
    orbit_works: bool = False
    orbit_changed_frac: float = 0.0
    orbit_mean_abs_diff: float = 0.0
    default_png: Optional[str] = None
    bare_png: Optional[str] = None
    orbited_png: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "bare_non_bg_frac": round(self.bare_non_bg_frac, 4),
            "bg_rgb": list(self.bg_rgb),
            "fg_bbox_norm": dict(self.fg_bbox_norm) if self.fg_bbox_norm else None,
            "fg_edge_touches": self.fg_edge_touches,
            "edge_clipped": self.edge_clipped,
            "orbit_works": self.orbit_works,
            "orbit_changed_frac": round(self.orbit_changed_frac, 4),
            "orbit_mean_abs_diff": round(self.orbit_mean_abs_diff, 2),
            "default_png": self.default_png,
            "bare_png": self.bare_png,
            "orbited_png": self.orbited_png,
        }


@dataclass
class LightingHudResult:
    passed: bool
    lum_p10: float = 0.0
    lum_p50: float = 0.0
    lum_p90: float = 0.0
    lum_spread: float = 0.0
    hud_count: int = 0
    hud_subject_overlap_frac: float = 0.0
    hud_viewport_clips: list[str] = field(default_factory=list)
    dead_readouts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "lum_p10": round(self.lum_p10, 2),
            "lum_p50": round(self.lum_p50, 2),
            "lum_p90": round(self.lum_p90, 2),
            "lum_spread": round(self.lum_spread, 2),
            "hud_count": self.hud_count,
            "hud_subject_overlap_frac": round(self.hud_subject_overlap_frac, 4),
            "hud_viewport_clips": list(self.hud_viewport_clips),
            "dead_readouts": list(self.dead_readouts),
        }


@dataclass
class WebGuardReport:
    html_path: str
    passed: bool
    score: float
    core_only: bool
    static: StaticCheckResult
    runtime: Optional[RuntimeCheckResult] = None
    framing_orbit: Optional[FramingOrbitResult] = None
    lighting_hud: Optional[LightingHudResult] = None
    findings: list[WebGuardFinding] = field(default_factory=list)
    repair_feedback: list[str] = field(default_factory=list)
    wall_s: float = 0.0

    @property
    def clean(self) -> bool:
        return self.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "html_path": self.html_path,
            "passed": self.passed,
            "clean": self.clean,
            "score": round(self.score, 4),
            "core_only": self.core_only,
            "static": self.static.to_dict(),
            "runtime": self.runtime.to_dict() if self.runtime else None,
            "framing_orbit": self.framing_orbit.to_dict() if self.framing_orbit else None,
            "lighting_hud": self.lighting_hud.to_dict() if self.lighting_hud else None,
            "findings": [f.to_dict() for f in self.findings],
            "repair_feedback": list(self.repair_feedback),
            "wall_s": round(self.wall_s, 3),
        }

    def format_repair_prompt(self) -> str:
        if self.passed:
            return f"PASS (score={self.score:.3f}): all Three.js Chromium guard checks passed."
        header = f"WEB_GUARD FAIL (score={self.score:.3f}). Fix every issue below:"
        return "\n".join([header, *[f"- {line}" for line in self.repair_feedback]])


# ---------------------------------------------------------------------------
# Pure-Python + NumPy PNG decoder (zero PIL dependency inside Playwright venv)
# ---------------------------------------------------------------------------

def decode_png_rgb(png_bytes_or_path: bytes | Path) -> np.ndarray:
    """Decode an 8-bit PNG (RGB, RGBA, or Grayscale) into an HxWx3 uint8 ndarray."""
    data = png_bytes_or_path.read_bytes() if isinstance(png_bytes_or_path, Path) else png_bytes_or_path
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a valid PNG signature")
    pos = 8
    idat = bytearray()
    width = height = bit_depth = color_type = 0
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or color_type not in (0, 2, 6):
        raise ValueError(f"Unsupported PNG format bit_depth={bit_depth} color_type={color_type}")
    raw = zlib.decompress(bytes(idat))
    bpp = {0: 1, 2: 3, 6: 4}[color_type]
    stride = width * bpp
    out = np.zeros((height, stride), dtype=np.uint8)
    idx = 0
    for y in range(height):
        filt = raw[idx]
        idx += 1
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=idx).astype(np.int16)
        idx += stride
        prev = out[y - 1].astype(np.int16) if y > 0 else np.zeros(stride, dtype=np.int16)
        if filt == 0:
            recon = row
        elif filt == 1:
            recon = row.copy()
            for x in range(bpp, stride):
                recon[x] = (recon[x] + recon[x - bpp]) & 0xFF
        elif filt == 2:
            recon = (row + prev) & 0xFF
        elif filt == 3:
            recon = row.copy()
            for x in range(stride):
                a = recon[x - bpp] if x >= bpp else 0
                recon[x] = (recon[x] + ((a + prev[x]) >> 1)) & 0xFF
        elif filt == 4:
            recon = row.copy()
            for x in range(stride):
                a = int(recon[x - bpp]) if x >= bpp else 0
                b = int(prev[x])
                c = int(prev[x - bpp]) if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[x] = (recon[x] + pr) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter {filt}")
        out[y] = recon.astype(np.uint8)
    arr = out.reshape(height, width, bpp)
    if bpp == 1:
        arr = np.repeat(arr, 3, axis=2)
    return arr[:, :, :3]


# ---------------------------------------------------------------------------
# Check 1: Static HTML / JS Pre-check
# ---------------------------------------------------------------------------

def _script_type_from_attrs(attrs: str) -> str:
    m = re.search(r"""type\s*=\s*(?:["']([^"']+)["']|([^\s>]+))""", attrs, re.IGNORECASE)
    if not m:
        return ""
    return (m.group(1) or m.group(2) or "").strip().lower()


def _script_has_src(attrs: str) -> bool:
    return bool(re.search(r"""\bsrc\s*=""", attrs, re.IGNORECASE))


def _check_js_with_node(code: str, is_module: bool, node_bin: str) -> Optional[str]:
    suffix = ".mjs" if is_module else ".js"
    with tempfile.NamedTemporaryFile("w", suffix=suffix, encoding="utf-8", delete=False) as tf:
        tf.write(code)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [node_bin, "--check", tmp_path],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            lines = [ln for ln in err.splitlines() if ln.strip() and not ln.strip().startswith("Node.js v")]
            cleaned = " | ".join(lines[:4]).replace(tmp_path, "<script>")
            return cleaned[:260] or f"node --check exited {proc.returncode}"
        return None
    except subprocess.TimeoutExpired:
        return "node --check timed out"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def run_static_check(
    html_text: str,
    *,
    core_only: bool = True,
    node_bin: Optional[str] = None,
) -> tuple[StaticCheckResult, list[WebGuardFinding]]:
    findings: list[WebGuardFinding] = []
    stripped = html_text.strip()
    has_open_html = bool(re.search(r"(?:<!doctype\s+html|<html\b)", stripped, re.IGNORECASE))
    has_close_html = bool(re.search(r"</html\s*>", stripped, re.IGNORECASE))
    html_complete = bool(stripped and has_open_html and has_close_html)

    if not stripped:
        findings.append(
            WebGuardFinding(
                check="static",
                severity="fail",
                code="empty_html",
                message="HTML file is empty; emit a complete self-contained <!DOCTYPE html>...</html> document.",
            )
        )
    elif not html_complete:
        findings.append(
            WebGuardFinding(
                check="static",
                severity="fail",
                code="incomplete_html",
                message="Truncated or incomplete HTML (missing closing </html> tag); output the full document without truncation.",
            )
        )

    stub_matches: list[str] = []
    for label, pat in _STUB_PATTERNS:
        m = pat.search(html_text)
        if m:
            snippet = m.group(0).strip()
            stub_matches.append(f"{label}: {snippet!r}")
    if stub_matches:
        findings.append(
            WebGuardFinding(
                check="static",
                severity="fail",
                code="placeholder_stub",
                message=f"Placeholder/stub text found ({', '.join(stub_matches[:3])}); replace all stubs with complete working Three.js code.",
            )
        )

    banned_imports: list[str] = []
    if core_only:
        for label, pat in _BANNED_ADDON_PATTERNS:
            if pat.search(html_text):
                banned_imports.append(label)
        if banned_imports:
            findings.append(
                WebGuardFinding(
                    check="static",
                    severity="fail",
                    code="banned_addon_import",
                    message=(
                        f"Banned Three.js addon/legacy import detected ({', '.join(banned_imports)}); "
                        "use ONLY the core ES module three.module.min.js and implement camera controls directly."
                    ),
                )
            )

    # Extract and syntax-check all inline JS <script> blocks (plus any unclosed trailing <script>)
    resolved_node = node_bin or shutil.which("node")
    js_syntax_errors: list[str] = []
    script_blocks_checked = 0
    matched_spans: list[tuple[int, int]] = []

    for m in _SCRIPT_TAG_RE.finditer(html_text):
        matched_spans.append(m.span())
        attrs, body = m.group(1), m.group(2)
        stype = _script_type_from_attrs(attrs)
        if stype in _NON_JS_SCRIPT_TYPES:
            continue
        if _script_has_src(attrs) and not body.strip():
            continue
        if not body.strip():
            continue
        is_mod = (stype == "module") or bool(re.search(r"^\s*(?:import|export)\b", body, re.MULTILINE))
        script_blocks_checked += 1
        if resolved_node:
            err = _check_js_with_node(body, is_mod, resolved_node)
            if err:
                js_syntax_errors.append(f"block#{script_blocks_checked}: {err}")

    # Detect unclosed <script ...> (common in truncated LLM outputs like Scene #04/#05/#11)
    last_close_end = matched_spans[-1][1] if matched_spans else 0
    tail = html_text[last_close_end:]
    unclosed = _SCRIPT_OPEN_RE.search(tail)
    if unclosed:
        attrs = unclosed.group(1)
        stype = _script_type_from_attrs(attrs)
        if stype not in _NON_JS_SCRIPT_TYPES:
            body = tail[unclosed.end() :]
            is_mod = (stype == "module") or bool(re.search(r"^\s*(?:import|export)\b", body, re.MULTILINE))
            script_blocks_checked += 1
            if resolved_node and body.strip():
                err = _check_js_with_node(body, is_mod, resolved_node)
                js_syntax_errors.append(f"unclosed_script: {err or 'missing </script>'}")
            else:
                js_syntax_errors.append("unclosed_script: missing closing </script> tag")

    if js_syntax_errors:
        findings.append(
            WebGuardFinding(
                check="static",
                severity="fail",
                code="js_syntax_error",
                message=f"JavaScript syntax error ({js_syntax_errors[0]}); fix syntax and close all <script> tags.",
            )
        )

    passed = not any(f.severity == "fail" for f in findings)
    return (
        StaticCheckResult(
            passed=passed,
            html_complete=html_complete,
            html_chars=len(html_text),
            script_blocks_checked=script_blocks_checked,
            stub_matches=stub_matches,
            banned_imports=banned_imports,
            js_syntax_errors=js_syntax_errors,
        ),
        findings,
    )


# ---------------------------------------------------------------------------
# Ephemeral static HTTP server (204 for /favicon.ico to prevent noise)
# ---------------------------------------------------------------------------

class _QuietNoFaviconHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:
        pass


class _ReusableTCPServer(socketserver.TCPServer):
    allow_reuse_address = True


def _start_local_server(directory: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(_QuietNoFaviconHandler, directory=str(directory))
    httpd = _ReusableTCPServer(("127.0.0.1", 0), handler)
    port = int(httpd.server_address[1])
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def _find_chromium(explicit: Optional[str] = None) -> str:
    if explicit and Path(explicit).exists():
        return explicit
    env_path = os.environ.get("CORTHEON_CHROMIUM")
    if env_path and Path(env_path).exists():
        return env_path
    for cand in _CHROMIUM_CANDIDATES:
        if Path(cand).exists():
            return cand
    found = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    if found:
        return found
    raise FileNotFoundError("Chromium binary not found; expected /usr/bin/chromium")


def _is_favicon_noise(text: str) -> bool:
    low = text.lower()
    return "favicon.ico" in low


# ---------------------------------------------------------------------------
# Image analysis helpers (Check 3 & Check 4)
# ---------------------------------------------------------------------------

def _crop_canvas(arr: np.ndarray, bbox: Optional[dict[str, int]]) -> np.ndarray:
    h, w, _ = arr.shape
    if not bbox:
        return arr
    x0 = max(0, min(w - 1, int(bbox["x"])))
    y0 = max(0, min(h - 1, int(bbox["y"])))
    x1 = max(x0 + 1, min(w, int(bbox["x"] + bbox["w"])))
    y1 = max(y0 + 1, min(h, int(bbox["y"] + bbox["h"])))
    return arr[y0:y1, x0:x1, :]


def _analyze_bare_canvas(bare_crop: np.ndarray) -> dict[str, Any]:
    """Measure background color, foreground fraction, subject bbox, edge clipping, and luminance spread."""
    h, w, _ = bare_crop.shape
    # Sample a 3px border ring and pick the dominant mode RGB bin (8-level quantized)
    # rather than per-channel median, which invents a nonexistent midpoint color on
    # bimodal sky+ground outdoor scenes.
    bw = max(1, min(3, h // 10, w // 10))
    border = np.concatenate(
        [
            bare_crop[:bw, :, :].reshape(-1, 3),
            bare_crop[-bw:, :, :].reshape(-1, 3),
            bare_crop[:, :bw, :].reshape(-1, 3),
            bare_crop[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    q = (border >> 3).astype(np.int32)
    keys = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    mode_key = uniq[int(np.argmax(counts))]
    mode_pixels = border[keys == mode_key]
    bg = np.median(mode_pixels, axis=0).astype(np.int16)
    diff = np.max(np.abs(bare_crop.astype(np.int16) - bg[None, None, :]), axis=2)
    fg_mask = diff > 14
    bare_non_bg_frac = float(np.mean(fg_mask))

    # Luminance (Rec. 709)
    lum = (
        0.2126 * bare_crop[:, :, 0].astype(np.float32)
        + 0.7152 * bare_crop[:, :, 1].astype(np.float32)
        + 0.0722 * bare_crop[:, :, 2].astype(np.float32)
    )
    lum_p10, lum_p50, lum_p90 = [float(x) for x in np.percentile(lum, [10, 50, 90])]
    lum_spread = lum_p90 - lum_p10

    fg_bbox_norm: Optional[dict[str, float]] = None
    fg_edge_touches = 0
    edge_clipped = False

    if bare_non_bg_frac >= 0.005:
        ys, xs = np.nonzero(fg_mask)
        # Use 5th-95th percentile for robust subject bbox (ignores stray 1px corner noise)
        x0, x1 = np.percentile(xs, [5, 95])
        y0, y1 = np.percentile(ys, [5, 95])
        fg_bbox_norm = {
            "x0": round(float(x0) / max(1, w), 4),
            "y0": round(float(y0) / max(1, h), 4),
            "x1": round(float(x1) / max(1, w), 4),
            "y1": round(float(y1) / max(1, h), 4),
        }
        # Edge clipping check: count edges where >45% of the edge strip is foreground.
        # Allow a normal outdoor ground/horizon plane (bottom + lower-left/right with clear sky at top)
        # while flagging genuine 4-edge enclosure or top+bottom / full-height left+right hero clipping.
        strip = max(2, min(6, h // 40, w // 40))
        top_cov = float(np.mean(fg_mask[:strip, :]))
        bot_cov = float(np.mean(fg_mask[-strip:, :]))
        left_cov = float(np.mean(fg_mask[:, :strip]))
        right_cov = float(np.mean(fg_mask[:, -strip:]))
        for cov in (top_cov, bot_cov, left_cov, right_cov):
            if cov > 0.45:
                fg_edge_touches += 1
        if fg_edge_touches == 4 or (top_cov > 0.45 and bot_cov > 0.45) or (left_cov > 0.80 and right_cov > 0.80):
            edge_clipped = True

    return {
        "bare_non_bg_frac": bare_non_bg_frac,
        "bg_rgb": [int(c) for c in bg],
        "fg_bbox_norm": fg_bbox_norm,
        "fg_edge_touches": fg_edge_touches,
        "edge_clipped": edge_clipped,
        "lum_p10": lum_p10,
        "lum_p50": lum_p50,
        "lum_p90": lum_p90,
        "lum_spread": lum_spread,
    }


def _compute_hud_subject_overlap(
    hud_boxes: list[dict[str, Any]],
    canvas_bbox: Optional[dict[str, int]],
    fg_bbox_norm: Optional[dict[str, float]],
    viewport_w: int,
    viewport_h: int,
) -> float:
    """Compute fraction of the 3D subject bounding box covered by visible HUD overlays (deduped)."""
    if not hud_boxes or not canvas_bbox or not fg_bbox_norm:
        return 0.0
    cx0 = int(canvas_bbox["x"])
    cy0 = int(canvas_bbox["y"])
    cw = max(1, int(canvas_bbox["w"]))
    ch = max(1, int(canvas_bbox["h"]))

    # Core subject bbox in viewport coordinates (shrink 10% inward to focus on hero rather than sky/floor edges)
    sx0 = int(round(cx0 + fg_bbox_norm["x0"] * cw))
    sy0 = int(round(cy0 + fg_bbox_norm["y0"] * ch))
    sx1 = int(round(cx0 + fg_bbox_norm["x1"] * cw))
    sy1 = int(round(cy0 + fg_bbox_norm["y1"] * ch))

    sx0 = max(0, min(viewport_w - 1, sx0))
    sy0 = max(0, min(viewport_h - 1, sy0))
    sx1 = max(sx0 + 1, min(viewport_w, sx1))
    sy1 = max(sy0 + 1, min(viewport_h, sy1))
    subj_area = float((sx1 - sx0) * (sy1 - sy0))
    if subj_area <= 1.0:
        return 0.0

    mask = np.zeros((sy1 - sy0, sx1 - sx0), dtype=bool)
    for box in hud_boxes:
        bx0 = max(sx0, int(round(box["x"])))
        by0 = max(sy0, int(round(box["y"])))
        bx1 = min(sx1, int(round(box["x"] + box["w"])))
        by1 = min(sy1, int(round(box["y"] + box["h"])))
        if bx1 > bx0 and by1 > by0:
            mask[by0 - sy0 : by1 - sy0, bx0 - sx0 : bx1 - sx0] = True
    return float(np.sum(mask)) / subj_area


# ---------------------------------------------------------------------------
# Scoring & Orchestration
# ---------------------------------------------------------------------------

def _compute_score(
    static: StaticCheckResult,
    runtime: Optional[RuntimeCheckResult],
    framing: Optional[FramingOrbitResult],
    lighting_hud: Optional[LightingHudResult],
    core_only: bool,
) -> float:
    score = 0.0
    # 1. Static (0.20)
    if static.html_complete:
        score += 0.08
    if not static.stub_matches:
        score += 0.04
    if (not core_only) or (not static.banned_imports):
        score += 0.04
    if not static.js_syntax_errors:
        score += 0.04

    # 2. Runtime (0.25)
    if runtime is not None:
        if not runtime.page_errors and not runtime.nav_error:
            score += 0.07
        if not runtime.console_errors:
            score += 0.04
        if not runtime.failed_requests:
            score += 0.04
        if runtime.canvas_exists and runtime.canvas_width >= 300 and runtime.canvas_height >= 200 and not runtime.webgl_context_lost:
            score += 0.05
        if runtime.webgl_contexts > 0 and runtime.draw_calls > 0:
            score += 0.05

    # 3. Framing & Orbit (0.35)
    if framing is not None:
        frac = framing.bare_non_bg_frac
        if 0.05 <= frac <= 0.92:
            score += 0.16
        elif 0.02 <= frac < 0.05:
            score += 0.06
        elif frac > 0.92:
            score += 0.04
        if not framing.edge_clipped and frac >= 0.02:
            score += 0.04
        if framing.orbit_works:
            score += 0.15

    # 4. Lighting & HUD (0.20)
    if lighting_hud is not None:
        spread = lighting_hud.lum_spread
        dark_camo = lighting_hud.lum_p90 < 28.0
        washed_out = lighting_hud.lum_p10 > 235.0
        if not dark_camo and not washed_out:
            if spread >= 25.0:
                score += 0.10
            elif spread >= 15.0:
                score += 0.06
        hud_pts = 0.10
        if lighting_hud.hud_subject_overlap_frac > 0.15:
            hud_pts -= 0.05
        if lighting_hud.hud_viewport_clips:
            hud_pts -= 0.03
        if lighting_hud.dead_readouts:
            hud_pts -= 0.04
        score += max(0.0, hud_pts)

    return max(0.0, min(1.0, round(score, 4)))


def _evaluate_page(
    browser: Any,
    url: str,
    *,
    viewport: tuple[int, int] = (1024, 768),
    settle_ms: int = 3500,
    drag_dx: int = 180,
    drag_dy: int = -40,
    output_dir: Optional[Path] = None,
    file_stem: str = "scene",
) -> tuple[RuntimeCheckResult, FramingOrbitResult, LightingHudResult, list[WebGuardFinding]]:
    findings: list[WebGuardFinding] = []
    vw, vh = viewport
    context = browser.new_context(viewport={"width": vw, "height": vh})
    page = context.new_page()
    page.add_init_script(_WEBGL_HOOK_JS)

    page_errors: list[str] = []
    console_errors: list[str] = []
    failed_requests: list[str] = []

    def _on_console(msg: Any) -> None:
        if msg.type == "error":
            txt = msg.text
            if not _is_favicon_noise(txt):
                # Also filter generic 404 console noise if no non-favicon failed request occurred?
                # Keep real errors; our server returns 204 for /favicon.ico so genuine 404s remain visible.
                console_errors.append(txt[:240])

    def _on_req_failed(req: Any) -> None:
        if not _is_favicon_noise(req.url):
            failed_requests.append(f"{req.url} ({req.failure})")

    def _on_response(resp: Any) -> None:
        if resp.status >= 400 and not _is_favicon_noise(resp.url):
            failed_requests.append(f"HTTP {resp.status} {resp.url}")

    page.on("pageerror", lambda err: page_errors.append(str(err)[:240]))
    page.on("console", _on_console)
    page.on("requestfailed", _on_req_failed)
    page.on("response", _on_response)

    nav_error: Optional[str] = None
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=20000)
    except Exception as exc:
        nav_error = repr(exc)[:240]

    page.wait_for_timeout(settle_ms)

    # Check 2: Inspect canvas + WebGL hook stats
    runtime_probe = page.evaluate(
        """() => {
            const stats = window.__WEB_GUARD_STATS__ || { webglContexts: 0, drawCalls: 0, rafFrames: 0, contexts: [] };
            let contextLost = false;
            if (Array.isArray(stats.contexts)) {
                for (const gl of stats.contexts) {
                    try { if (gl && typeof gl.isContextLost === 'function' && gl.isContextLost()) contextLost = true; } catch (_) {}
                }
            }
            const canvases = Array.from(document.querySelectorAll('canvas'));
            let best = null;
            let bestArea = -1;
            for (const c of canvases) {
                const r = c.getBoundingClientRect();
                const area = Math.max(0, r.width) * Math.max(0, r.height);
                if (area > bestArea) {
                    bestArea = area;
                    best = {
                        exists: r.width > 0 && r.height > 0,
                        cssW: Math.round(r.width),
                        cssH: Math.round(r.height),
                        bufW: c.width || 0,
                        bufH: c.height || 0,
                        bbox: { x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height) },
                    };
                }
            }
            return {
                canvas: best,
                webglContexts: stats.webglContexts || 0,
                webglContextLost: contextLost,
                drawCalls: stats.drawCalls || 0,
                rafFrames: stats.rafFrames || 0,
            };
        }"""
    )

    canvas_obj = runtime_probe.get("canvas")
    canvas_exists = bool(canvas_obj and canvas_obj.get("exists"))
    canvas_w = int(canvas_obj["cssW"]) if canvas_obj else 0
    canvas_h = int(canvas_obj["cssH"]) if canvas_obj else 0
    canvas_bbox = canvas_obj.get("bbox") if canvas_obj else None
    webgl_contexts = int(runtime_probe.get("webglContexts", 0))
    webgl_context_lost = bool(runtime_probe.get("webglContextLost", False))
    draw_calls = int(runtime_probe.get("drawCalls", 0))
    raf_frames = int(runtime_probe.get("rafFrames", 0))

    if nav_error:
        findings.append(WebGuardFinding("runtime", "fail", "nav_error", f"Navigation error: {nav_error}"))
    if page_errors:
        findings.append(
            WebGuardFinding(
                "runtime",
                "fail",
                "page_error",
                f"{len(page_errors)} uncaught pageerror(s): {page_errors[0]}",
            )
        )
    if console_errors:
        findings.append(
            WebGuardFinding(
                "runtime",
                "fail",
                "console_error",
                f"{len(console_errors)} console.error(s): {console_errors[0]}",
            )
        )
    if failed_requests:
        findings.append(
            WebGuardFinding(
                "runtime",
                "fail",
                "failed_request",
                f"{len(failed_requests)} failed script/CDN request(s): {failed_requests[0]}",
            )
        )
    if not canvas_exists:
        findings.append(
            WebGuardFinding(
                "runtime",
                "fail",
                "missing_canvas",
                "No visible WebGL <canvas> mounted; create WebGLRenderer and append renderer.domElement.",
            )
        )
    elif canvas_w < 300 or canvas_h < 200:
        findings.append(
            WebGuardFinding(
                "runtime",
                "fail",
                "small_canvas",
                f"WebGL <canvas> is too small ({canvas_w}x{canvas_h}, need >= 300x200).",
            )
        )
    if webgl_context_lost:
        findings.append(
            WebGuardFinding("runtime", "fail", "webgl_context_lost", "WebGL context was lost during render.")
        )
    if webgl_contexts <= 0 or draw_calls <= 0:
        findings.append(
            WebGuardFinding(
                "runtime",
                "fail",
                "zero_draw_calls",
                f"Zero WebGL draw calls recorded (webgl_contexts={webgl_contexts}, draw_calls={draw_calls}); scene never rendered a 3D frame.",
            )
        )

    runtime_res = RuntimeCheckResult(
        passed=not any(f.check == "runtime" and f.severity == "fail" for f in findings),
        page_errors=page_errors,
        console_errors=console_errors,
        failed_requests=failed_requests,
        canvas_exists=canvas_exists,
        canvas_width=canvas_w,
        canvas_height=canvas_h,
        canvas_bbox=canvas_bbox,
        webgl_contexts=webgl_contexts,
        webgl_context_lost=webgl_context_lost,
        draw_calls=draw_calls,
        raf_frames=raf_frames,
        nav_error=nav_error,
    )

    # Capture default full-page screenshot (with DOM overlays visible)
    default_png_path: Optional[str] = None
    bare_png_path: Optional[str] = None
    orbited_png_path: Optional[str] = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        default_file = output_dir / f"{file_stem}.png"
        page.screenshot(path=str(default_file), timeout=30000)
        default_png_path = str(default_file)

    # Collect HUD overlay bounding boxes & dead-readout text BEFORE hiding overlays
    hud_probe = page.evaluate(
        """(vw, vh) => {
            const canvases = Array.from(document.querySelectorAll('canvas'));
            const isCanvasOrAncestor = (el) => {
                if (el.tagName === 'CANVAS') return true;
                for (const c of canvases) {
                    if (el.contains(c)) return true;
                }
                return false;
            };
            const parseAlpha = (rgba) => {
                if (!rgba || rgba === 'transparent') return 0;
                const m = rgba.match(/rgba?\\(([^)]+)\\)/i);
                if (!m) return 1;
                const parts = m[1].split(',').map(s => parseFloat(s.trim()));
                return parts.length >= 4 ? (isNaN(parts[3]) ? 1 : parts[3]) : 1;
            };

            const hudBoxes = [];
            const viewportClips = [];
            const textSnippets = [];

            const all = Array.from(document.querySelectorAll('body *'));
            for (const el of all) {
                const tag = el.tagName;
                if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'LINK' || tag === 'META' || tag === 'CANVAS') continue;
                if (isCanvasOrAncestor(el)) continue;
                const st = window.getComputedStyle(el);
                if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) < 0.05) continue;
                const r = el.getBoundingClientRect();
                if (r.width < 8 || r.height < 8) continue;

                // Collect leaf text nodes for dead-readout scan
                let directText = '';
                for (const node of el.childNodes) {
                    if (node.nodeType === 3) directText += ' ' + (node.textContent || '');
                }
                directText = directText.replace(/\\s+/g, ' ').trim();
                if (directText) textSnippets.push(directText.slice(0, 120));

                const bgAlpha = parseAlpha(st.backgroundColor);
                const bWidth = parseFloat(st.borderTopWidth) + parseFloat(st.borderLeftWidth);
                const bAlpha = parseAlpha(st.borderTopColor);
                const isPaintedBox = (bgAlpha > 0.06) || (bWidth > 0 && bAlpha > 0.06);
                const areaFrac = (r.width * r.height) / Math.max(1, vw * vh);

                if ((isPaintedBox && areaFrac < 0.85) || directText.length > 0) {
                    hudBoxes.push({
                        x: r.x,
                        y: r.y,
                        w: r.width,
                        h: r.height,
                        tag: tag.toLowerCase(),
                        id: el.id || '',
                        text: directText.slice(0, 40),
                    });
                    // Check viewport clipping (>4px outside viewport) for top-level HUD panels or visible text blocks
                    const clipped = (r.left < -4 || r.top < -4 || r.right > vw + 4 || r.bottom > vh + 4);
                    // Ignore elements purposefully scrolled inside an overflow container
                    if (clipped && areaFrac < 0.85) {
                        let insideScroll = false;
                        let p = el.parentElement;
                        while (p && p !== document.body) {
                            const pst = window.getComputedStyle(p);
                            if (pst.overflow === 'auto' || pst.overflow === 'scroll' || pst.overflowY === 'auto' || pst.overflowY === 'scroll' || pst.overflow === 'hidden') {
                                insideScroll = true;
                                break;
                            }
                            p = p.parentElement;
                        }
                        if (!insideScroll) {
                            const desc = `${tag.toLowerCase()}${el.id ? '#' + el.id : ''} (${Math.round(r.left)},${Math.round(r.top)}..${Math.round(r.right)},${Math.round(r.bottom)})`;
                            if (viewportClips.length < 6) viewportClips.push(desc);
                        }
                    }
                }
            }
            return { hudBoxes, viewportClips, textSnippets };
        }""",
        [vw, vh],
    )

    # Check 3: Hide ALL non-canvas DOM overlays (without collapsing canvas layout)
    page.evaluate(
        """() => {
            const canvases = Array.from(document.querySelectorAll('canvas'));
            const keep = new Set();
            for (const c of canvases) {
                keep.add(c);
                let p = c.parentElement;
                while (p) {
                    keep.add(p);
                    p = p.parentElement;
                }
            }
            window.__WEB_GUARD_HIDDEN__ = [];
            for (const el of Array.from(document.querySelectorAll('body *'))) {
                if (!keep.has(el)) {
                    window.__WEB_GUARD_HIDDEN__.push([el, el.style.visibility, el.style.opacity, el.style.pointerEvents]);
                    el.style.setProperty('visibility', 'hidden', 'important');
                    el.style.setProperty('opacity', '0', 'important');
                    el.style.setProperty('pointer-events', 'none', 'important');
                }
            }
        }"""
    )
    page.wait_for_timeout(200)

    bare_bytes = page.screenshot(timeout=30000)
    if output_dir is not None:
        bare_file = output_dir / f"{file_stem}_bare.png"
        bare_file.write_bytes(bare_bytes)
        bare_png_path = str(bare_file)

    bare_arr = decode_png_rgb(bare_bytes)
    bare_crop = _crop_canvas(bare_arr, canvas_bbox) if canvas_exists else bare_arr
    bare_metrics = _analyze_bare_canvas(bare_crop)

    # Interactive orbit mouse drag on canvas center (while overlays are hidden so drag hits canvas cleanly)
    orbit_changed_frac = 0.0
    orbit_mean_abs_diff = 0.0
    orbit_works = False
    if canvas_exists and canvas_bbox and bare_metrics["bare_non_bg_frac"] >= 0.02:
        cx = canvas_bbox["x"] + canvas_bbox["w"] * 0.5
        cy = canvas_bbox["y"] + canvas_bbox["h"] * 0.5
        # Clamp start/end inside viewport
        x0 = max(20.0, min(vw - 20.0, cx - drag_dx * 0.35))
        y0 = max(20.0, min(vh - 20.0, cy - drag_dy * 0.35))
        x1 = max(20.0, min(vw - 20.0, x0 + drag_dx))
        y1 = max(20.0, min(vh - 20.0, y0 + drag_dy))

        page.mouse.move(x0, y0)
        page.mouse.down(button="left")
        steps = 12
        for s in range(1, steps + 1):
            frac = s / steps
            page.mouse.move(x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac)
            page.wait_for_timeout(25)
        page.mouse.up(button="left")
        page.wait_for_timeout(450)

        orb_bare_bytes = page.screenshot(timeout=30000)
        orb_bare_arr = decode_png_rgb(orb_bare_bytes)
        orb_crop = _crop_canvas(orb_bare_arr, canvas_bbox)
        if orb_crop.shape == bare_crop.shape:
            abs_diff = np.abs(orb_crop.astype(np.int16) - bare_crop.astype(np.int16))
            orbit_mean_abs_diff = float(np.mean(abs_diff))
            orbit_changed_frac = float(np.mean(np.max(abs_diff, axis=2) > 10))
            orbit_works = (orbit_changed_frac >= 0.01) or (orbit_mean_abs_diff >= 1.5)

        # Re-show DOM overlays and save orbited screenshot if requested
        page.evaluate(
            """() => {
                for (const [el, vis, op, pe] of (window.__WEB_GUARD_HIDDEN__ || [])) {
                    el.style.visibility = vis;
                    el.style.opacity = op;
                    el.style.pointerEvents = pe;
                }
            }"""
        )
        page.wait_for_timeout(120)
        if output_dir is not None:
            orb_file = output_dir / f"{file_stem}_orbited.png"
            page.screenshot(path=str(orb_file), timeout=30000)
            orbited_png_path = str(orb_file)
    else:
        # Restore overlays cleanly
        page.evaluate(
            """() => {
                for (const [el, vis, op, pe] of (window.__WEB_GUARD_HIDDEN__ || [])) {
                    el.style.visibility = vis;
                    el.style.opacity = op;
                    el.style.pointerEvents = pe;
                }
            }"""
        )

    context.close()

    # Check 3 findings
    bare_frac = bare_metrics["bare_non_bg_frac"]
    if bare_frac < 0.02:
        findings.append(
            WebGuardFinding(
                "framing",
                "fail",
                "blank_canvas",
                f"Bare WebGL canvas is blank (non_bg={bare_frac:.3f} < 0.02 after hiding DOM overlays); verify camera lookAt, geometry scale, and render loop.",
            )
        )
    elif bare_frac < 0.05:
        findings.append(
            WebGuardFinding(
                "framing",
                "fail",
                "tiny_hero",
                f"3D hero is too small on bare canvas (non_bg={bare_frac:.3f} < 0.05); move camera closer or increase hero scale to fill 25-65% of canvas.",
            )
        )
    elif bare_frac > 0.92:
        findings.append(
            WebGuardFinding(
                "framing",
                "fail",
                "wall_clipped",
                f"Bare WebGL canvas is wall-clipped/overfilled (non_bg={bare_frac:.3f} > 0.92); pull camera back outside enclosing geometry.",
            )
        )

    if bare_metrics["edge_clipped"] and bare_frac >= 0.02:
        findings.append(
            WebGuardFinding(
                "framing",
                "warn",
                "edge_clipped",
                f"Foreground touches {bare_metrics['fg_edge_touches']} canvas borders heavily; zoom out slightly so the hero silhouette has clean margin.",
            )
        )

    if not orbit_works:
        findings.append(
            WebGuardFinding(
                "orbit",
                "fail",
                "orbit_inactive",
                f"Mouse drag (dx={drag_dx}, dy={drag_dy}) changed only {orbit_changed_frac*100:.2f}% of bare-canvas pixels (mean_diff={orbit_mean_abs_diff:.2f}); wire working pointer/mouse orbit controls on the canvas.",
            )
        )

    framing_res = FramingOrbitResult(
        passed=not any(f.check in ("framing", "orbit") and f.severity == "fail" for f in findings),
        bare_non_bg_frac=bare_frac,
        bg_rgb=bare_metrics["bg_rgb"],
        fg_bbox_norm=bare_metrics["fg_bbox_norm"],
        fg_edge_touches=bare_metrics["fg_edge_touches"],
        edge_clipped=bare_metrics["edge_clipped"],
        orbit_works=orbit_works,
        orbit_changed_frac=orbit_changed_frac,
        orbit_mean_abs_diff=orbit_mean_abs_diff,
        default_png=default_png_path,
        bare_png=bare_png_path,
        orbited_png=orbited_png_path,
    )

    # Check 4: Lighting contrast & HUD collision
    lum_p10 = bare_metrics["lum_p10"]
    lum_p50 = bare_metrics["lum_p50"]
    lum_p90 = bare_metrics["lum_p90"]
    lum_spread = bare_metrics["lum_spread"]

    if lum_p90 < 28.0:
        findings.append(
            WebGuardFinding(
                "lighting",
                "fail",
                "dark_camouflage",
                f"Bare canvas is near-black (lum p90={lum_p90:.1f} < 28); brighten key/hemisphere lights and separate subject albedo from background.",
            )
        )
    elif lum_p10 > 235.0:
        findings.append(
            WebGuardFinding(
                "lighting",
                "fail",
                "washed_out",
                f"Bare canvas is washed-out white (lum p10={lum_p10:.1f} > 235); lower exposure/ambient intensity and add tonal contrast.",
            )
        )
    elif lum_spread < 15.0:
        findings.append(
            WebGuardFinding(
                "lighting",
                "fail",
                "low_contrast",
                f"Bare canvas luminance spread is flat (p90-p10={lum_spread:.1f} < 15); add directional key + cool/warm fill lighting and material contrast.",
            )
        )

    hud_boxes = hud_probe.get("hudBoxes") or []
    hud_clips = list(hud_probe.get("viewportClips") or [])
    text_snippets = hud_probe.get("textSnippets") or []
    dead_readouts: list[str] = []
    for sn in text_snippets:
        if _DEAD_READOUT_RE.search(sn):
            if sn not in dead_readouts and len(dead_readouts) < 6:
                dead_readouts.append(sn[:80])

    overlap_frac = _compute_hud_subject_overlap(
        hud_boxes=hud_boxes,
        canvas_bbox=canvas_bbox,
        fg_bbox_norm=bare_metrics["fg_bbox_norm"],
        viewport_w=vw,
        viewport_h=vh,
    )

    if overlap_frac > 0.15:
        findings.append(
            WebGuardFinding(
                "hud",
                "fail",
                "hud_overlap",
                f"HUD overlays cover {overlap_frac*100:.1f}% (>15%) of the 3D subject bounding box; shrink/dock HUD panels into corners or offset camera target.",
            )
        )
    if hud_clips:
        findings.append(
            WebGuardFinding(
                "hud",
                "fail",
                "hud_viewport_clip",
                f"HUD element(s) clipped outside {vw}x{vh} viewport: {', '.join(hud_clips[:3])}.",
            )
        )
    if dead_readouts:
        findings.append(
            WebGuardFinding(
                "hud",
                "fail",
                "dead_readout",
                f"Dead/uninitialized HUD readout text detected ({', '.join(repr(x) for x in dead_readouts[:3])}); populate live values on initial render.",
            )
        )

    lighting_hud_res = LightingHudResult(
        passed=not any(f.check in ("lighting", "hud") and f.severity == "fail" for f in findings),
        lum_p10=lum_p10,
        lum_p50=lum_p50,
        lum_p90=lum_p90,
        lum_spread=lum_spread,
        hud_count=len(hud_boxes),
        hud_subject_overlap_frac=overlap_frac,
        hud_viewport_clips=hud_clips,
        dead_readouts=dead_readouts,
    )

    return runtime_res, framing_res, lighting_hud_res, findings


def evaluate_html(
    html_path: str | Path,
    *,
    core_only: bool = True,
    viewport: tuple[int, int] = (1024, 768),
    settle_ms: int = 3500,
    drag_dx: int = 180,
    drag_dy: int = -40,
    output_dir: Optional[str | Path] = None,
    file_stem: Optional[str] = None,
    chromium_path: Optional[str] = None,
    static_only: bool = False,
    _browser: Any = None,
) -> WebGuardReport:
    """Run all 5 deterministic Three.js Chromium guard checks on a single HTML file."""
    t0 = time.monotonic()
    path = Path(html_path).resolve()
    html_text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""

    static_res, findings = run_static_check(html_text, core_only=core_only)
    runtime_res: Optional[RuntimeCheckResult] = None
    framing_res: Optional[FramingOrbitResult] = None
    lighting_hud_res: Optional[LightingHudResult] = None

    if not static_only and path.exists():
        from playwright.sync_api import sync_playwright

        out_dir_path = Path(output_dir).resolve() if output_dir else None
        stem = file_stem or path.stem
        httpd, port = _start_local_server(path.parent)
        url = f"http://127.0.0.1:{port}/{path.name}"
        try:
            if _browser is not None:
                runtime_res, framing_res, lighting_hud_res, rt_findings = _evaluate_page(
                    _browser,
                    url,
                    viewport=viewport,
                    settle_ms=settle_ms,
                    drag_dx=drag_dx,
                    drag_dy=drag_dy,
                    output_dir=out_dir_path,
                    file_stem=stem,
                )
            else:
                chrome = _find_chromium(chromium_path)
                with sync_playwright() as p:
                    browser = p.chromium.launch(
                        headless=True,
                        executable_path=chrome,
                        args=list(_SWIFTSHADER_ARGS),
                    )
                    try:
                        runtime_res, framing_res, lighting_hud_res, rt_findings = _evaluate_page(
                            browser,
                            url,
                            viewport=viewport,
                            settle_ms=settle_ms,
                            drag_dx=drag_dx,
                            drag_dy=drag_dy,
                            output_dir=out_dir_path,
                            file_stem=stem,
                        )
                    finally:
                        browser.close()
            findings.extend(rt_findings)
        finally:
            httpd.shutdown()
            httpd.server_close()

    score = _compute_score(static_res, runtime_res, framing_res, lighting_hud_res, core_only=core_only)
    passed = not any(f.severity == "fail" for f in findings)
    repair_feedback = [f.repair_line() for f in findings]

    return WebGuardReport(
        html_path=str(path),
        passed=passed,
        score=score,
        core_only=core_only,
        static=static_res,
        runtime=runtime_res,
        framing_orbit=framing_res,
        lighting_hud=lighting_hud_res,
        findings=findings,
        repair_feedback=repair_feedback,
        wall_s=time.monotonic() - t0,
    )


def evaluate_html_batch(
    html_paths: Sequence[str | Path],
    *,
    core_only: bool = True,
    viewport: tuple[int, int] = (1024, 768),
    settle_ms: int = 3500,
    drag_dx: int = 180,
    drag_dy: int = -40,
    output_dir: Optional[str | Path] = None,
    chromium_path: Optional[str] = None,
    static_only: bool = False,
) -> list[WebGuardReport]:
    """Evaluate a batch of HTML files reusing a single headless Chromium instance."""
    if static_only or not html_paths:
        return [
            evaluate_html(
                p,
                core_only=core_only,
                viewport=viewport,
                settle_ms=settle_ms,
                drag_dx=drag_dx,
                drag_dy=drag_dy,
                output_dir=output_dir,
                chromium_path=chromium_path,
                static_only=static_only,
            )
            for p in html_paths
        ]

    from playwright.sync_api import sync_playwright

    chrome = _find_chromium(chromium_path)
    reports: list[WebGuardReport] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            executable_path=chrome,
            args=list(_SWIFTSHADER_ARGS),
        )
        try:
            for item in html_paths:
                reports.append(
                    evaluate_html(
                        item,
                        core_only=core_only,
                        viewport=viewport,
                        settle_ms=settle_ms,
                        drag_dx=drag_dx,
                        drag_dy=drag_dy,
                        output_dir=output_dir,
                        chromium_path=chrome,
                        static_only=False,
                        _browser=browser,
                    )
                )
        finally:
            browser.close()
    return reports


def format_web_guard_report(report: WebGuardReport) -> str:
    """Human-readable single-scene summary matching Cortheon CLI conventions."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"[web-guard] {status}  score={report.score:.3f}  core_only={report.core_only}  "
        f"wall={report.wall_s:.2f}s  file={report.html_path}",
        f"  static   : ok={report.static.passed} complete={report.static.html_complete} "
        f"scripts={report.static.script_blocks_checked} stubs={len(report.static.stub_matches)} "
        f"addons={len(report.static.banned_imports)} js_err={len(report.static.js_syntax_errors)}",
    ]
    if report.runtime is not None:
        r = report.runtime
        lines.append(
            f"  runtime  : ok={r.passed} page_err={len(r.page_errors)} con_err={len(r.console_errors)} "
            f"net_err={len(r.failed_requests)} canvas={r.canvas_width}x{r.canvas_height} "
            f"webgl={r.webgl_contexts} draws={r.draw_calls}"
        )
    if report.framing_orbit is not None:
        fo = report.framing_orbit
        lines.append(
            f"  framing  : ok={fo.passed} bare_non_bg={fo.bare_non_bg_frac:.3f} "
            f"edge_clip={fo.edge_clipped} orbit={fo.orbit_works} "
            f"(changed={fo.orbit_changed_frac:.3f}, mad={fo.orbit_mean_abs_diff:.1f})"
        )
    if report.lighting_hud is not None:
        lh = report.lighting_hud
        lines.append(
            f"  light/hud: ok={lh.passed} lum_spread={lh.lum_spread:.1f} "
            f"(p10={lh.lum_p10:.1f}, p90={lh.lum_p90:.1f}) hud_overlap={lh.hud_subject_overlap_frac:.3f} "
            f"clips={len(lh.hud_viewport_clips)} dead_readouts={len(lh.dead_readouts)}"
        )
    for line in report.repair_feedback:
        lines.append(f"  -> {line}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="cortheon web-guard",
        description="Deterministic Three.js / WebGL Chromium Guard (CPU SwiftShader)",
    )
    ap.add_argument("html_files", nargs="+", help="One or more HTML scene files to verify")
    ap.add_argument("--allow-addons", action="store_true", help="Allow examples/jsm and three/addons imports (core_only=False)")
    ap.add_argument("--static-only", action="store_true", help="Run Check 1 (static HTML/JS) only without launching Chromium")
    ap.add_argument("--settle-ms", type=int, default=3500, help="Wait time after domcontentloaded in ms (default: 3500)")
    ap.add_argument("--width", type=int, default=1024, help="Viewport width (default: 1024)")
    ap.add_argument("--height", type=int, default=768, help="Viewport height (default: 768)")
    ap.add_argument("--output-dir", default=None, help="Optional directory to save default, bare, and orbited PNGs")
    ap.add_argument("--chromium", default=None, help="Explicit path to Chromium binary (else $CORTHEON_CHROMIUM, else /usr/bin/chromium)")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit structured JSON output")
    ap.add_argument("--out-json", default=None, help="Write JSON report(s) to this path")
    args = ap.parse_args(argv)

    reports = evaluate_html_batch(
        args.html_files,
        core_only=not args.allow_addons,
        viewport=(args.width, args.height),
        settle_ms=args.settle_ms,
        output_dir=args.output_dir,
        chromium_path=args.chromium,
        static_only=args.static_only,
    )

    payload: Any = reports[0].to_dict() if len(reports) == 1 else [r.to_dict() for r in reports]
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        for rep in reports:
            print(format_web_guard_report(rep))

    return 0 if all(r.passed for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
