"""Tests for Cortheon's deterministic Three.js / WebGL Chromium Guard (`flash_forge/web_guard.py`).

Covers:
  - Unit tests for Check 1 (static HTML/JS pre-check: truncation, stubs, addons, JS syntax)
  - Unit tests for Check 3/4 helpers (dominant-mode bare-canvas analysis, HUD overlap, scoring)
  - Real headless-Chromium (SwiftShader) checks on self-contained fixtures written to tmp_path
    (no network, no files outside the test):
      * truncated module script -> MUST FAIL
      * blank WebGL canvas behind a CSS sidebar, with a placeholder stub -> MUST FAIL
      * small raw-WebGL scene with drag-to-rotate -> MUST PASS
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

# Load web_guard directly so tests work cleanly in both Cortheon/.venv and Playwright-enabled venvs
# (avoids importing optional solver packages like sympy from flash_forge/__init__.py).
_WEB_GUARD_PATH = Path(__file__).resolve().parent.parent / "flash_forge" / "web_guard.py"
_SPEC = importlib.util.spec_from_file_location("flash_forge_web_guard", _WEB_GUARD_PATH)
assert _SPEC and _SPEC.loader
wg = importlib.util.module_from_spec(_SPEC)
sys.modules["flash_forge_web_guard"] = wg
_SPEC.loader.exec_module(wg)

_HAS_PLAYWRIGHT = importlib.util.find_spec("playwright") is not None



# ---------------------------------------------------------------------------
# Check 1: Static HTML/JS Pre-check Unit Tests
# ---------------------------------------------------------------------------

def test_static_passes_clean_core_threejs() -> None:
    html = """<!DOCTYPE html>
<html><head><title>OK</title></head><body>
<script type="module">
import * as THREE from 'https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js';
const scene = new THREE.Scene();
console.log(scene.type);
</script>
</body></html>"""
    res, findings = wg.run_static_check(html, core_only=True)
    assert res.passed is True
    assert res.html_complete is True
    assert res.script_blocks_checked == 1
    assert res.stub_matches == []
    assert res.banned_imports == []
    assert res.js_syntax_errors == []
    assert findings == []


def test_static_catches_truncated_html_and_unclosed_script() -> None:
    html = """<!DOCTYPE html><html><body><script type="module">
import * as THREE from 'https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js';
const x = (1 + 2"""
    res, findings = wg.run_static_check(html, core_only=True)
    assert res.passed is False
    assert res.html_complete is False
    assert len(res.js_syntax_errors) >= 1
    codes = {f.code for f in findings}
    assert "incomplete_html" in codes
    assert "js_syntax_error" in codes


def test_static_catches_placeholder_stubs() -> None:
    for stub in [
        "/* The scene continues below in the same module scope. */",
        "// rest of scene omitted",
        "// TODO: add lighting",
    ]:
        html = f"<!DOCTYPE html><html><body><script>{stub}</script></body></html>"
        res, findings = wg.run_static_check(html, core_only=True)
        assert res.passed is False
        assert any(f.code == "placeholder_stub" for f in findings)


def test_static_catches_banned_addons_when_core_only() -> None:
    html = """<!DOCTYPE html><html><body>
<script type="importmap">{"imports":{"three/addons/":"https://unpkg.com/three@0.170.0/examples/jsm/"}}</script>
<script type="module">
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
console.log(OrbitControls);
</script></body></html>"""
    res_core, findings_core = wg.run_static_check(html, core_only=True)
    assert res_core.passed is False
    assert any(f.code == "banned_addon_import" for f in findings_core)

    res_allow, findings_allow = wg.run_static_check(html, core_only=False)
    assert res_allow.passed is True
    assert findings_allow == []


def test_static_catches_js_syntax_error() -> None:
    html = """<!DOCTYPE html><html><body><script type="module">
const broken = { a: 1, ;
</script></body></html>"""
    res, findings = wg.run_static_check(html, core_only=True)
    assert res.passed is False
    assert any(f.code == "js_syntax_error" for f in findings)


def test_static_skips_importmap_and_shader_blocks() -> None:
    html = """<!DOCTYPE html><html><body>
<script type="importmap">{"imports":{"three":"https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js"}}</script>
<script type="x-shader/x-vertex">void main() { gl_Position = vec4(0.0); }</script>
<script type="module">const ok = 42; console.log(ok);</script>
</body></html>"""
    res, findings = wg.run_static_check(html, core_only=True)
    assert res.passed is True
    assert res.script_blocks_checked == 1
    assert findings == []


# ---------------------------------------------------------------------------
# Image & HUD Geometry Helpers Unit Tests
# ---------------------------------------------------------------------------

def test_bare_canvas_dominant_mode_handles_sky_and_ground() -> None:
    # Simulate an outdoor scene: top 48% uniform blue sky, bottom 52% shaded green ground + centered hero
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[:96, :, :] = [143, 184, 222]  # sky
    for y in range(96, 200):
        g = min(255, 110 + (y - 96) // 2)
        img[y, :, :] = [70, g, 65]  # shaded ground
    img[40:140, 120:180, :] = [180, 40, 40]  # hero object

    m = wg._analyze_bare_canvas(img)
    assert 0.45 <= m["bare_non_bg_frac"] <= 0.65
    assert m["edge_clipped"] is False
    assert m["lum_spread"] > 20.0


def test_bare_canvas_blank_and_hud_overlap_math() -> None:
    blank = np.full((200, 300, 3), 24, dtype=np.uint8)
    m = wg._analyze_bare_canvas(blank)
    assert m["bare_non_bg_frac"] == 0.0
    assert m["lum_spread"] == 0.0

    # HUD covering 50% of subject bbox
    overlap = wg._compute_hud_subject_overlap(
        hud_boxes=[{"x": 200, "y": 200, "w": 200, "h": 400}],
        canvas_bbox={"x": 0, "y": 0, "w": 1000, "h": 1000},
        fg_bbox_norm={"x0": 0.2, "y0": 0.2, "x1": 0.6, "y1": 0.6},
        viewport_w=1000,
        viewport_h=1000,
    )
    assert abs(overlap - 0.5) < 0.02


def test_dead_readout_regex() -> None:
    assert wg._DEAD_READOUT_RE.search("Temperature: -- °C")
    assert wg._DEAD_READOUT_RE.search("FPS: NaN")
    assert wg._DEAD_READOUT_RE.search("Angle = undefined")
    assert not wg._DEAD_READOUT_RE.search("Drag to orbit · scroll to zoom")
    assert not wg._DEAD_READOUT_RE.search("Low-poly three-tier model")


# ---------------------------------------------------------------------------
# Real headless-Chromium checks on self-contained fixtures
# ---------------------------------------------------------------------------

_TRUNCATED = """<!DOCTYPE html><html><body><canvas id="c" width="800" height="600"></canvas>
<script type="module">
const gl = document.getElementById('c').getContext('webgl');
const x = (1 + 2"""

_BLANK_BEHIND_SIDEBAR = """<!DOCTYPE html><html><head><style>
html,body{margin:0;height:100%;background:#15181e}
canvas{display:block;width:100vw;height:100vh}
#side{position:fixed;top:0;right:0;width:320px;height:100%;background:#2a2f3a;color:#ddd;font:14px sans-serif}
</style></head><body>
<canvas id="c"></canvas><div id="side">Controls</div>
<script>
const c = document.getElementById('c'); c.width = innerWidth; c.height = innerHeight;
const gl = c.getContext('webgl');
gl.clearColor(0.08, 0.09, 0.12, 1); gl.clear(gl.COLOR_BUFFER_BIT);
// rest of scene omitted
</script></body></html>"""

_VALID_WEBGL = """<!DOCTYPE html><html><head><style>
html,body{margin:0;height:100%;background:#1b1f27}
canvas{display:block;width:100vw;height:100vh}
#hint{position:fixed;left:8px;bottom:8px;color:#bbb;font:12px sans-serif}
</style></head><body>
<canvas id="c"></canvas><div id="hint">Drag to rotate</div>
<script>
const c = document.getElementById('c'); c.width = innerWidth; c.height = innerHeight;
const gl = c.getContext('webgl', {preserveDrawingBuffer: true});
const vs = 'attribute vec2 p; attribute vec3 col; uniform float a; varying vec3 v;' +
  'void main(){ float s = sin(a), k = cos(a);' +
  ' gl_Position = vec4(k*p.x - s*p.y, s*p.x + k*p.y, 0.0, 1.0); v = col; }';
const fs = 'precision mediump float; varying vec3 v; void main(){ gl_FragColor = vec4(v, 1.0); }';
function shader(t, src) { const o = gl.createShader(t); gl.shaderSource(o, src); gl.compileShader(o); return o; }
const prog = gl.createProgram();
gl.attachShader(prog, shader(gl.VERTEX_SHADER, vs));
gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog); gl.useProgram(prog);
const data = new Float32Array([
  -0.5, -0.45, 0.95, 0.30, 0.20,
   0.5, -0.45, 0.20, 0.50, 0.90,
   0.0,  0.55, 0.95, 0.95, 0.60]);
const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
const lp = gl.getAttribLocation(prog, 'p'), lc = gl.getAttribLocation(prog, 'col');
gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 2, gl.FLOAT, false, 20, 0);
gl.enableVertexAttribArray(lc); gl.vertexAttribPointer(lc, 3, gl.FLOAT, false, 20, 8);
const ua = gl.getUniformLocation(prog, 'a');
let angle = 0.2, last = null;
addEventListener('pointerdown', e => { last = e.clientX; });
addEventListener('pointerup', () => { last = null; });
addEventListener('pointermove', e => { if (last !== null) { angle += (e.clientX - last) * 0.01; last = e.clientX; } });
function frame() {
  gl.viewport(0, 0, c.width, c.height);
  gl.clearColor(0.106, 0.122, 0.153, 1); gl.clear(gl.COLOR_BUFFER_BIT);
  gl.uniform1f(ua, angle); gl.drawArrays(gl.TRIANGLES, 0, 3);
  requestAnimationFrame(frame);
}
frame();
</script></body></html>"""


def _write(tmp_path: Path, name: str, html: str) -> Path:
    p = tmp_path / name
    p.write_text(html, encoding="utf-8")
    return p


@pytest.mark.skipif(not _HAS_PLAYWRIGHT, reason="playwright not installed in active venv")
def test_real_catches_truncated_scene(tmp_path: Path) -> None:
    rep = wg.evaluate_html(_write(tmp_path, "truncated.html", _TRUNCATED), core_only=True, settle_ms=1500)
    assert rep.passed is False
    assert rep.static.html_complete is False
    assert rep.score < 0.50
    assert "incomplete_html" in {f.code for f in rep.findings}


@pytest.mark.skipif(not _HAS_PLAYWRIGHT, reason="playwright not installed in active venv")
def test_real_catches_blank_canvas_behind_sidebar(tmp_path: Path) -> None:
    rep = wg.evaluate_html(_write(tmp_path, "blank.html", _BLANK_BEHIND_SIDEBAR), core_only=True, settle_ms=1500)
    assert rep.passed is False
    assert rep.runtime is not None and rep.runtime.draw_calls == 0
    assert rep.framing_orbit is not None and rep.framing_orbit.bare_non_bg_frac < 0.02
    assert rep.framing_orbit.orbit_works is False
    codes = {f.code for f in rep.findings}
    assert {"placeholder_stub", "zero_draw_calls", "blank_canvas"}.issubset(codes), codes


@pytest.mark.skipif(not _HAS_PLAYWRIGHT, reason="playwright not installed in active venv")
def test_real_passes_valid_webgl_scene(tmp_path: Path) -> None:
    reports = wg.evaluate_html_batch(
        [_write(tmp_path, "valid.html", _VALID_WEBGL)], core_only=True, settle_ms=1500, output_dir=tmp_path
    )
    rep = reports[0]
    assert rep.passed is True, rep.repair_feedback
    assert rep.runtime is not None and rep.runtime.draw_calls > 0
    assert rep.framing_orbit is not None and rep.framing_orbit.orbit_works is True
    assert rep.framing_orbit.default_png and Path(rep.framing_orbit.default_png).exists()
    assert rep.framing_orbit.orbited_png and Path(rep.framing_orbit.orbited_png).exists()
    # the report round-trips through JSON
    assert '"passed": true' in json.dumps(rep.to_dict())
