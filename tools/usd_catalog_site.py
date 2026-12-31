# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A web page of the catalog (tools/usd_catalog.py): every run as a
thumbnail that plays when the pointer is over it, and a page that shows one
run in 3D.

    uv run --extra dev --with usd-core --with imageio-ffmpeg tools/usd_catalog_site.py catalog --out site

Open site/index.html in a browser, or publish the folder as it is (GitHub
Pages, any server of plain files). Nothing is fetched and nothing comes
from another site: the data of each run is a script the page includes, so
the pages work from the disk as well.

What is written, under the folder of --out (default: <catalog>/site):
    index.html            the thumbnails by test module, with a filter
    view.html             one run: view.html?run=<module>/<name>
    index.js              the list of the runs
    <module>/<name>.jpg   the last state, and <name>.mp4, a short video
                          that plays under the pointer
    <module>/<name>.js    the meshes of the run and their points at each
                          state, for view.html

In view.html: drag turns the model, the wheel zooms, a drag with the right
button (or with Shift) moves it; space plays and pauses, the arrow keys go
one state back or on, the slider goes to any time. The model is drawn with
WebGL 2 by the script in the page; no library is loaded.

Sources. Every page names where its runs come from: the tests of this
repository (--repository URL, --commit, by default the commit checked out)
with a link to each test module, and, for a module that reads inputs of
FEBio's test suite, that repository at the commit the tests name. A run
whose index.json entry names its input file links to that file. With
--public-only the modules that read the FEBio model repository (which is
not a public git repository) are left out.

Options: --states N (the most states kept for a run in the browser, default
60: evenly spaced, the last one always), --thumb WxH (default 480x368),
--seconds S (length of a video, default 3), --force (make again what is
there). Points are stored as 16-bit numbers within the box of the run, the
size of a displacement within its largest value.
"""

import argparse
import base64
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import usd_catalog_videos as videos

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPOSITORY = "https://github.com/JolleyLab/FEBio-Warp-Python"
SUITE = "https://github.com/febiosoftware/TestSuite"
SUITE_COMMIT = "986005fc1865f5de7f2c789b8153d6f8fe2c0acd"  # as .github/workflows/tests.yml fetches it


def reads_of(module):
    """Which outside inputs the test module reads, by the environment
    variables its text names: (the FEBio test suite, the model repository)."""
    try:
        with open(os.path.join(ROOT, "tests", module + ".py"), encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return False, False
    return "FEBIO_TEST_SUITE" in text, "FEBIO_MODEL_REPOSITORY" in text


def packed(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def triangles_and_edges(counts, indices):
    """The polygons of a mesh as triangles (a fan each) and as their
    distinct edges: two flat arrays of vertex indices."""
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    triangles, edges = [], []
    for n in np.unique(counts):
        rows = indices[starts[counts == n][:, None] + np.arange(n)[None, :]]
        for k in range(1, n - 1):
            triangles.append(rows[:, [0, k, k + 1]])
        for k in range(n):
            edges.append(rows[:, [k, (k + 1) % n]])
    triangles = np.concatenate(triangles) if triangles else np.zeros((0, 3), np.int64)
    edges = np.unique(np.sort(np.concatenate(edges), axis=1), axis=0) if edges else np.zeros((0, 2), np.int64)
    return triangles.ravel(), edges.ravel()


def run_data(path, most):
    """What view.html draws of the stage at `path`: a dictionary for JSON,
    or None for a stage with no mesh. At most `most` states are kept."""
    from pxr import Usd

    stage = Usd.Stage.Open(path)
    meshes = videos.meshes_of(stage)
    if not meshes:
        return None
    first, last = stage.GetStartTimeCode(), stage.GetEndTimeCode()
    samples = int(round(last - first)) + 1
    keep = np.unique(np.round(np.linspace(0, samples - 1, min(samples, max(most, 2)))).astype(int))
    data = (stage.GetDefaultPrim().GetCustomData() if stage.GetDefaultPrim() else None) or {}
    times = list(data.get("times") or [])
    times = [float(times[k]) for k in keep] if len(times) == samples else [float(k) for k in keep]

    frames = [[mesh["points"](first + k) for k in keep] for mesh in meshes]
    sizes = [[mesh["size"](first + k) for k in keep] for mesh in meshes]
    everything = np.concatenate([p for per_mesh in frames for p in per_mesh])
    low, high = everything.min(axis=0), everything.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    largest = max((float(s.max()) for per_mesh in sizes for s in per_mesh if s is not None and len(s)), default=0.0)
    parts = []
    for mesh, points, size in zip(meshes, frames, sizes):
        triangles, edges = triangles_and_edges(mesh["counts"], mesh["indices"])
        quantized = np.stack([np.round((p - low) / span * 65535.0) for p in points]).astype(np.uint16)
        part = {
            "name": mesh["name"],
            "kind": mesh["kind"],
            "color": [round(float(c), 4) for c in mesh["color"]],
            "points": len(points[0]),
            "position": packed(quantized),
            "triangles": packed(triangles.astype(np.uint32)),
            "edges": packed(edges.astype(np.uint32)) if mesh["kind"] == "faces" else "",
        }
        if largest > 0.0 and all(s is not None for s in size):
            part["size"] = packed(np.stack([np.round(s / largest * 65535.0) for s in size]).astype(np.uint16))
        parts.append(part)
    return {
        "test": str(data.get("test") or os.path.splitext(os.path.basename(path))[0]),
        "about": str(data.get("about") or ""),
        "times": times,
        "low": low.tolist(),
        "span": span.tolist(),
        "largest": largest,
        "parts": parts,
    }


STYLE = """
:root{color-scheme:light dark;--bg:#fafafa;--fg:#1f2328;--dim:#667;--line:#d0d7de;--card:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#15181c;--fg:#e6e8ea;--dim:#99a;--line:#333a42;--card:#1c2026}}
body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}
a{color:inherit}small,.dim{color:var(--dim)}
"""

INDEX = (
    """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Simulation tests</title>
<style>"""
    + STYLE
    + """
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 20px;
 display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:2}
h1{font-size:18px;margin:0}h2{font-size:15px;margin:26px 20px 10px}
input{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);
 color:var(--fg);min-width:260px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px;padding:0 20px}
.card{display:block;text-decoration:none;border:1px solid var(--line);border-radius:8px;overflow:hidden;
 background:var(--card)}
.card:hover,.card:focus-visible{border-color:#4c8dd6;outline:none}
.shot{position:relative;aspect-ratio:4/3;background:#fff}
.shot img,.shot video{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
.card p{margin:0;padding:8px 10px 10px}.card b{word-break:break-word;font-weight:600}
</style></head><body>
<header><h1>Simulation tests</h1><input id="filter" type="search" placeholder="Filter by test name or text"
 aria-label="Filter"><span id="count" class="dim"></span></header>
<p id="sources" style="margin:14px 20px 0"></p>
<main id="main"></main>
<script src="index.js"></script>
<script>
const main = document.getElementById("main"), filter = document.getElementById("filter");
function text(tag, value, parent) { const e = document.createElement(tag); e.textContent = value; parent.append(e); return e; }
function link(href, value, parent) { const a = text("a", value, parent); a.href = href; return a; }
(function sources() {
  if (typeof CATALOG_SOURCES === "undefined") return;
  const p = document.getElementById("sources"), s = CATALOG_SOURCES;
  p.append("Runs of the tests of "); link(s.repository + "/tree/" + s.commit + "/tests", s.repository.split("/").slice(-2).join("/"), p);
  p.append(" at commit " + s.commit.slice(0, 7) + ". Runs marked \u201cFEBio test suite\u201d are in test modules that read inputs of ");
  link(s.suite + "/tree/" + s.suiteCommit, s.suite.split("/").slice(-2).join("/"), p);
  p.append(" (commit " + s.suiteCommit.slice(0, 7) + "), the original source of those models.");
})();
function card(run) {
  const a = document.createElement("a");
  a.className = "card"; a.href = "view.html?run=" + encodeURIComponent(run.file);
  const shot = document.createElement("div"); shot.className = "shot";
  const img = document.createElement("img"); img.loading = "lazy"; img.alt = ""; img.src = run.file + ".jpg";
  shot.append(img); a.append(shot);
  let video = null;
  const play = () => {
    if (!video) {
      video = document.createElement("video");
      video.muted = true; video.loop = true; video.playsInline = true; video.src = run.file + ".mp4";
      shot.append(video);
    }
    video.style.display = ""; video.play().catch(() => {});
  };
  const stop = () => { if (video) { video.pause(); video.currentTime = 0; video.style.display = "none"; } };
  a.addEventListener("mouseenter", play); a.addEventListener("focus", play);
  a.addEventListener("mouseleave", stop); a.addEventListener("blur", stop);
  const p = document.createElement("p");
  text("b", run.name, p);
  if (run.about) { p.append(document.createElement("br")); text("span", run.about, p); }
  p.append(document.createElement("br")); text("small", run.facts + (run.suite ? " \u00b7 FEBio test suite" : ""), p);
  a.append(p);
  return a;
}
function draw() {
  const words = filter.value.toLowerCase().split(/\\s+/).filter(Boolean);
  main.textContent = "";
  let shown = 0, group = null, grid = null;
  for (const run of CATALOG_INDEX) {
    const hay = (run.test + " " + run.about).toLowerCase();
    if (!words.every(w => hay.includes(w))) continue;
    if (run.module !== group) {
      group = run.module;
      const h = document.createElement("h2"); main.append(h);
      if (run.source) link(run.source, group, h); else h.textContent = group;
      grid = document.createElement("div"); grid.className = "grid"; main.append(grid);
    }
    grid.append(card(run)); shown++;
  }
  document.getElementById("count").textContent = shown + " of " + CATALOG_INDEX.length + " runs";
}
filter.addEventListener("input", draw); draw();
</script></body></html>
"""
)

VIEW = (
    """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Simulation</title>
<style>"""
    + STYLE
    + """
html,body{height:100%}body{display:flex;flex-direction:column}
header{padding:8px 14px;border-bottom:1px solid var(--line);display:flex;gap:14px;align-items:baseline;flex-wrap:wrap}
header b{word-break:break-word}
#stage{flex:1;min-height:0;position:relative;background:#fff}
canvas{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:grab}
#note{position:absolute;left:14px;top:10px;color:#444;max-width:70%}
#scale{position:absolute;right:14px;top:14px;color:#222;font-size:12px;text-align:right}
#scale i{display:block;width:16px;height:180px;margin-left:auto;border:1px solid #888;
 background:linear-gradient(to top,hsl(223,80%,55%),hsl(180,80%,50%),hsl(120,80%,50%),hsl(60,85%,52%),hsl(0,85%,55%))}
footer{padding:8px 14px;border-top:1px solid var(--line);display:flex;gap:12px;align-items:center;flex-wrap:wrap}
button,select{font:inherit;padding:5px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);
 color:var(--fg);cursor:pointer}
input[type=range]{flex:1;min-width:160px}#clock{min-width:210px;font-variant-numeric:tabular-nums}
</style></head><body>
<header><a href="index.html">All runs</a><b id="name"></b><span id="about" class="dim"></span>
<span id="from" class="dim"></span>
<span style="margin-left:auto"><a id="prev" href="#">Previous</a> &nbsp; <a id="next" href="#">Next</a></span></header>
<div id="stage"><canvas id="canvas"></canvas><div id="note"></div>
<div id="scale"><span id="top"></span><i></i><span>0</span><br>displacement</div></div>
<footer><button id="play">Pause</button><input id="time" type="range" min="0" max="1" step="0.001" value="0"
 aria-label="Time"><span id="clock"></span>
<select id="color" aria-label="Color"><option value="size">Color: displacement</option>
<option value="part">Color: part</option></select>
<label><input id="edges" type="checkbox" checked> Edges</label><button id="fit">Reset view</button></footer>
<script src="index.js"></script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const wanted = new URLSearchParams(location.search).get("run") || "";
const note = $("note"), canvas = $("canvas");
const gl = canvas.getContext("webgl2", {antialias: true});
const known = typeof CATALOG_INDEX === "undefined" ? [] : CATALOG_INDEX;
const at = known.findIndex(r => r.file === wanted);
if (at >= 0 && typeof CATALOG_SOURCES !== "undefined") {
  const from = $("from"), me = known[at], s = CATALOG_SOURCES;
  const add = (href, value) => { const a = document.createElement("a"); a.href = href; a.textContent = value; from.append(a); };
  if (me.source) { from.append("Source: "); add(me.source, "tests/" + me.module + ".py"); }
  if (me.input) { from.append("; input: "); add(me.input, me.input.split("/").pop() + " of the FEBio test suite"); }
  else if (me.suite) { from.append("; this module reads inputs of the "); add(s.suite + "/tree/" + s.suiteCommit, "FEBio test suite"); }
}
if (at >= 0 && known.length > 1) {
  $("prev").href = "view.html?run=" + encodeURIComponent(known[(at + known.length - 1) % known.length].file);
  $("next").href = "view.html?run=" + encodeURIComponent(known[(at + 1) % known.length].file);
}
function bytes(text) { const b = atob(text), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; }

const VS = `#version 300 es
in vec3 p0; in vec3 p1; in float s0; in float s1;
uniform vec3 low, span; uniform float blend; uniform mat4 view, projection;
out vec3 eye; out float size;
void main() { vec4 e = view * vec4(low + span * mix(p0, p1, blend), 1.0); eye = e.xyz; size = mix(s0, s1, blend);
  gl_Position = projection * e; }`;
const FS = `#version 300 es
precision highp float;
in vec3 eye; in float size; uniform vec3 color; uniform int mode; out vec4 result;
vec3 hue(float h) { vec3 k = abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0; return clamp(k, 0.0, 1.0); }
void main() {
  if (mode == 2) { result = vec4(color, 1.0); return; }
  vec3 base = mode == 1 ? mix(vec3(1.0), hue(0.62 * (1.0 - clamp(size, 0.0, 1.0))), 0.82) * 0.95 : color;
  vec3 n = normalize(cross(dFdx(eye), dFdy(eye)));
  float light = 0.42 + 0.58 * abs(dot(n, normalize(vec3(0.25, 0.35, 1.0))));
  result = vec4(base * light, 1.0);
}`;
function shader(type, source) { const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; }

let run = null, parts = [], program = null, where = {}, frames = 1, cursor = 0, playing = true, last = 0;
const camera = {center: [0, 0, 0], distance: 1, turn: -0.9, lift: 0.5, radius: 1};

function fit() {
  const s = run.span, l = run.low;
  camera.center = [l[0] + s[0] / 2, l[1] + s[1] / 2, l[2] + s[2] / 2];
  camera.radius = Math.max(0.5 * Math.hypot(s[0], s[1], s[2]), 1e-12);
  camera.distance = camera.radius / Math.sin(0.5 * 0.6) * 1.05;
  const flat = [0, 1, 2].filter(k => s[k] <= 1e-9 * Math.max(...s));
  camera.turn = -0.9; camera.lift = 0.5;
  if (flat.length === 1 && flat[0] === 2) { camera.turn = -Math.PI / 2; camera.lift = Math.PI / 2 - 1e-3; }
  if (flat.length === 1 && flat[0] === 1) { camera.turn = -Math.PI / 2; camera.lift = 0; }
  if (flat.length === 1 && flat[0] === 0) { camera.turn = 0; camera.lift = 0; }
}
function matrices() {
  const c = camera, ce = Math.cos(c.lift), d = [ce * Math.cos(c.turn), ce * Math.sin(c.turn), Math.sin(c.lift)];
  const eye = [c.center[0] + c.distance * d[0], c.center[1] + c.distance * d[1], c.center[2] + c.distance * d[2]];
  const norm = v => { const n = Math.hypot(...v) || 1; return v.map(x => x / n); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const z = d, x = norm(cross([0, 0, 1], z)), y = cross(z, x), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const view = [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
  const near = Math.max(c.distance - 4 * c.radius, c.distance * 0.01), far = c.distance + 4 * c.radius;
  const f = 1 / Math.tan(0.3), aspect = canvas.width / Math.max(canvas.height, 1);
  const projection = [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0];
  return {view, projection, x, y};
}
function draw() {
  const w = Math.round(canvas.clientWidth * devicePixelRatio), h = Math.round(canvas.clientHeight * devicePixelRatio);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h); gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (!run) return;
  const k = Math.min(Math.floor(cursor), frames - 1), k1 = Math.min(k + 1, frames - 1), m = matrices();
  gl.useProgram(program);
  gl.uniformMatrix4fv(where.view, false, m.view); gl.uniformMatrix4fv(where.projection, false, m.projection);
  gl.uniform3fv(where.low, run.low); gl.uniform3fv(where.span, run.span); gl.uniform1f(where.blend, cursor - k);
  const bySize = $("color").value === "size" && run.largest > 0;
  for (const part of parts) {
    gl.bindBuffer(gl.ARRAY_BUFFER, part.position);
    gl.vertexAttribPointer(where.p0, 3, gl.UNSIGNED_SHORT, true, 0, k * part.points * 6);
    gl.vertexAttribPointer(where.p1, 3, gl.UNSIGNED_SHORT, true, 0, k1 * part.points * 6);
    for (const [name, frame] of [["s0", k], ["s1", k1]]) {
      if (part.size) { gl.enableVertexAttribArray(where[name]); gl.bindBuffer(gl.ARRAY_BUFFER, part.size);
        gl.vertexAttribPointer(where[name], 1, gl.UNSIGNED_SHORT, true, 0, frame * part.points * 2);
      } else { gl.disableVertexAttribArray(where[name]); gl.vertexAttrib1f(where[name], 0); }
    }
    gl.uniform3fv(where.color, part.color); gl.uniform1i(where.mode, bySize && part.size ? 1 : 0);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, part.triangles);
    gl.drawElements(gl.TRIANGLES, part.triangleCount, gl.UNSIGNED_INT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    if (part.edges && $("edges").checked) {
      gl.uniform3fv(where.color, [0.2, 0.2, 0.2]); gl.uniform1i(where.mode, 2);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, part.edges); gl.drawElements(gl.LINES, part.edgeCount, gl.UNSIGNED_INT, 0);
    }
  }
}
function label() {
  const k = Math.min(Math.floor(cursor), frames - 1), k1 = Math.min(k + 1, frames - 1), t = run.times;
  const time = t[k] + (t[k1] - t[k]) * (cursor - k);
  $("clock").textContent = "time " + time.toPrecision(4) + " of " + t[frames - 1].toPrecision(4) +
    "   state " + (Math.round(cursor) + 1) + " of " + frames;
  $("time").value = frames > 1 ? cursor / (frames - 1) : 0;
}
function tick(now) {
  if (run && playing && frames > 1) {
    cursor += (now - last) / 4000 * (frames - 1);
    if (cursor > frames - 1 + 0.15 * (frames - 1)) cursor = 0;  // a short rest at the end
  }
  last = now;
  if (run) { const held = cursor; cursor = Math.min(cursor, frames - 1); draw(); label(); cursor = held; }
  requestAnimationFrame(tick);
}
function go(value) { playing = false; $("play").textContent = "Play"; cursor = Math.max(0, Math.min(frames - 1, value)); }

window.CATALOG_RUN = function (data) {
  if (!gl) { note.textContent = "This browser has no WebGL 2, which the page draws with."; return; }
  run = data; frames = run.times.length;
  document.title = run.test; $("name").textContent = run.test; $("about").textContent = run.about;
  $("top").textContent = run.largest.toPrecision(3);
  if (!(run.largest > 0)) { $("scale").style.display = "none"; $("color").value = "part"; }
  program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER, VS)); gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(program);
  for (const n of ["p0", "p1", "s0", "s1"]) where[n] = gl.getAttribLocation(program, n);
  for (const n of ["low", "span", "blend", "view", "projection", "color", "mode"]) where[n] = gl.getUniformLocation(program, n);
  gl.enableVertexAttribArray(where.p0); gl.enableVertexAttribArray(where.p1);
  const buffer = (target, text) => { const b = gl.createBuffer(); gl.bindBuffer(target, b);
    const a = bytes(text); gl.bufferData(target, a, gl.STATIC_DRAW); return [b, a.length]; };
  parts = run.parts.map(p => {
    const [triangles, tb] = buffer(gl.ELEMENT_ARRAY_BUFFER, p.triangles);
    const [edges, eb] = p.edges ? buffer(gl.ELEMENT_ARRAY_BUFFER, p.edges) : [null, 0];
    return {points: p.points, color: p.color, position: buffer(gl.ARRAY_BUFFER, p.position)[0],
      size: p.size ? buffer(gl.ARRAY_BUFFER, p.size)[0] : null, triangles, triangleCount: tb / 4, edges, edgeCount: eb / 4};
  });
  gl.enable(gl.DEPTH_TEST); fit(); note.textContent = "";
};

$("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "Pause" : "Play";
  if (playing && cursor >= frames - 1) cursor = 0; };
$("time").oninput = e => go(e.target.value * (frames - 1));
$("fit").onclick = () => run && fit();
addEventListener("keydown", e => {
  if (!run || e.target.tagName === "SELECT") return;
  if (e.key === " ") { e.preventDefault(); $("play").click(); }
  else if (e.key === "ArrowLeft") go(Math.round(Math.min(cursor, frames - 1)) - 1);
  else if (e.key === "ArrowRight") go(Math.round(Math.min(cursor, frames - 1)) + 1);
  else if (e.key === "Home") go(0); else if (e.key === "End") go(frames - 1);
});
const pointers = new Map(); let pinch = 0;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("pointerdown", e => { canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, {x: e.clientX, y: e.clientY, move: e.button === 2 || e.shiftKey}); pinch = 0; });
canvas.addEventListener("pointerup", e => { pointers.delete(e.pointerId); pinch = 0; });
canvas.addEventListener("pointercancel", e => { pointers.delete(e.pointerId); pinch = 0; });
canvas.addEventListener("pointermove", e => {
  const p = pointers.get(e.pointerId); if (!p || !run) return;
  const dx = e.clientX - p.x, dy = e.clientY - p.y; p.x = e.clientX; p.y = e.clientY;
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()], gap = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch) camera.distance *= pinch / Math.max(gap, 1); pinch = gap; return;
  }
  if (p.move) {
    const m = matrices(), scale = 2 * camera.distance * Math.tan(0.3) / Math.max(canvas.clientHeight, 1);
    for (let k = 0; k < 3; k++) camera.center[k] += (-dx * m.x[k] + dy * m.y[k]) * scale;
  } else {
    camera.turn -= dx * 0.008; camera.lift = Math.max(-1.55, Math.min(1.55, camera.lift + dy * 0.008));
  }
});
canvas.addEventListener("wheel", e => { e.preventDefault(); camera.distance *= Math.exp(e.deltaY * 0.0012); }, {passive: false});

if (/^[A-Za-z0-9_.\\-]+(\\/[A-Za-z0-9_.\\-]+)*$/.test(wanted) && !wanted.includes("..")) {
  note.textContent = "Loading...";
  const s = document.createElement("script"); s.src = wanted + ".js";
  s.onerror = () => { note.textContent = "No run named " + wanted + " here."; };
  document.body.append(s);
} else note.textContent = "Open this page from index.html.";
requestAnimationFrame(tick);
</script></body></html>
"""
)


def facts_of(entry):
    """One line on a run, from its entry of the catalog's index.json."""
    if not entry:
        return ""
    elements = ", ".join(f"{n} {kind}" for kind, n in entry["elements"].items())
    return (
        f"{entry['nodes']} nodes; {elements}; {entry['states']} states to time {entry['times'][1]:.4g}; "
        f"largest displacement {entry['largest_displacement']:.3g}"
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("catalog", help="the folder tools/usd_catalog.py wrote")
    p.add_argument("--out", help="the folder of the pages (default: <catalog>/site)")
    p.add_argument("--states", type=int, default=60, metavar="N")
    p.add_argument("--thumb", default="480x368", metavar="WxH")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--force", action="store_true", help="make again what is there")
    p.add_argument("--repository", default=REPOSITORY, metavar="URL", help="where the tests are published")
    p.add_argument("--commit", help="the commit of the tests (default: the one checked out)")
    p.add_argument("--public-only", action="store_true", help="leave out modules that read the model repository")
    args = p.parse_args(argv)
    if not args.commit:
        told = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        args.commit = told.stdout.strip() or "main"
    for module, extra in (("pxr", "usd-core"), ("vtk", "vtk"), ("imageio_ffmpeg", "imageio-ffmpeg")):
        try:
            __import__(module)
        except ImportError:
            sys.exit(f'usd_catalog_site: {module} is not installed: run with "uv run --extra dev --with {extra}"')
    catalog = os.path.abspath(args.catalog)
    out = os.path.abspath(args.out or os.path.join(catalog, "site"))
    size = tuple(16 * max(1, round(int(v) / 16)) for v in args.thumb.lower().split("x"))  # whole blocks of the codec
    about = {}
    listing = os.path.join(catalog, "index.json")
    if os.path.exists(listing):
        with open(listing, encoding="utf-8") as f:
            for entry in json.load(f):
                about.setdefault(os.path.splitext(entry["file"])[0], entry)
    files = sorted(
        os.path.join(base, name)
        for base, folders, names in os.walk(catalog)
        if not os.path.abspath(base).startswith(out)
        for name in names
        if name.lower().endswith(videos.EXTENSIONS)
    )
    runs, failed, left_out = [], 0, 0
    for n, path in enumerate(files, 1):
        key = os.path.splitext(os.path.relpath(path, catalog))[0].replace(os.sep, "/")
        module = key.split("/")[0] if "/" in key else ""
        suite, model_repository = reads_of(module)
        if args.public_only and (
            model_repository or about.get(key, {}).get("input", "").startswith("model_repository:")
        ):
            left_out += 1
            continue
        target = os.path.join(out, *key.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        try:
            if args.force or not all(os.path.exists(target + e) for e in (".js", ".mp4", ".jpg")):
                data = run_data(path, args.states)
                if data is None:
                    print(f"[{n}/{len(files)}] {key}: no mesh", flush=True)
                    continue
                with open(target + ".js", "w", encoding="utf-8") as f:
                    f.write("CATALOG_RUN(" + json.dumps(data, separators=(",", ":")) + ");\n")
                videos.record(path, target + ".mp4", args.seconds, 15, size, "displacement", poster=target + ".jpg")
                print(f"[{n}/{len(files)}] {key}", flush=True)
        except Exception as error:  # one run that cannot be drawn does not stop the rest
            failed += 1
            print(f"usd_catalog_site: {key}: {type(error).__name__}: {error}", file=sys.stderr)
            continue
        entry = about.get(key, {})
        test = entry.get("test", key.replace("/", "."))
        where = entry.get("input", "")
        runs.append(
            {
                "file": key,
                "module": module,
                "source": f"{args.repository}/blob/{args.commit}/tests/{module}.py" if module else "",
                "suite": suite,
                "input": f"{SUITE}/blob/{SUITE_COMMIT}/{where[6:]}" if where.startswith("suite:") else "",
                "test": test,
                "name": test.partition(".")[2] or test,
                "about": entry.get("about", ""),
                "facts": facts_of(entry),
            }
        )
    with open(os.path.join(out, "index.js"), "w", encoding="utf-8") as f:
        f.write("const CATALOG_INDEX = " + json.dumps(runs, separators=(",", ":")) + ";\n")
        sources = {
            "repository": args.repository,
            "commit": args.commit,
            "suite": SUITE,
            "suiteCommit": SUITE_COMMIT,
        }
        f.write("const CATALOG_SOURCES = " + json.dumps(sources) + ";\n")
    for name, text in (("index.html", INDEX), ("view.html", VIEW)):
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            f.write(text)
    print(
        f"usd_catalog_site: {len(runs)} runs in {out}"
        + (f"; {left_out} left out (model repository)" if left_out else "")
        + (f"; {failed} failed" if failed else "")
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
