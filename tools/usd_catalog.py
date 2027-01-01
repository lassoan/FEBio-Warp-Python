# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A catalog of the simulations the tests run, as OpenUSD files.

Runs tests through tools/run_tests.py and, for every model a test solves
(every call of `febio_warp.analysis.steps.run`), writes one OpenUSD file
with the shape of the model at each state of the run as a time sample.
tools/usd_view.py plays the files in a VTK window, and
tools/usd_catalog_videos.py makes a video of each. They also open in any
OpenUSD viewer that plays time samples (Blender, usdview, NVIDIA Omniverse).

    uv run --extra dev --with usd-core tools/usd_catalog.py --out catalog --tier quick
    uv run --extra dev --with usd-core tools/usd_catalog.py --out catalog --modules test_ring_in_tube

On a GPU, install usd-core into the environment in place of --with: in the
environment that --with makes, CuPy did not find the CUDA libraries of the
gpu extra, and the tests that use cuDSS ended in errors.

    uv sync --extra dev --extra gpu; uv pip install usd-core
    uv run --no-sync tools/usd_catalog.py --out catalog --tier comprehensive --device cuda:0

Options of its own: --out FOLDER, --per-test N (the most models kept for one
test, default 2: a gradient check runs the same model many times), --ascii
(.usda in place of .usdc), --keep-still (also runs in which nothing moves).
Every other option goes to tools/run_tests.py as written (--tier, --domain,
--modules, -k, --device, -v); --devices is refused, since the runs of the
other devices would be in other processes.

What is written, under FOLDER:
    <test module>/<class>.<test>[.<n>].usdc   one run
    index.json                                one entry per file: the test,
                                              the first line of its docstring,
                                              nodes, elements by type, states,
                                              times, the largest displacement,
                                              and the input file where the
                                              model was read from one (under
                                              FEBIO_TEST_SUITE: "suite:<path>")

In a file: /Model is the default prim, with one child per part. Solids are
meshes of their outer faces, shells are meshes, beams, trusses and springs
are thin prisms (a viewer that draws no curves still shows them). Points
are time-sampled, one time code per state; the times of the run are in the
custom data of /Model with the test's name and docstring. The primvar
`displacement` holds the size of each point's displacement.

Not caught: a run in another process (a test of the command line), and a
test that solves without `run`. A run that stops with an error is written
as far as it went.
"""

import argparse
import hashlib
import inspect
import json
import os
import re
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")

# Local node numbers of the segments of a line element, and of the faces of
# the others (model.ELEMENT_FACES, read at the first write).
SEGMENTS = {"line2": ((0, 1),), "line3": ((0, 2), (2, 1))}
# One color per part, in turn (a qualitative palette).
COLORS = [
    (0.30, 0.47, 0.66),
    (0.96, 0.52, 0.19),
    (0.35, 0.63, 0.31),
    (0.88, 0.34, 0.35),
    (0.47, 0.72, 0.70),
    (0.93, 0.79, 0.28),
    (0.69, 0.48, 0.63),
    (0.61, 0.46, 0.38),
]
SIDES = 6  # of the prism drawn for a line


def outer_faces(block, faces_of):
    """The faces of a solid block that belong to one element only, as rows
    of node indices padded with -1 (a triangle beside quadrilaterals)."""
    local = faces_of[block.febio_type]
    rows = []
    for face in local:
        f = block.connectivity[:, list(face)].astype(np.int64)
        rows.append(np.pad(f, ((0, 0), (0, 4 - f.shape[1])), constant_values=-1))
    faces = np.concatenate(rows)
    key = np.sort(np.where(faces < 0, np.iinfo(np.int64).max, faces), axis=1)
    _, first, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    return faces[np.sort(first[counts == 1])]


def parts_of(model):
    """The drawable parts of a model: (name, kind, array), where kind is
    "faces" with rows of node indices padded with -1, or "lines" with pairs
    of node indices. A solid gives its outer faces, a shell its elements,
    a line element and a spring their segments."""
    from febio_warp.model.model import ELEMENT_FACES

    parts = []
    for block in model.mesh.blocks:
        if not block.count:
            continue
        kind = block.febio_type
        if kind in SEGMENTS:
            lines = np.concatenate([block.connectivity[:, list(s)] for s in SEGMENTS[kind]])
            parts.append((block.name, "lines", lines))
        elif kind in ELEMENT_FACES:
            parts.append((block.name, "faces", outer_faces(block, ELEMENT_FACES)))
    try:
        springs = model.discrete_sets()
    except Exception:  # a model with a Discrete section the reader does not take
        springs = []
    for name, pairs, *_ in springs:
        if len(pairs):
            parts.append((name, "lines", np.asarray(pairs)))
    return parts


def prisms(a, b, radius):
    """Points of a prism of SIDES sides around each segment from `a` to `b`
    ((n, 3) each): (n * 2 * SIDES, 3), the ring at `a` then the ring at `b`
    of each segment."""
    axis = b - a
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    axis = np.divide(axis, length, out=np.tile([0.0, 0.0, 1.0], (len(a), 1)), where=length > 0)
    # A direction that is not along the axis, then two normals.
    helper = np.where(np.abs(axis[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(axis, u)
    angle = 2.0 * np.pi * np.arange(SIDES) / SIDES
    ring = radius * (np.cos(angle)[None, :, None] * u[:, None, :] + np.sin(angle)[None, :, None] * v[:, None, :])
    return np.concatenate([a[:, None, :] + ring, b[:, None, :] + ring], axis=1).reshape(-1, 3)


def prism_faces(count):
    """Face vertex indices of `count` prisms as `prisms` lays out their
    points: SIDES quadrilaterals each."""
    k = np.arange(SIDES)
    one = np.stack([k, (k + 1) % SIDES, (k + 1) % SIDES + SIDES, k + SIDES], axis=1)
    return (one[None] + 2 * SIDES * np.arange(count)[:, None, None]).reshape(-1, 4)


def legal(name, taken=None):
    """`name` as a prim or file name: letters, digits and underscores, not
    starting with a digit, and not one of `taken`."""
    text = re.sub(r"[^A-Za-z0-9_]", "_", str(name)) or "part"
    if text[0].isdigit():
        text = "_" + text
    if taken is not None:
        base, n = text, 1
        while text in taken:
            n += 1
            text = f"{base}_{n}"
        taken.add(text)
    return text


def write_usd(path, model, frames, times, about):
    """One stage at `path`: the parts of `model` with their points at each
    of `frames` ((N, 3) positions of the nodes, one per state) as time
    samples 0, 1, ... `times` are the times of the run and `about` goes to
    the custom data of /Model with them."""
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    count = len(frames)
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(max(count - 1, 0))
    # About four seconds for the run, between 1 and 24 states a second.
    rate = float(min(24, max(1, round(count / 4.0))))
    stage.SetTimeCodesPerSecond(rate)
    stage.SetFramesPerSecond(rate)
    root = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomData({**about, "times": Vt.DoubleArray([float(t) for t in times])})

    reference = frames[0]
    span = np.ptp(np.concatenate(frames), axis=0)
    radius = 0.004 * max(float(np.linalg.norm(span)), 1e-12)
    taken = set()
    for index, (name, kind, array) in enumerate(parts_of(model)):
        mesh = UsdGeom.Mesh.Define(stage, f"/Model/{legal(name, taken)}")
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.GetPrim().SetCustomDataByKey("kind", kind)  # "faces", or "lines" drawn as prisms
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*COLORS[index % len(COLORS)])])
        if kind == "faces":
            nodes, inverse = np.unique(array[array >= 0], return_inverse=True)
            counts = (array >= 0).sum(axis=1)
            indices = inverse
            points = lambda x: x[nodes]
            moved = lambda x: np.linalg.norm(x[nodes] - reference[nodes], axis=1)
        else:
            a, b = array[:, 0], array[:, 1]
            counts = np.full(len(array) * SIDES, 4)
            indices = prism_faces(len(array)).ravel()
            points = lambda x: prisms(x[a], x[b], radius)
            ends = np.stack([np.repeat(a, SIDES), np.repeat(b, SIDES)], axis=1).ravel()
            moved = lambda x: np.linalg.norm(x[ends] - reference[ends], axis=1)
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts.astype(np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.astype(np.int32)))
        attribute = mesh.CreatePointsAttr()
        size = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "displacement", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
        )
        extent = mesh.CreateExtentAttr()
        for k, x in enumerate(frames):
            p = points(x).astype(np.float32)
            attribute.Set(Vt.Vec3fArray.FromNumpy(p), k)
            size.Set(Vt.FloatArray.FromNumpy(moved(x).astype(np.float32)), k)
            extent.Set(Vt.Vec3fArray.FromNumpy(np.stack([p.min(axis=0), p.max(axis=0)])), k)
    stage.GetRootLayer().Save()


def input_of(model):
    """Where `model` was read from, if `read_feb` read it from a file:
    "suite:<path>" under FEBIO_TEST_SUITE, "model_repository:<path>" under
    FEBIO_MODEL_REPOSITORY, "repository:<path>" under this repository;
    otherwise "" (a model built from text, or a file elsewhere)."""
    path = getattr(model, "_catalog_input", None)
    if not path:
        return ""
    path = os.path.abspath(str(path))
    for label, base in (
        ("suite", os.environ.get("FEBIO_TEST_SUITE")),
        ("model_repository", os.environ.get("FEBIO_MODEL_REPOSITORY")),
        ("repository", ROOT),
    ):
        if base and os.path.normcase(path).startswith(os.path.normcase(os.path.abspath(base)) + os.sep):
            return f"{label}:{os.path.relpath(path, base).replace(os.sep, '/')}"
    return ""


class Catalog:
    """The runs caught so far and the files written for them."""

    def __init__(self, out, per_test, extension, keep_still):
        self.out, self.per_test, self.extension, self.keep_still = out, per_test, extension, keep_still
        self.entries = []
        self.models = {}  # test -> the model keys written for it
        self.written = {}  # hash of a whole run -> its file
        self.names = set()
        self.current = None  # the test that is running, with its docstring
        self.failed = 0

    def caller(self):
        """The test that is running; outside one (a fixture of a class or
        of a module), the outermost function of the tests folder on the
        stack."""
        if self.current is not None:
            return self.current
        found = None
        for frame in inspect.stack():
            if os.path.dirname(os.path.abspath(frame.filename)) == TESTS and os.path.basename(
                frame.filename
            ).startswith("test"):
                module = os.path.basename(frame.filename)[:-3]
                found = (f"{module}.{frame.frame.f_code.co_qualname}", "")
        return found or ("unknown.run", "")

    def add(self, system, results):
        """Write the run of `system` that gave `results`, unless its test
        has its share of models, nothing moves, or the same run is written
        already (then the index names that file again)."""
        model = getattr(system, "model", None)
        states = [s for s in getattr(results, "states", []) if getattr(s, "displacement", None) is not None]
        if model is None or not states or not len(model.mesh.nodes):
            return
        test, doc = self.caller()
        nodes = np.asarray(model.mesh.nodes, dtype=float)
        if any(np.shape(s.displacement) != nodes.shape for s in states):
            return
        times = [float(s.time) for s in states]
        frames = [nodes + np.asarray(s.displacement, dtype=float) for s in states]
        if times[0] > 0.0:  # a plot level without the state at time zero
            times, frames = [0.0, *times], [nodes, *frames]
        if not all(np.isfinite(f).all() for f in frames):
            return
        largest = max(float(np.abs(f - nodes).max()) for f in frames)
        if not self.keep_still and (len(frames) < 2 or largest == 0.0):
            return
        shape = hashlib.sha1(nodes.tobytes())
        for block in model.mesh.blocks:
            shape.update(block.febio_type.encode() + np.ascontiguousarray(block.connectivity).tobytes())
        mine = self.models.setdefault(test, [])
        if shape.hexdigest() in mine or len(mine) >= self.per_test:
            return
        mine.append(shape.hexdigest())
        whole = shape.copy()
        for f in frames:
            whole.update(f.tobytes())
        entry = {
            "test": test,
            "about": doc,
            "input": input_of(model),
            "nodes": len(nodes),
            "elements": {},
            "states": len(frames),
            "times": [times[0], times[-1]],
            "largest_displacement": largest,
        }
        for block in model.mesh.blocks:
            entry["elements"][block.febio_type] = entry["elements"].get(block.febio_type, 0) + block.count
        if whole.hexdigest() in self.written:
            entry["file"] = self.written[whole.hexdigest()]
            entry["same_run_as_an_earlier_test"] = True
        else:
            module, _, rest = test.partition(".")
            stem = re.sub(r"[^A-Za-z0-9_.]", "_", rest or module)[:120]
            name, n = f"{module}/{stem}", 1
            while name in self.names:
                n += 1
                name = f"{module}/{stem}.{n}"
            self.names.add(name)
            entry["file"] = f"{name}.{self.extension}"
            path = os.path.join(self.out, module, os.path.basename(entry["file"]))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_usd(path, model, frames, times, {"test": test, "about": doc})
            self.written[whole.hexdigest()] = entry["file"]
        self.entries.append(entry)

    def save(self):
        os.makedirs(self.out, exist_ok=True)
        with open(os.path.join(self.out, "index.json"), "w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=1)


def install(catalog):
    """Put the catalog between the tests and `steps.run`: the function of
    the module is replaced before the tests are imported, and so is every
    copy of it that a module of the package holds by name. `read_feb` is
    replaced the same way, to note the file of each model. `TestCase.run`
    names the running test."""
    import febio_warp.analysis.steps as steps

    original = steps.run

    def run(system, *args, **kwargs):
        try:
            out = original(system, *args, **kwargs)
        except BaseException as error:
            caught(system, getattr(error, "results", None))
            raise
        caught(system, out[0] if isinstance(out, tuple) else out)
        return out

    def caught(system, results):
        if results is None:
            return
        try:
            catalog.add(system, results)
        except Exception as error:  # the catalog never fails a test
            catalog.failed += 1
            print(f"usd_catalog: not written ({type(error).__name__}: {error})", file=sys.stderr)

    run.__doc__, run.__wrapped__ = original.__doc__, original
    steps.run = run

    import febio_warp.io.feb as feb

    read_original = feb.read_feb

    def read_feb(path, *args, **kwargs):
        model = read_original(path, *args, **kwargs)
        try:
            model._catalog_input = path
        except Exception:  # a model that takes no new attribute
            pass
        return model

    read_feb.__doc__, read_feb.__wrapped__ = read_original.__doc__, read_original
    feb.read_feb = read_feb
    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("febio_warp"):
            for name, value in list(vars(module).items()):
                if value is original:
                    setattr(module, name, run)
                elif value is read_original:
                    setattr(module, name, read_feb)

    case_run = unittest.TestCase.run

    def named(self, result=None):
        before = catalog.current
        catalog.current = (self.id(), (self.shortDescription() or "").strip())
        try:
            return case_run(self, result)
        finally:
            catalog.current = before

    unittest.TestCase.run = named


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="Other options go to tools/run_tests.py.")
    p.add_argument("--out", default="usd_catalog", help="the folder to write (default: usd_catalog)")
    p.add_argument("--per-test", type=int, default=2, metavar="N", help="the most models kept for one test")
    p.add_argument("--ascii", action="store_true", help="write .usda files")
    p.add_argument("--keep-still", action="store_true", help="also runs in which nothing moves")
    args, rest = p.parse_known_args(argv)
    if any(a == "--devices" or a.startswith("--devices=") for a in rest):
        p.error("--devices starts other processes, whose runs are not caught: use --device")
    try:
        import pxr  # noqa: F401
    except ImportError:
        sys.exit('usd_catalog: OpenUSD is not installed: run with "uv run --extra dev --with usd-core"')

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run_tests

    catalog = Catalog(os.path.abspath(args.out), args.per_test, "usda" if args.ascii else "usdc", args.keep_still)
    install(catalog)
    try:
        code = run_tests.main(rest)
    except SystemExit as stop:
        code = stop.code
    finally:
        catalog.save()
        files = len(catalog.written)
        print(f"usd_catalog: {files} files for {len(catalog.entries)} runs in {catalog.out}", file=sys.stderr)
        if catalog.failed:
            print(f"usd_catalog: {catalog.failed} runs not written (above)", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
