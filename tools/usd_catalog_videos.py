# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A video of each OpenUSD file of a catalog (tools/usd_catalog.py), and a
page that shows them all.

    uv run --extra dev --with usd-core --with imageio-ffmpeg tools/usd_catalog_videos.py catalog

For every .usd, .usda and .usdc file under the folder (or for the one file
named) an .mp4 beside it: the meshes of the default prim drawn off screen
with VTK, their points read at evenly spaced time codes (OpenUSD
interpolates between the states), from one fixed camera that holds the
whole motion. The color is the size of the displacement (--color part: one
color per part, as in the file). With the catalog's index.json, index.html
lists the videos by test module with what each test says of itself.

Options: --seconds S (length of a video, default 4), --fps N (default 24),
--size WxH (default 960x720), --color displacement|part, --force (make a
video that is there already again).

Any file with time-sampled mesh points can be drawn; the name, the times
and the kind of each mesh are read from the custom data the catalog writes
and are left out when they are missing.
"""

import argparse
import html
import json
import os
import sys

import numpy as np

EXTENSIONS = (".usd", ".usda", ".usdc")
VIEW = np.array([1.0, -1.3, 0.8])  # from the camera's side of the model, z up


def meshes_of(stage):
    """The meshes under the default prim (or the whole stage): for each, a
    function of the time code giving its points and one giving the size of
    their displacement (None without the primvar), its faces, its color and
    its kind."""
    from pxr import Usd, UsdGeom

    start = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    found = []
    for prim in Usd.PrimRange(start):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
        if not len(counts):
            continue
        cache = UsdGeom.XformCache()

        def points(t, mesh=mesh, prim=prim, cache=cache):
            p = np.asarray(mesh.GetPointsAttr().Get(t), dtype=float)
            cache.SetTime(t)
            m = np.asarray(cache.GetLocalToWorldTransform(prim))
            return p @ m[:3, :3] + m[3, :3]

        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displacement")

        def size(t, primvar=primvar):
            value = primvar.Get(t) if primvar and primvar.HasValue() else None
            return None if value is None else np.asarray(value, dtype=float)

        color = mesh.GetDisplayColorAttr().Get()
        found.append(
            {
                "points": points,
                "size": size,
                "counts": counts,
                "indices": indices,
                "color": tuple(color[0]) if color else (0.7, 0.7, 0.7),
                "kind": prim.GetCustomDataByKey("kind") or "faces",
                "name": prim.GetName(),
            }
        )
    return found


def scene(meshes, codes, color, window_size, off_screen=True):
    """The VTK window with one actor per mesh, the camera set to hold the
    points at every one of `codes`. Returns (window, list of (mesh, VTK
    points, scalars or None), the two text actors)."""
    import vtk
    from vtk.util import numpy_support as ns

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1 if off_screen else 0)
    window.SetMultiSamples(4)
    window.SetSize(*window_size)
    window.AddRenderer(renderer)

    low, high, largest = np.full(3, np.inf), np.full(3, -np.inf), 0.0
    for mesh in meshes:
        for t in codes:
            p = mesh["points"](t)
            low, high = np.minimum(low, p.min(axis=0)), np.maximum(high, p.max(axis=0))
            s = mesh["size"](t)
            if s is not None and len(s):
                largest = max(largest, float(s.max()))
    by_size = color == "displacement" and largest > 0.0
    table = vtk.vtkLookupTable()
    table.SetHueRange(0.62, 0.0)  # blue to red
    table.SetSaturationRange(0.75, 0.85)
    table.SetValueRange(0.9, 0.95)
    table.SetRange(0.0, largest or 1.0)
    table.Build()

    drawn = []
    for mesh in meshes:
        data = vtk.vtkPolyData()
        pts = vtk.vtkPoints()
        pts.SetData(ns.numpy_to_vtk(mesh["points"](codes[0]), deep=True))
        data.SetPoints(pts)
        cells = vtk.vtkCellArray()
        offsets = np.concatenate([[0], np.cumsum(mesh["counts"])]).astype(np.int64)
        cells.SetData(
            ns.numpy_to_vtkIdTypeArray(offsets, deep=True), ns.numpy_to_vtkIdTypeArray(mesh["indices"], deep=True)
        )
        data.SetPolys(cells)
        scalars = None
        if by_size and mesh["size"](codes[0]) is not None:
            scalars = ns.numpy_to_vtk(mesh["size"](codes[0]), deep=True)
            data.GetPointData().SetScalars(scalars)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(data)
        mapper.SetLookupTable(table)
        mapper.SetScalarRange(0.0, largest or 1.0)
        mapper.SetScalarVisibility(scalars is not None)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*mesh["color"])
        if mesh["kind"] == "faces":
            actor.GetProperty().EdgeVisibilityOn()
            actor.GetProperty().SetEdgeColor(0.25, 0.25, 0.25)
            actor.GetProperty().SetLineWidth(0.5)
        renderer.AddActor(actor)
        drawn.append((mesh, data, scalars))

    if by_size:
        bar = vtk.vtkScalarBarActor()
        bar.SetLookupTable(table)
        bar.SetTitle("displacement")
        bar.SetNumberOfLabels(3)
        bar.SetMaximumWidthInPixels(70)
        bar.SetPosition(0.9, 0.25)
        bar.SetPosition2(0.08, 0.5)
        for prop in (bar.GetTitleTextProperty(), bar.GetLabelTextProperty()):
            prop.SetColor(0.1, 0.1, 0.1)
            prop.ShadowOff()
            prop.ItalicOff()
            prop.BoldOff()
        renderer.AddViewProp(bar)

    texts = []
    for y in (0.94, 0.03):
        text = vtk.vtkTextActor()
        text.GetTextProperty().SetColor(0.1, 0.1, 0.1)
        text.GetTextProperty().SetFontSize(max(12, window_size[1] // 40))
        text.GetPositionCoordinate().SetCoordinateSystemToNormalizedDisplay()
        text.SetPosition(0.02, y)
        renderer.AddViewProp(text)
        texts.append(text)

    # The camera: along the axis a flat model has no extent in, otherwise from VIEW.
    span = np.maximum(high - low, 0.0)
    camera = renderer.GetActiveCamera()
    flat = [k for k in range(3) if span[k] <= 1e-9 * max(span.max(), 1e-300)]
    if len(flat) == 1:
        direction, up = np.eye(3)[flat[0]], np.eye(3)[(flat[0] + 2) % 3]
        if flat[0] == 1:
            direction = -direction
    else:
        direction, up = VIEW / np.linalg.norm(VIEW), np.array([0.0, 0.0, 1.0])
    center = 0.5 * (low + high)
    camera.SetFocalPoint(*center)
    camera.SetPosition(*(center + direction))
    camera.SetViewUp(*up)
    pad = 0.02 * max(float(span.max()), 1e-12)
    bounds = np.stack([low - pad, high + pad], axis=1).ravel()
    renderer.ResetCamera(bounds)
    renderer.ResetCameraClippingRange(bounds)
    return window, drawn, texts


def record(path, target, seconds, fps, size, color, poster=None):
    """The video `target` of the stage at `path`. Returns the number of
    frames written (0 for a stage with no mesh). `poster`: a .jpg of the
    last frame is written there as well."""
    import imageio_ffmpeg
    import vtk
    from pxr import Usd
    from vtk.util import numpy_support as ns

    stage = Usd.Stage.Open(path)
    meshes = meshes_of(stage)
    if not meshes:
        return 0
    first, last = stage.GetStartTimeCode(), stage.GetEndTimeCode()
    count = max(2, round(seconds * fps)) if last > first else 1
    codes = [first + (last - first) * k / max(count - 1, 1) for k in range(count)]
    data = (stage.GetDefaultPrim().GetCustomData() if stage.GetDefaultPrim() else None) or {}
    times = list(data.get("times") or [])
    window, drawn, (title, clock) = scene(meshes, codes, color, size)
    name = str(data.get("test") or os.path.splitext(os.path.basename(path))[0])
    title.SetInput(name if len(name) < 90 else "..." + name[-87:])

    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.SetInputBufferTypeToRGB()
    grab.ReadFrontBufferOff()
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    writer = imageio_ffmpeg.write_frames(target, size, fps=fps, codec="libx264", pix_fmt_out="yuv420p", quality=7)
    writer.send(None)
    hold = max(1, fps // 2)  # the last state stays for half a second
    try:
        for k, t in enumerate(codes):
            for mesh, poly, scalars in drawn:
                poly.GetPoints().SetData(ns.numpy_to_vtk(mesh["points"](t), deep=True))
                if scalars is not None:
                    poly.GetPointData().SetScalars(ns.numpy_to_vtk(mesh["size"](t), deep=True))
                poly.Modified()
            if len(times) > 1 and last > first:
                at = np.interp(t, np.linspace(first, last, len(times)), times)
                clock.SetInput(f"time {at:.4g} of {times[-1]:.4g}")
            window.Render()
            grab.Modified()
            grab.Update()
            image = grab.GetOutput()
            w, h, _ = image.GetDimensions()
            pixels = ns.vtk_to_numpy(image.GetPointData().GetScalars()).reshape(h, w, -1)[::-1, :, :3]
            frame = np.ascontiguousarray(pixels).tobytes()
            for _ in range(hold if k == len(codes) - 1 else 1):
                writer.send(frame)
        if poster is not None:
            still = vtk.vtkJPEGWriter()
            still.SetFileName(poster)
            still.SetQuality(85)
            still.SetInputConnection(grab.GetOutputPort())
            still.Write()
    finally:
        writer.close()
        window.Finalize()
    return count


def page(folder, videos):
    """index.html in `folder`: the videos (paths from the folder) under
    their test modules, with what index.json says of each."""
    about = {}
    listing = os.path.join(folder, "index.json")
    if os.path.exists(listing):
        with open(listing, encoding="utf-8") as f:
            for entry in json.load(f):
                about.setdefault(os.path.splitext(entry["file"])[0], entry)
    groups = {}
    for video in sorted(videos):
        groups.setdefault(os.path.dirname(video) or ".", []).append(video)
    out = [
        "<!doctype html><meta charset='utf-8'><title>Simulation tests</title>",
        "<style>body{font:14px system-ui,sans-serif;margin:24px;color:#222}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:16px}"
        "figure{margin:0;border:1px solid #ddd;border-radius:6px;padding:8px}video{width:100%}"
        "figcaption b{word-break:break-all}small{color:#666}h2{margin-top:32px}</style>",
        f"<h1>Simulation tests: {len(videos)} runs</h1>",
    ]
    for group, items in groups.items():
        out.append(f"<h2>{html.escape(group)} <small>({len(items)})</small></h2><div class='grid'>")
        for video in items:
            entry = about.get(os.path.splitext(video)[0].replace(os.sep, "/"), {})
            name = entry.get("test", os.path.splitext(os.path.basename(video))[0]).partition(".")[2] or video
            facts = ""
            if entry:
                elements = ", ".join(f"{n} {kind}" for kind, n in entry["elements"].items())
                facts = (
                    f"<br><small>{entry['nodes']} nodes; {elements}; {entry['states']} states to time "
                    f"{entry['times'][1]:.4g}; largest displacement {entry['largest_displacement']:.3g}</small>"
                )
            out.append(
                f"<figure><video controls loop muted preload='metadata' src='{html.escape(video.replace(os.sep, '/'))}'>"
                f"</video><figcaption><b>{html.escape(name)}</b><br>{html.escape(entry.get('about', ''))}{facts}"
                "</figcaption></figure>"
            )
        out.append("</div>")
    with open(os.path.join(folder, "index.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("source", help="a catalog folder, or one OpenUSD file")
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--size", default="960x720", metavar="WxH")
    p.add_argument("--color", choices=("displacement", "part"), default="displacement")
    p.add_argument("--force", action="store_true", help="make the videos that are there again")
    args = p.parse_args(argv)
    size = tuple(2 * (int(v) // 2) for v in args.size.lower().split("x"))  # even, as the codec wants
    for module, extra in (("pxr", "usd-core"), ("vtk", "vtk"), ("imageio_ffmpeg", "imageio-ffmpeg")):
        try:
            __import__(module)
        except ImportError:
            sys.exit(f'usd_catalog_videos: {module} is not installed: run with "uv run --extra dev --with {extra}"')

    if os.path.isfile(args.source):
        folder, files = os.path.dirname(os.path.abspath(args.source)), [os.path.abspath(args.source)]
    else:
        folder = os.path.abspath(args.source)
        files = sorted(
            os.path.join(base, name)
            for base, _, names in os.walk(folder)
            for name in names
            if name.lower().endswith(EXTENSIONS)
        )
    videos, failed = [], 0
    for n, path in enumerate(files, 1):
        target = os.path.splitext(path)[0] + ".mp4"
        relative = os.path.relpath(target, folder)
        if os.path.exists(target) and not args.force:
            videos.append(relative)
            continue
        try:
            frames = record(path, target, args.seconds, args.fps, size, args.color)
        except Exception as error:  # one file that cannot be drawn does not stop the rest
            failed += 1
            print(f"usd_catalog_videos: {relative}: {type(error).__name__}: {error}", file=sys.stderr)
            continue
        if frames:
            videos.append(relative)
        print(f"[{n}/{len(files)}] {relative}" + ("" if frames else ": no mesh"), flush=True)
    if os.path.isdir(args.source):
        page(folder, videos)
    print(f"usd_catalog_videos: {len(videos)} videos in {folder}" + (f"; {failed} failed" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
