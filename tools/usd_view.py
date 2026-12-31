# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A viewer for the OpenUSD files of a catalog (tools/usd_catalog.py): one
VTK window that plays the time samples of a file.

    uv run --extra dev --with usd-core tools/usd_view.py catalog
    uv run --extra dev --with usd-core tools/usd_view.py catalog/test_ring_in_tube/ElasticRing.setUpClass.usdc

With a folder, every .usd, .usda and .usdc file under it, one at a time.

    space            play or pause (it starts playing, and goes round)
    Left, Right      one state back or on
    Home, End        the first or the last state
    the slider       any time code
    n, p             the next or the previous file
    d                color by displacement or by part
    q                close

The mouse turns, moves and zooms the model as in any VTK window (r brings
the whole model back in view). OpenUSD is read with usd-core; the drawing
is that of tools/usd_catalog_videos.py.

Options: --color displacement|part, --size WxH (default 1100x800),
--seconds S (the length of one round of the run, default 4).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import usd_catalog_videos as videos

FPS = 30


def view(path, color, size, seconds, place=""):
    """Show the stage at `path` until a key ends it. Returns "next",
    "previous", "color" (the same file with the other coloring) or "quit".
    `place` is added to the title of the window ("3 of 40")."""
    import vtk
    from pxr import Usd
    from vtk.util import numpy_support as ns

    stage = Usd.Stage.Open(path)
    meshes = videos.meshes_of(stage)
    first, last = stage.GetStartTimeCode(), stage.GetEndTimeCode()
    samples = int(round(last - first)) + 1
    data = (stage.GetDefaultPrim().GetCustomData() if stage.GetDefaultPrim() else None) or {}
    times = list(data.get("times") or [])
    name = str(data.get("test") or os.path.basename(path))
    if not meshes:
        print(f"usd_view: {path}: no mesh", file=sys.stderr)
        return "next"
    codes = [first + (last - first) * k / max(samples - 1, 1) for k in range(samples)]
    window, drawn, (title, clock) = videos.scene(meshes, codes, color, size, off_screen=False)
    window.SetWindowName(f"{name} {place}".strip())
    title.SetInput(name if len(name) < 110 else "..." + name[-107:])
    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

    state = {"code": first, "playing": last > first, "answer": "quit"}

    def show(t):
        state["code"] = t = min(max(t, first), last)
        for mesh, poly, scalars in drawn:
            poly.GetPoints().SetData(ns.numpy_to_vtk(mesh["points"](t), deep=True))
            if scalars is not None:
                poly.GetPointData().SetScalars(ns.numpy_to_vtk(mesh["size"](t), deep=True))
            poly.Modified()
        if len(times) > 1 and last > first:
            at = np.interp(t, np.linspace(first, last, len(times)), times)
            clock.SetInput(f"time {at:.4g} of {times[-1]:.4g}    state {t - first:.0f} of {last - first:.0f}")
        slider.GetRepresentation().SetValue(t)
        window.Render()

    bar = vtk.vtkSliderRepresentation2D()
    bar.SetMinimumValue(first)
    bar.SetMaximumValue(max(last, first + 1e-9))
    bar.SetValue(first)
    bar.ShowSliderLabelOff()
    bar.GetPoint1Coordinate().SetCoordinateSystemToNormalizedDisplay()
    bar.GetPoint1Coordinate().SetValue(0.45, 0.045)
    bar.GetPoint2Coordinate().SetCoordinateSystemToNormalizedDisplay()
    bar.GetPoint2Coordinate().SetValue(0.86, 0.045)
    bar.SetSliderLength(0.015)
    bar.SetTubeWidth(0.004)
    bar.SetEndCapLength(0.004)
    for prop in (bar.GetTubeProperty(), bar.GetCapProperty()):
        prop.SetColor(0.6, 0.6, 0.6)
    bar.GetSliderProperty().SetColor(0.2, 0.2, 0.2)
    slider = vtk.vtkSliderWidget()
    slider.SetInteractor(interactor)
    slider.SetRepresentation(bar)
    slider.SetAnimationModeToJump()
    slider.EnabledOn()

    def slid(widget, event):
        state["playing"] = False
        show(widget.GetRepresentation().GetValue())

    def tick(*_):
        if state["playing"]:
            step = (last - first) / max(seconds * FPS, 1.0)
            show(first if state["code"] >= last else state["code"] + step)

    def key(*_):
        pressed = interactor.GetKeySym()
        if pressed == "space":
            state["playing"] = not state["playing"]
        elif pressed in ("Left", "Right"):
            state["playing"] = False
            show(round(state["code"]) + (1 if pressed == "Right" else -1))
        elif pressed in ("Home", "End"):
            state["playing"] = False
            show(first if pressed == "Home" else last)
        elif pressed in ("n", "p", "d", "q"):
            state["answer"] = {"n": "next", "p": "previous", "d": "color", "q": "quit"}[pressed]
            interactor.TerminateApp()

    slider.AddObserver("InteractionEvent", slid)
    interactor.AddObserver("KeyPressEvent", key)
    interactor.AddObserver("TimerEvent", tick)
    interactor.Initialize()
    show(first)
    interactor.CreateRepeatingTimer(1000 // FPS)
    interactor.Start()
    window.Finalize()
    interactor.TerminateApp()
    return state["answer"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("source", help="an OpenUSD file, or a folder of them")
    p.add_argument("--color", choices=("displacement", "part"), default="displacement")
    p.add_argument("--size", default="1100x800", metavar="WxH")
    p.add_argument("--seconds", type=float, default=4.0)
    args = p.parse_args(argv)
    for module, extra in (("pxr", "usd-core"), ("vtk", "vtk")):
        try:
            __import__(module)
        except ImportError:
            sys.exit(f'usd_view: {module} is not installed: run with "uv run --extra dev --with {extra}"')
    if os.path.isdir(args.source):
        files = sorted(
            os.path.join(base, name)
            for base, _, names in os.walk(args.source)
            for name in names
            if name.lower().endswith(videos.EXTENSIONS)
        )
    else:
        files = [args.source]
    if not files:
        sys.exit(f"usd_view: no OpenUSD file under {args.source}")
    size = tuple(int(v) for v in args.size.lower().split("x"))
    index, color = 0, args.color
    while True:
        place = f"({index + 1} of {len(files)})" if len(files) > 1 else ""
        answer = view(files[index], color, size, args.seconds, place)
        if answer == "quit":
            return 0
        if answer == "color":
            color = "part" if color == "displacement" else "displacement"
        else:
            index = (index + (1 if answer == "next" else -1)) % len(files)


if __name__ == "__main__":
    sys.exit(main())
