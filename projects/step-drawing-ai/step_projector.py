"""Step 1: STEP -> 2D orthographic views with hidden-line removal.

Pipeline stage 1 of STEP -> engineering drawing.

    load_step()          Read a STEP file and detect its length unit.
    project_views()      Project front / top / right / iso views.
    ProjectionResult     Typed 2D geometry, visible + hidden.

Usage:
    python step_projector.py part.step --out out_dir
    python step_projector.py part.step --out out_dir --projection third

Hidden (dashed) edges are kept for the front, top and right views.
The iso view shows visible edges only.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

from build123d import Compound, Edge, Shape, Vector, import_step
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopoDS import TopoDS
from OCP.BRepAdaptor import BRepAdaptor_Curve


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

# Smooth (tangent) edges between faces, e.g. fillet boundaries.
# Drawn solid in the visible set. Set False to omit them.
INCLUDE_TANGENT_EDGES = True

# Hidden tangent edges clutter the dashed linework, so they are off by default.
# Hidden sharp edges and hidden silhouettes (e.g. the sides of a hidden hole)
# are always included.
INCLUDE_HIDDEN_TANGENT_EDGES = False

# Views that show dashed hidden edges. Iso is intentionally absent.
VIEWS_WITH_HIDDEN = {"front", "top", "right"}

# Projected edges shorter than this (source units) are degenerate points,
# e.g. an edge running parallel to the viewing direction.
_DEGENERATE_LEN = 1e-7


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

UNIT_TO_MM = {
    "MM": 1.0,
    "CM": 10.0,
    "M": 1000.0,
    "IN": 25.4,
    "FT": 304.8,
}

UNIT_SYSTEM = {
    "MM": "SI",
    "CM": "SI",
    "M": "SI",
    "IN": "ANSI",
    "FT": "ANSI",
}


def detect_step_units(path: str | Path) -> str:
    """Return the declared length unit in a STEP file."""

    text = Path(path).read_text(errors="ignore")

    entities = re.findall(
        r"#\d+\s*=\s*\((.*?)\)\s*;",
        text,
        flags=re.S
    )

    for ent in entities:
        if "LENGTH_UNIT" not in ent:
            continue

        m = re.search(
            r"CONVERSION_BASED_UNIT\(\s*'([^']*)'",
            ent,
            flags=re.I
        )

        if m:
            name = m.group(1).strip().upper()

            if name in ("INCH", "IN"):
                return "IN"

            if name in ("FOOT", "FT"):
                return "FT"

            continue

        m = re.search(
            r"SI_UNIT\(\s*(\.\w+\.|\$)\s*,\s*\.METRE\.\s*\)",
            ent
        )

        if m:
            prefix = m.group(1)

            return {
                ".MILLI.": "MM",
                ".CENTI.": "CM",
                "$": "M",
            }.get(prefix, "MM")

    return "MM"


# ---------------------------------------------------------------------------
# Loaded model
# ---------------------------------------------------------------------------

@dataclass
class LoadedModel:
    shape: Shape
    unit: str
    unit_scale: float
    system: str
    n_solids: int
    bbox_size: tuple[float, float, float]
    volume: float
    warnings: list[str] = field(default_factory=list)

    @property
    def center(self) -> Vector:
        return self.shape.center()


def load_step(path: str | Path) -> LoadedModel:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    unit = detect_step_units(path)
    scale = UNIT_TO_MM[unit]

    raw = import_step(path)
    warnings: list[str] = []

    if raw is None or raw.is_empty:
        raise ValueError(
            f"{path.name}: STEP file contains no geometry"
        )

    solids = list(raw.solids())

    if not solids:
        raise ValueError(
            f"{path.name}: no solids found "
            "(only surfaces/curves); a closed solid is needed "
            "for hidden-line projection"
        )

    # Project only the solids. STEP files (NIST ones especially) often carry
    # free curves, surfaces or annotation geometry next to the body; projecting
    # the raw compound draws those as stray visible lines.
    shape = Compound(solids)

    # Tessellated-only STEP files (AP242 "-tg" variants) import as faces with
    # no B-rep edges. OpenCascade's HLR crashes the whole process (segfault,
    # not catchable) on these, so refuse them up front.
    if len(shape.edges()) == 0:
        raise ValueError(
            f"{path.name}: solids have no B-rep edges (tessellated "
            "geometry only); hidden-line projection needs exact B-rep "
            "geometry. Use the non-tessellated version of this file"
        )

    dropped_edges = len(raw.edges()) - len(shape.edges())
    dropped_faces = len(raw.faces()) - len(shape.faces())

    if dropped_edges > 0 or dropped_faces > 0:
        warnings.append(
            "ignored non-solid geometry in the STEP file "
            f"({max(dropped_faces, 0)} free faces, "
            f"{max(dropped_edges, 0)} free edges); "
            "only solids are projected"
        )

    if len(solids) > 1:
        warnings.append(
            f"{len(solids)} solids found; treated as one assembly "
            "(hidden lines between parts are not distinguished)"
        )

    if not shape.is_valid:
        warnings.append(
            "OpenCascade reports the shape as invalid; "
            "projection may be incomplete"
        )

    bb = shape.bounding_box()

    size = (
        bb.size.X / scale,
        bb.size.Y / scale,
        bb.size.Z / scale,
    )

    if max(size) * scale < 0.01 or max(size) * scale > 1e5:
        warnings.append(
            f"overall size {max(size):.4g} {unit} looks implausible; "
            "check the STEP file's unit declaration"
        )

    return LoadedModel(
        shape=shape,
        unit=unit,
        unit_scale=scale,
        system=UNIT_SYSTEM[unit],
        n_solids=len(solids),
        bbox_size=size,
        volume=shape.volume / scale**3,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 2D primitives
# ---------------------------------------------------------------------------

@dataclass
class Prim:
    """One 2D drawing entity in source units."""

    kind: str
    hidden: bool
    p0: tuple[float, float] | None = None
    p1: tuple[float, float] | None = None
    center: tuple[float, float] | None = None
    radius: float | None = None
    a0: float | None = None
    a1: float | None = None
    points: list[tuple[float, float]] | None = None
    closed: bool = False


@dataclass
class View:
    name: str
    direction: tuple[float, float, float]
    up: tuple[float, float, float]
    width: float
    height: float
    prims: list[Prim]
    layout_slot: tuple[int, int]
    note: str = ""

    @property
    def n_visible(self) -> int:
        return sum(not p.hidden for p in self.prims)

    @property
    def n_hidden(self) -> int:
        return sum(p.hidden for p in self.prims)


@dataclass
class ProjectionResult:
    source: str
    unit: str
    system: str
    projection: str
    bbox_size: tuple[float, float, float]
    views: dict[str, View]
    warnings: list[str]

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self), default=list))

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=1)
        )


# ---------------------------------------------------------------------------
# View definitions
# ---------------------------------------------------------------------------

_VIEW_DEFS = {
    "front": ((0, -1, 0), (0, 0, 1)),
    "top":   ((0, 0, 1), (0, 1, 0)),
    "right": ((1, 0, 0), (0, 0, 1)),
    "iso":   ((1, -1, 1), (0, 0, 1)),
}

_SLOTS = {
    "third": {
        "front": (0, 1),
        "top": (0, 0),
        "right": (1, 1),
        "iso": (1, 0),
    },
    "first": {
        "front": (1, 1),
        "top": (1, 2),
        "right": (0, 1),
        "iso": (2, 0),
    },
}


def default_projection(system: str) -> str:
    return "third" if system == "ANSI" else "first"


# ---------------------------------------------------------------------------
# Convert OpenCascade edges to 2D primitives
# ---------------------------------------------------------------------------

def _edge_to_prim(
    e: Edge,
    hidden: bool,
    scale: float,
    ox: float,
    oy: float,
) -> Prim | None:
    """Convert one projected HLR edge using native OCCT curve evaluation.

    Returns None for degenerate edges (zero projected length, such as an edge
    parallel to the viewing direction). These are expected and skipped quietly.
    Raises on genuine failures, which the caller counts and reports.
    """

    native = e.wrapped
    curve = BRepAdaptor_Curve(native)

    first = curve.FirstParameter()
    last = curve.LastParameter()

    if not math.isfinite(first) or not math.isfinite(last):
        raise ValueError("non-finite curve parameter range")

    if abs(last - first) < 1e-12:
        return None  # degenerate

    def pt(p):
        return (
            (p.X() - ox) / scale,
            (p.Y() - oy) / scale,
        )

    # Sample using the native curve evaluator.
    pts = []
    eval_errors = 0

    for i in range(129):
        t = first + (last - first) * i / 128.0

        try:
            p = curve.Value(t)
            q = pt(p)

            if (
                not pts
                or math.dist(q, pts[-1]) > 1e-9
            ):
                pts.append(q)

        except Exception:
            eval_errors += 1
            continue

    if not pts:
        # Every evaluation failed: a real problem, not a degenerate edge.
        raise ValueError(
            f"curve evaluation failed at all samples ({eval_errors})"
        )

    # Collapsed to a point in this view: degenerate, skip quietly.
    if max(math.dist(q, pts[0]) for q in pts) < _DEGENERATE_LEN:
        return None

    # Keep line entities analytic when possible.
    try:
        if e.geom_type.name == "LINE":
            return Prim(
                "line",
                hidden,
                p0=pts[0],
                p1=pts[-1],
            )
    except Exception:
        pass

    # Use polylines for other curves. This avoids fragile arc direction
    # and parameter-range handling in the HLR result.
    return Prim(
        "polyline",
        hidden,
        points=pts,
        closed=e.is_closed,
    )


# ---------------------------------------------------------------------------
# Native OpenCascade hidden-line removal
# ---------------------------------------------------------------------------

def _edge_key(edge: Edge) -> tuple:
    """Order-independent geometric key used to drop duplicate edges."""

    curve = BRepAdaptor_Curve(edge.wrapped)
    first = curve.FirstParameter()
    last = curve.LastParameter()

    def r(p):
        return (round(p.X(), 4), round(p.Y(), 4))

    a = r(curve.Value(first))
    b = r(curve.Value(last))
    m = r(curve.Value(0.5 * (first + last)))

    return (min(a, b), max(a, b), m)


def _collect_edges(native_shape, seen: set) -> tuple[list[Edge], int]:
    """Collect edges from one HLR compound, skipping ones already in `seen`.

    Returns (edges, extraction_failures).
    """

    edges: list[Edge] = []
    failures = 0

    if native_shape is None or native_shape.IsNull():
        return edges, failures

    explorer = TopExp_Explorer(native_shape, TopAbs_EDGE)

    while explorer.More():
        try:
            edge = Edge(TopoDS.Edge(explorer.Current()))
            key = _edge_key(edge)

            if key not in seen:
                seen.add(key)
                edges.append(edge)

        except Exception as exc:
            failures += 1
            print(
                f"HLR edge extraction failed: "
                f"{type(exc).__name__}: {exc}"
            )

        explorer.Next()

    return edges, failures


def _native_hlr_view(
    model: LoadedModel,
    direction,
    up,
    want_hidden: bool,
):
    """Run native OpenCascade hidden-line removal for one view.

    Returns (visible_edges, hidden_edges). Hidden edges are only collected
    when `want_hidden` is True.
    """

    d = Vector(*direction).normalized()
    u = Vector(*up).normalized()

    # Screen frame: horizontal axis = up x viewing direction.
    # (gp_Ax2 derives the vertical axis itself from N and Vx.)
    h = u.cross(d).normalized()

    axis = gp_Ax2(
        gp_Pnt(0, 0, 0),
        gp_Dir(d.X, d.Y, d.Z),
        gp_Dir(h.X, h.Y, h.Z),
    )

    algo = HLRBRep_Algo()
    algo.Add(model.shape.wrapped)
    algo.Projector(HLRAlgo_Projector(axis))
    algo.Update()
    algo.Hide()

    result = HLRBRep_HLRToShape(algo)

    # Visible: sharp edges, then (optionally) smooth/tangent edges, then
    # silhouette outlines. Dedup within the group.
    vis_groups = [("sharp", result.VCompound())]

    if INCLUDE_TANGENT_EDGES:
        vis_groups += [
            ("tangent", result.Rg1LineVCompound()),
            ("tangent-n", result.RgNLineVCompound()),
        ]

    vis_groups.append(("outline", result.OutLineVCompound()))

    hid_groups = []

    if want_hidden:
        hid_groups = [("sharp", result.HCompound())]

        if INCLUDE_HIDDEN_TANGENT_EDGES:
            hid_groups += [
                ("tangent", result.Rg1LineHCompound()),
                ("tangent-n", result.RgNLineHCompound()),
            ]

        hid_groups.append(("outline", result.OutLineHCompound()))

    def run(label, groups):
        seen: set = set()
        edges: list[Edge] = []
        counts = []
        failures = 0

        for name, native in groups:
            got, bad = _collect_edges(native, seen)
            edges += got
            failures += bad
            counts.append(f"{name} {len(got)}")

        print(
            f"HLR {label}: extracted {len(edges)} edges "
            f"({', '.join(counts)}); {failures} extraction failures"
        )

        return edges

    visible = run("visible", vis_groups)
    hidden = run("hidden", hid_groups) if want_hidden else []

    return visible, hidden


# ---------------------------------------------------------------------------
# Project one view
# ---------------------------------------------------------------------------

def project_view(
    model: LoadedModel,
    name: str,
    projection: str,
) -> View:

    direction, up = _VIEW_DEFS[name]

    # Front, top and right keep dashed hidden edges; iso does not.
    visible, hidden = _native_hlr_view(
        model,
        direction,
        up,
        want_hidden=name in VIEWS_WITH_HIDDEN,
    )

    # HLR has already performed visibility classification.
    # Do not reject edges using 3D bounding-box or length heuristics.
    edges = (
        [(e, False) for e in visible]
        + [(e, True) for e in hidden]
    )

    if not edges:
        return View(
            name,
            direction,
            up,
            0.0,
            0.0,
            [],
            _SLOTS[projection][name],
            note="no valid edges produced",
        )

    # Use all projected geometry to determine bounds.
    bounds_edges = visible + hidden

    vis_bb = Compound(bounds_edges).bounding_box()

    ox = vis_bb.min.X
    oy = vis_bb.min.Y

    prims = []
    conversion_failures = 0
    conversion_failure_examples = []

    for edge_index, (edge, hidden_flag) in enumerate(edges):
        try:
            prim = _edge_to_prim(
                edge,
                hidden_flag,
                model.unit_scale,
                ox,
                oy,
            )

            # None = degenerate edge (zero projected length): skipped quietly.
            if prim is not None:
                prims.append(prim)

        except Exception as exc:
            conversion_failures += 1
            conversion_failure_examples.append(
                f"edge {edge_index}: {type(exc).__name__}: {exc}"
            )

    w = round(
        vis_bb.size.X / model.unit_scale,
        6,
    )

    h = round(
        vis_bb.size.Y / model.unit_scale,
        6,
    )

    notes = []

    if conversion_failures:
        notes.append(
            f"skipped {conversion_failures} edge(s) during conversion"
        )

        for example in conversion_failure_examples[:8]:
            notes.append(example)

    if min(w, h) < 1e-6:
        notes.append("degenerate (zero-width) view")

    note = "; ".join(notes)

    return View(
        name,
        direction,
        up,
        w,
        h,
        prims,
        _SLOTS[projection][name],
        note,
    )


# ---------------------------------------------------------------------------
# Project all views
# ---------------------------------------------------------------------------

def project_views(
    path: str | Path,
    views=("front", "top", "right", "iso"),
    projection: str | None = None,
) -> ProjectionResult:

    model = load_step(path)

    projection = (
        projection
        or default_projection(model.system)
    )

    if projection not in _SLOTS:
        raise ValueError(
            "projection must be 'third' or 'first'"
        )

    out = {
        n: project_view(model, n, projection)
        for n in views
    }

    warnings = list(model.warnings)

    for v in out.values():
        if v.note:
            warnings.append(
                f"{v.name}: {v.note}"
            )

    return ProjectionResult(
        source=Path(path).name,
        unit=model.unit,
        system=model.system,
        projection=projection,
        bbox_size=tuple(
            round(s, 6)
            for s in model.bbox_size
        ),
        views=out,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Preview renderer
# ---------------------------------------------------------------------------

def render_preview(
    result: ProjectionResult,
    out_png: str | Path,
) -> None:
    """Render visible edges solid and hidden edges dashed."""

    import matplotlib
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Circle

    col_w: dict[int, float] = {}
    row_h: dict[int, float] = {}

    for v in result.views.values():
        c, r = v.layout_slot

        col_w[c] = max(
            col_w.get(c, 0),
            v.width,
        )

        row_h[r] = max(
            row_h.get(r, 0),
            v.height,
        )

    gap = 0.25 * max(
        max(col_w.values(), default=1),
        max(row_h.values(), default=1),
    )

    xs = {}
    ys = {}
    x = 0.0

    for c in sorted(col_w):
        xs[c] = x
        x += col_w[c] + gap

    y = 0.0

    for r in sorted(row_h):
        ys[r] = y
        y -= row_h[r] + gap

    fig, ax = plt.subplots(figsize=(10, 7))

    for v in result.views.values():
        c, r = v.layout_slot

        ox = (
            xs[c]
            + (col_w[c] - v.width) / 2
        )

        oy = (
            ys[r]
            - row_h[r]
            + (row_h[r] - v.height) / 2
        )

        ax.text(
            ox,
            oy - 0.35 * gap,
            v.name.upper(),
            fontsize=8,
            color="gray",
        )

        # Hidden first so visible lines are drawn on top.
        for p in sorted(v.prims, key=lambda item: not item.hidden):
            style = dict(
                color="#888" if p.hidden else "black",
                lw=0.7 if p.hidden else 1.2,
                ls=(0, (4, 3)) if p.hidden else "-",
            )

            if p.kind == "line":
                ax.plot(
                    [
                        ox + p.p0[0],
                        ox + p.p1[0],
                    ],
                    [
                        oy + p.p0[1],
                        oy + p.p1[1],
                    ],
                    **style,
                )

            elif p.kind == "circle":
                ax.add_patch(
                    Circle(
                        (
                            ox + p.center[0],
                            oy + p.center[1],
                        ),
                        p.radius,
                        fill=False,
                        ec=style["color"],
                        lw=style["lw"],
                        ls=style["ls"],
                    )
                )

            elif p.kind == "arc":
                ax.add_patch(
                    Arc(
                        (
                            ox + p.center[0],
                            oy + p.center[1],
                        ),
                        2 * p.radius,
                        2 * p.radius,
                        theta1=p.a0,
                        theta2=p.a1,
                        ec=style["color"],
                        lw=style["lw"],
                        ls=style["ls"],
                    )
                )

            else:
                ax.plot(
                    [
                        ox + a
                        for a, _ in p.points
                    ],
                    [
                        oy + b
                        for _, b in p.points
                    ],
                    **style,
                )

    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title(
        f"{result.source} | "
        f"{result.system} ({result.unit}) | "
        f"{result.projection}-angle projection",
        fontsize=9,
    )

    fig.savefig(
        out_png,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _summary(res: ProjectionResult) -> str:

    lines = [
        f"{res.source}: {res.system} ({res.unit}), "
        f"{res.projection}-angle, overall "
        f"{res.bbox_size[0]:.4g} x "
        f"{res.bbox_size[1]:.4g} x "
        f"{res.bbox_size[2]:.4g} {res.unit}"
    ]

    for v in res.views.values():
        lines.append(
            f"  {v.name:<6} "
            f"{v.width:.4g} x {v.height:.4g}  "
            f"visible {v.n_visible:>3}  "
            f"hidden {v.n_hidden:>3}"
            + (
                f"  [{v.note}]"
                if v.note
                else ""
            )
        )

    lines += [
        f"  WARNING: {w}"
        for w in res.warnings
    ]

    return "\n".join(lines)


def main() -> None:

    ap = argparse.ArgumentParser(
        description="STEP -> 2D hidden-line-removed views"
    )

    ap.add_argument(
        "step",
        nargs="+",
        help="STEP file(s)",
    )

    ap.add_argument(
        "--out",
        default="out",
        help="output directory",
    )

    ap.add_argument(
        "--projection",
        choices=["third", "first"],
        help="default: third-angle for inch/ANSI files, "
             "first-angle for metric",
    )

    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    for f in a.step:
        res = project_views(
            f,
            projection=a.projection,
        )

        stem = Path(f).stem

        res.save_json(
            out / f"{stem}_views.json"
        )

        render_preview(
            res,
            out / f"{stem}_views.png",
        )

        print(_summary(res))


if __name__ == "__main__":
    main()