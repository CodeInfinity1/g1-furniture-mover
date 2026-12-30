"""Makes the files in assets/ from a copy of Sumo: python tools/import_sumo.py path/to/sumo

The physics stays the same. Only the 3D models get smaller: the visible parts of the robot and of the
chair keep about a tenth of their triangles, and the chair's two collision shapes keep only as many
corners as they need to stay within 3 mm. Needs trimesh, scipy and fast-simplification.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
from scipy.spatial import ConvexHull

ASSETS = Path(__file__).parent.parent / "assets"
MESHES = ASSETS / "meshes"


def simplify(mesh, faces):
    if len(mesh.faces) <= faces:
        return mesh
    points, triangles = fast_simplification.simplify(
        mesh.vertices, mesh.faces, target_count=faces, agg=4
    )
    return trimesh.Trimesh(points, triangles)


def small_hull(mesh, gap):
    """Corners of a convex hull that is nowhere more than `gap` metres inside the full one."""
    points = np.asarray(mesh.convex_hull.vertices)
    chosen = sorted({f(points[:, k]) for k in range(3) for f in (np.argmin, np.argmax)})
    while True:
        faces = ConvexHull(points[chosen], qhull_options="QJ").equations
        sticks_out = (points @ faces[:, :3].T + faces[:, 3]).max(axis=1)
        if sticks_out.max() < gap:
            return points[chosen]
        chosen.append(int(sticks_out.argmax()))


def robot(sumo):
    source = sumo / "sumo/models"
    root = ET.parse(source / "xml/g1/g1.xml").getroot()
    root.set("model", "g1")
    root.find("compiler").set("meshdir", "meshes")
    for mesh in root.find("asset").findall("mesh"):
        name, old = mesh.get("name"), mesh.get("file")
        full = trimesh.load(source / "meshes/g1" / old)
        simplify(full, max(400, len(full.faces) // 9)).export(MESHES / f"{name}.stl")
        mesh.attrib = {"name": name, "file": f"{name}.stl"}
    root.remove(root.find("sensor"))  # the planner reads what it needs from the state
    ET.indent(root)
    (ASSETS / "g1.xml").write_text(ET.tostring(root, encoding="unicode") + "\n")


def chair(sumo):
    source = sumo / "sumo/models/meshes/yellow_chair/meshes"
    visible = trimesh.load(source / "visual/visual_v2.obj", force="mesh", process=True)
    visible.merge_vertices(merge_tex=True, merge_norm=True)
    simplify(visible, 12000).export(MESHES / "chair.stl")
    lines = []
    for part in ("back", "seat"):
        shape = trimesh.load(source / f"collision/yellow_chair_{part}_v2.obj", force="mesh")
        corners = small_hull(shape, gap=0.003)
        numbers = "  ".join(" ".join(f"{x:.4f}" for x in corner) for corner in corners)
        lines.append(f'    <mesh name="chair_{part}" vertex="{numbers}"/>')
        print(f"chair {part}: {len(corners)} corners")
    text = "<mujoco>\n  <asset>\n" + "\n".join(lines) + "\n  </asset>\n</mujoco>\n"
    (ASSETS / "chair_shapes.xml").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sumo", type=Path)
    sumo = parser.parse_args().sumo
    MESHES.mkdir(parents=True, exist_ok=True)
    np.random.seed(0)
    robot(sumo)
    chair(sumo)
    size = sum(f.stat().st_size for f in MESHES.iterdir()) / 1e6
    print(f"{len(list(MESHES.iterdir()))} meshes, {size:.1f} MB")
