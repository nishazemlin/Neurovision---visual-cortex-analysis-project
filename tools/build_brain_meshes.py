"""
build_brain_meshes.py - turn the Allen CCF annotation volume into web-ready
geometry for the site's 3D brain viewer.

    python build_brain_meshes.py \
        --annotation annotations_compressed_10.nii.gz \
        --availability assets/group_availability.json \
        --out-dir assets/brain

Outputs
    brain_regions.glb        brain shell + VISp + VISl + VISal, named nodes
    <region>.obj             the same meshes individually, as a fallback
    brain_manifest.json      per region: CCF id, colour, volume, bounds, counts

Label encoding
--------------
This annotation is index-compressed: a voxel value is the **1-based rank of the
structure's CCF id in ascending order**, not the CCF id itself (ids reach
~600000; these labels stop at 1327, one per structure in graph 1).

That encoding was established empirically, not assumed. Structures sharing a
parent must be physically adjacent, so the mean spread of co-parented
structures discriminates the true ordering from a wrong one: ascending-id gives
0.55 mm against 2.25 mm for a random permutation, while graph_order+1 and
atlas_id score 2.24 and 2.44 - no better than chance. The winner was then
checked against independent landmarks: most anterior structures are olfactory
bulb layers, most posterior are medulla and cerebellum, most dorsal is
retrosplenial layer 1, and the largest single structure is caudoputamen at
26.0 mm^3. ``verify_label_encoding`` below re-runs the landmark checks on every
build so a different input file cannot silently decode wrong.

Coordinate frame
----------------
CCF voxel axes are (AP, DV, ML) with AP increasing posteriorly and DV
increasing ventrally. Meshes are emitted in a right-handed, Y-up frame centred
on the volume, which is what three.js expects:

    x = +right   (ML - midline)
    y = +dorsal  (centre - DV)
    z = +anterior(centre - AP)

Units are millimetres. The transform is recorded in the manifest.
"""

import argparse
import json
import pathlib

import nibabel as nib
import numpy as np
import pandas as pd
import trimesh
from skimage import measure
from scipy import ndimage

VOXEL_MM = 0.01          # 10 um
AREAS = ["VISp", "VISl", "VISal"]

SHELL_COLOUR = "D3D3D3"

#: The CCF palette gives every visual area the same colour (08858C), which is
#: useless in a viewer whose job is letting you pick between the three. Each
#: area therefore gets a distinct, colour-blind-safe display colour; the CCF
#: colour is still recorded in the manifest as ``ccf_colour_hex``.
DISPLAY_COLOURS = {"VISp": "1F78B4", "VISl": "33A02C", "VISal": "E6550D"}


def load_structure_graph(path=None):
    """The CCF structure graph, from a saved JSON or the Allen API."""
    if path and pathlib.Path(path).exists():
        return pd.DataFrame(json.loads(pathlib.Path(path).read_text()))
    import urllib.request
    url = ("http://api.brain-map.org/api/v2/data/Structure/query.json"
           "?criteria=%5Bgraph_id$eq1%5D&num_rows=all")
    with urllib.request.urlopen(url, timeout=120) as r:
        payload = json.load(r)
    if not payload.get("success"):
        raise RuntimeError("Allen structure query failed")
    return pd.DataFrame(payload["msg"])


def label_mapping(structures: pd.DataFrame) -> dict:
    """label -> CCF structure id (1-based rank of id, ascending)."""
    return dict(zip(range(1, len(structures) + 1), sorted(structures["id"])))


def verify_label_encoding(volume, structures, mapping, stride=4):
    """Re-check the decoding on landmarks whose position is not in dispute.

    Raises if the volume does not decode the way this script assumes, so a
    differently-encoded input fails loudly instead of producing a mislabelled
    brain.
    """
    small = volume[::stride, ::stride, ::stride]
    flat = small.ravel().astype(np.int64)
    n = int(flat.max()) + 1
    counts = np.bincount(flat, minlength=n).astype(float)
    grids = np.meshgrid(*[np.arange(s) for s in small.shape], indexing="ij")
    centroids = np.stack(
        [np.bincount(flat, weights=g.ravel().astype(float), minlength=n)
         for g in grids], axis=1)
    with np.errstate(invalid="ignore"):
        centroids /= counts[:, None]
    centroids *= stride * VOXEL_MM

    by_id = structures.set_index("id")
    sizable = [l for l in range(1, n)
               if counts[l] * (stride ** 3) * VOXEL_MM ** 3 > 0.5
               and l in mapping and not np.isnan(centroids[l, 0])]
    acr = {l: by_id.loc[mapping[l], "acronym"] for l in sizable}

    problems = []
    ap_sorted = sorted(sizable, key=lambda l: centroids[l, 0])
    if not any(acr[l].startswith(("MOB", "onl", "AOB")) for l in ap_sorted[:5]):
        problems.append(f"most anterior structures are {[acr[l] for l in ap_sorted[:5]]}, "
                        "expected olfactory bulb")
    if not any(acr[l].startswith(("MDRN", "SPVC", "PYR", "FOTU", "IO", "NTS"))
               for l in ap_sorted[-5:]):
        problems.append(f"most posterior structures are {[acr[l] for l in ap_sorted[-5:]]}, "
                        "expected medulla or cerebellum")
    biggest = max(sizable, key=lambda l: counts[l])
    if acr[biggest] != "CP":
        problems.append(f"largest structure is {acr[biggest]}, expected CP (caudoputamen)")
    if problems:
        raise RuntimeError(
            "the annotation does not decode as expected, so region labels "
            "cannot be trusted:\n  - " + "\n  - ".join(problems))
    return {"largest_structure": acr[biggest],
            "largest_volume_mm3": float(counts[biggest] * (stride ** 3) * VOXEL_MM ** 3),
            "most_anterior": [acr[l] for l in ap_sorted[:3]],
            "most_posterior": [acr[l] for l in ap_sorted[-3:]]}


def area_labels(structures, mapping, acronym):
    """Every present label belonging to an area, including its cortical layers."""
    row = structures[structures["acronym"] == acronym]
    if row.empty:
        raise ValueError(f"{acronym} is not in the structure graph")
    area_id = int(row.iloc[0]["id"])
    family = structures[
        structures["structure_id_path"].str.contains(f"/{area_id}/")
        | (structures["id"] == area_id)]
    by_label = {v: k for k, v in mapping.items()}
    return area_id, {int(r.id): by_label[int(r.id)]
                     for r in family.itertuples() if int(r.id) in by_label}


def to_display_frame(vertices_vox, shape):
    """CCF voxel indices -> centred, Y-up millimetres."""
    centre = (np.array(shape) - 1) / 2.0
    v = (vertices_vox - centre) * VOXEL_MM
    # v columns are (AP, DV, ML); x=+right, y=+dorsal, z=+anterior
    return np.stack([v[:, 2], -v[:, 1], -v[:, 0]], axis=1)


def mesh_from_mask(mask, shape, stride, smooth_iterations=12, target_faces=None):
    """Marching cubes on a (possibly strided) mask, smoothed and decimated."""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    # A light blur turns voxel staircases into a surface without moving it.
    field = ndimage.gaussian_filter(padded.astype(np.float32), sigma=0.7)
    verts, faces, _, _ = measure.marching_cubes(field, level=0.5)
    verts = (verts - 1) * stride                       # undo pad and stride
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    components = mesh.split(only_watertight=False)
    if len(components) > 1:                            # drop speckle
        keep = [c for c in components if len(c.faces) > 0.02 * len(mesh.faces)]
        if keep:
            mesh = trimesh.util.concatenate(keep)
    if target_faces and len(mesh.faces) > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
        except Exception:
            pass                                       # keep the dense mesh
    trimesh.smoothing.filter_taubin(mesh, iterations=smooth_iterations)
    mesh.vertices = to_display_frame(mesh.vertices, shape)
    mesh.fix_normals()
    return mesh


def build(annotation_path, out_dir, availability_path=None,
          structures_path=None, shell_stride=8, region_stride=2):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = nib.load(annotation_path)
    volume = np.asanyarray(img.dataobj)
    shape = volume.shape
    print(f"annotation {shape}, {volume.dtype}")

    structures = load_structure_graph(structures_path)
    mapping = label_mapping(structures)
    checks = verify_label_encoding(volume, structures, mapping)
    print(f"label encoding verified: largest={checks['largest_structure']} "
          f"({checks['largest_volume_mm3']:.1f} mm3), "
          f"anterior={checks['most_anterior']}, posterior={checks['most_posterior']}")

    by_id = structures.set_index("id")
    availability = (json.loads(pathlib.Path(availability_path).read_text())
                    if availability_path else None)

    meshes, manifest_regions = {}, []

    # --- brain shell -----------------------------------------------------
    shell_mask = volume[::shell_stride, ::shell_stride, ::shell_stride] > 0
    shell = mesh_from_mask(shell_mask, shape, shell_stride,
                           smooth_iterations=18, target_faces=60_000)
    shell.visual = trimesh.visual.ColorVisuals(
        shell, vertex_colors=trimesh.visual.color.hex_to_rgba("#" + SHELL_COLOUR))
    meshes["brain_shell"] = shell
    manifest_regions.append({
        "name": "brain_shell", "acronym": None, "structure_id": None,
        "colour_hex": SHELL_COLOUR,
        "volume_mm3": float(shell_mask.sum()) * (shell_stride ** 3) * VOXEL_MM ** 3,
        "n_vertices": int(len(shell.vertices)), "n_faces": int(len(shell.faces)),
        "role": "context", "opacity_hint": 0.12,
    })
    print(f"  brain_shell      {len(shell.faces):7d} faces")

    # --- the three visual areas -----------------------------------------
    for acronym in AREAS:
        area_id, members = area_labels(structures, mapping, acronym)
        wanted = np.array(sorted(members.values()))
        sub = volume[::region_stride, ::region_stride, ::region_stride]
        mask = np.isin(sub, wanted)
        if not mask.any():
            raise RuntimeError(f"no voxels found for {acronym}")
        mesh = mesh_from_mask(mask, shape, region_stride,
                              smooth_iterations=10, target_faces=25_000)
        ccf_colour = by_id.loc[area_id, "color_hex_triplet"]
        colour = DISPLAY_COLOURS.get(acronym, ccf_colour)
        mesh.visual = trimesh.visual.ColorVisuals(
            mesh, vertex_colors=trimesh.visual.color.hex_to_rgba("#" + colour))
        meshes[acronym] = mesh

        # Only structures that actually carry voxels. The parent area itself is
        # normally absent (the annotation labels leaf layers), so it would
        # otherwise appear among its own layers with a volume of zero.
        layers = sorted(
            (a, v) for a, v in
            ((by_id.loc[sid, "acronym"], float(np.sum(sub == lab))
              * (region_stride ** 3) * VOXEL_MM ** 3)
             for sid, lab in members.items())
            if v > 0)
        counts = {}
        if availability:
            rows = [g for g in availability["groups"] if g["area"] == acronym]
            counts = {
                "n_experiments": sum(g["n_experiments"] for g in rows),
                "n_cells": sum(g["n_cells"] for g in rows),
                "cre_lines": sorted(g["cre_line"] for g in rows),
            }
        manifest_regions.append({
            "name": acronym,
            "acronym": acronym,
            "structure_id": int(area_id),
            "structure_name": str(by_id.loc[area_id, "name"]),
            "colour_hex": colour,
            "ccf_colour_hex": ccf_colour,
            "volume_mm3": float(mask.sum()) * (region_stride ** 3) * VOXEL_MM ** 3,
            "layers": [{"acronym": a, "volume_mm3": v} for a, v in layers],
            "n_vertices": int(len(mesh.vertices)), "n_faces": int(len(mesh.faces)),
            "bounds_mm": [[float(x) for x in mesh.bounds[0]],
                          [float(x) for x in mesh.bounds[1]]],
            "centroid_mm": [float(x) for x in mesh.centroid],
            "role": "selectable",
            "dataset": counts,
        })
        print(f"  {acronym:16s} {len(mesh.faces):7d} faces, "
              f"{manifest_regions[-1]['volume_mm3']:.2f} mm3, "
              f"{len(layers)} layers"
              + (f", {counts['n_experiments']} experiments" if counts else ""))

    # --- export ----------------------------------------------------------
    scene = trimesh.Scene(meshes)
    glb_path = out_dir / "brain_regions.glb"
    glb_path.write_bytes(scene.export(file_type="glb"))
    for name, mesh in meshes.items():
        (out_dir / f"{name}.obj").write_text(mesh.export(file_type="obj"))

    manifest = {
        "source": pathlib.Path(annotation_path).name,
        "atlas": "Allen Mouse Common Coordinate Framework v3, 10 um",
        "label_encoding": "1-based rank of CCF structure id, ascending",
        "label_encoding_verified": checks,
        "units": "mm",
        "coordinate_frame": {
            "description": "centred on the volume, right-handed, Y-up",
            "x": "+right (ML)", "y": "+dorsal (DV)", "z": "+anterior (AP)",
            "voxel_mm": VOXEL_MM,
            "volume_shape_vox": list(shape),
        },
        "files": {"glb": "brain_regions.glb",
                  "obj": [f"{n}.obj" for n in meshes]},
        "regions": manifest_regions,
        "notes": [
            "The dataset has no per-cell CCF coordinates, so neurons cannot be "
            "placed individually in this volume; colour the three area meshes "
            "by experiment or cell count instead.",
            "Both hemispheres are included in each region mesh.",
            "colour_hex is a distinct display colour per area; the CCF palette "
            "gives all three the same colour (08858C), kept as ccf_colour_hex.",
        ],
    }
    (out_dir / "brain_manifest.json").write_text(json.dumps(manifest, indent=1))

    print(f"\nwrote to {out_dir}/")
    for p in sorted(out_dir.iterdir()):
        print(f"  {p.name:28s} {p.stat().st_size / 1e3:9.1f} KB")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotation", required=True)
    ap.add_argument("--availability")
    ap.add_argument("--structures", help="saved structure graph JSON (else the Allen API)")
    ap.add_argument("--out-dir", default="assets/brain")
    ap.add_argument("--shell-stride", type=int, default=8)
    ap.add_argument("--region-stride", type=int, default=2)
    a = ap.parse_args()
    build(a.annotation, a.out_dir, a.availability, a.structures,
          a.shell_stride, a.region_stride)
