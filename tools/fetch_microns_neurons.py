"""
fetch_microns_neurons.py - resolve saved MICrONS Neuroglancer states into real
reconstruction meshes for the site's 3D preview.

    # preferred: let the state service tell us which neurons are in each link
    CAVE_TOKEN=... python fetch_microns_neurons.py --out-dir assets/neurons

    # if you only have the ids (read off the layer in the viewer)
    python fetch_microns_neurons.py --segments 6096465278009344=864691135...,...

What this does NOT do
---------------------
It never invents a segment id and never substitutes procedural geometry. Any
source it cannot resolve is written to the manifest with ``status:
"unavailable"`` and a reason, keeping its original Neuroglancer URL so the
reconstruction can still be inspected at the source. A partially-resolved run
is reported as partial, not dressed up as success.

Access
------
The state documents are not anonymously readable: a bare GET returns 302 to
``/sticky_auth/api/v1/authorize``, which fronts a Google sign-in. Supply a CAVE
token (create one at https://global.daf-apis.com/auth/api/v1/create_token while
signed in to MICrONS) via the ``CAVE_TOKEN`` environment variable. The token is
read from the environment and is never written to any output file.

Meshes
------
MICrONS segmentation is served as graphene/precomputed volumes. Decoding those
(sharded, multi-resolution, Draco-compressed) is what ``cloud-volume`` exists
for, so this script delegates to it rather than reimplementing the format. If
``cloud-volume`` is missing, or the mesh store is unreachable, the affected
sources are marked unavailable with that reason.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import urllib.error
import urllib.request

STATE_IDS = ["6096465278009344", "4942152711274496", "6319222305587200",
             "4769543319191552", "6462566771982336", "4807832172494848"]
STATE_API = "https://global.daf-apis.com/nglstate/api/v1/"
NGL_VIEWER = "https://ngl.microns-explorer.org/#!middleauth+" + STATE_API
TOKEN_URL = "https://global.daf-apis.com/auth/api/v1/create_token"


class AccessError(RuntimeError):
    """Raised when a state or mesh cannot be reached. Never swallowed silently."""


# --------------------------------------------------------------------------
# State retrieval
# --------------------------------------------------------------------------

def fetch_state(state_id: str, token: str | None, timeout: int = 60) -> dict:
    """GET one saved Neuroglancer state. Requires a CAVE bearer token."""
    url = STATE_API + state_id
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.load(r)
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            raise AccessError(
                f"state {state_id}: redirected to {exc.headers.get('location')} - "
                "the state service is demanding an interactive sign-in, which means "
                "no usable CAVE token was supplied") from exc
        if exc.code in (401, 403):
            raise AccessError(
                f"state {state_id}: HTTP {exc.code} - the CAVE token was rejected or "
                f"lacks permission. Create a fresh one at {TOKEN_URL}") from exc
        raise AccessError(f"state {state_id}: HTTP {exc.code} {exc.reason}") from exc
    except Exception as exc:
        raise AccessError(f"state {state_id}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict):
        raise AccessError(f"state {state_id}: expected a JSON object")
    return payload


# --------------------------------------------------------------------------
# State parsing - the part that decides which neurons a link actually shows
# --------------------------------------------------------------------------

def _layers(state: dict) -> list:
    layers = state.get("layers", [])
    if isinstance(layers, dict):            # older Neuroglancer keyed layers by name
        return [{**v, "name": k} for k, v in layers.items()]
    return list(layers)


def _source_urls(layer: dict) -> list:
    """A layer source may be a string, a dict, or a list of either."""
    src = layer.get("source")
    out = []
    for item in (src if isinstance(src, list) else [src]):
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and isinstance(item.get("url"), str):
            out.append(item["url"])
    return out


def parse_segments(state: dict) -> list:
    """Segmentation layers and the segment ids each one has selected.

    Neuroglancer stores selected ids as strings and prefixes hidden ones with
    '!'. Visible and hidden are reported separately: a hidden segment is in the
    state but is not what the link displays.
    """
    found = []
    for layer in _layers(state):
        ltype = layer.get("type")
        sources = _source_urls(layer)
        # An image layer is also served as precomputed://, so the source scheme
        # alone cannot identify segmentation - trust the declared type, and fall
        # back to the scheme only when the type is missing. graphene:// is
        # always segmentation; precomputed:// is not.
        is_seg = (ltype == "segmentation") or (
            ltype is None and any(s.startswith("graphene://") for s in sources))
        if not is_seg:
            continue
        visible, hidden = [], []
        for raw in layer.get("segments") or []:
            sid = str(raw)
            (hidden if sid.startswith("!") else visible).append(sid.lstrip("!"))
        found.append({
            "layer_name": layer.get("name"),
            "layer_type": ltype,
            "sources": sources,
            "visible_segment_ids": [s for s in visible if s.isdigit()],
            "hidden_segment_ids": [s for s in hidden if s.isdigit()],
            "segment_colors": layer.get("segmentColors") or {},
        })
    return found


def parse_view(state: dict) -> dict:
    """Anatomical context: position, scale and the dimensions it is expressed in."""
    dims = state.get("dimensions") or {}
    voxel_nm = None
    try:
        # Neuroglancer dimensions look like {"x": [4e-9, "m"], ...}
        scales = [dims[a][0] for a in ("x", "y", "z") if a in dims]
        if len(scales) == 3:
            voxel_nm = [float(s) * 1e9 for s in scales]
    except Exception:
        voxel_nm = None
    return {
        "position_voxels": state.get("position"),
        "cross_section_scale": state.get("crossSectionScale"),
        "projection_scale": state.get("projectionScale"),
        "dimensions": dims or None,
        "voxel_size_nm": voxel_nm,
    }


# --------------------------------------------------------------------------
# Mesh retrieval
# --------------------------------------------------------------------------

def fetch_meshes(source_url: str, segment_ids: list, token: str | None):
    """Download reconstruction meshes via cloud-volume. Raises AccessError."""
    try:
        from cloudvolume import CloudVolume
    except ImportError as exc:
        raise AccessError(
            "cloud-volume is not installed, so graphene/precomputed meshes cannot "
            "be decoded (`pip install cloud-volume`)") from exc
    if token:
        os.environ.setdefault("CAVE_TOKEN", token)
    try:
        cv = CloudVolume(source_url, use_https=True, progress=False,
                         secrets=token if token else None)
        return cv.mesh.get([int(s) for s in segment_ids])
    except Exception as exc:
        raise AccessError(
            f"mesh retrieval from {source_url} failed: {type(exc).__name__}: {exc}"
        ) from exc


def meshes_to_glb(meshes: dict, out_path: pathlib.Path, voxel_size_nm=None) -> dict:
    """Write one GLB per source, in millimetres, Y-up - matching the brain meshes."""
    import numpy as np
    import trimesh

    scene, stats = {}, []
    for seg_id, mesh in meshes.items():
        verts = np.asarray(mesh.vertices, dtype=float)
        # cloud-volume returns nanometres; the site works in millimetres.
        verts = verts / 1e6
        verts = np.stack([verts[:, 0], -verts[:, 1], -verts[:, 2]], axis=1)
        tm = trimesh.Trimesh(vertices=verts, faces=np.asarray(mesh.faces), process=False)
        scene[str(seg_id)] = tm
        stats.append({"segment_id": str(seg_id),
                      "n_vertices": int(len(tm.vertices)),
                      "n_faces": int(len(tm.faces)),
                      "bounds_mm": [[float(x) for x in tm.bounds[0]],
                                    [float(x) for x in tm.bounds[1]]]})
    if not scene:
        raise AccessError("no meshes were returned")
    out_path.write_bytes(trimesh.Scene(scene).export(file_type="glb"))
    return {"file": out_path.name, "units": "mm", "up_axis": "Y",
            "segments": stats,
            "source_units": "nm", "source_voxel_size_nm": voxel_size_nm}


# --------------------------------------------------------------------------

def load_local_state(state_dir, state_id):
    """Read a state JSON saved on a machine that can authenticate.

    Produced by caveclient:
        c.state.save_state_json_local(c.state.get_state_json(sid), f"state_{sid}.json")
    Accepts either ``state_<id>.json`` or ``<id>.json``.
    """
    d = pathlib.Path(state_dir)
    for name in (f"state_{state_id}.json", f"{state_id}.json"):
        p = d / name
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError as exc:
                raise AccessError(f"{p.name}: not valid JSON ({exc})") from exc
    raise AccessError(
        f"no saved state for {state_id} in {d} "
        f"(looked for state_{state_id}.json and {state_id}.json)")


def resolve(out_dir, token=None, segment_overrides=None, skip_meshes=False,
            state_dir=None):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    segment_overrides = segment_overrides or {}

    sources, resolved = [], 0
    for i, sid in enumerate(STATE_IDS, start=1):
        entry = {
            "index": i,
            "label": f"Neuron Source {i}",
            "state_id": sid,
            "state_api_url": STATE_API + sid,
            "neuroglancer_url": NGL_VIEWER + sid,
            "status": "unavailable",
            "status_reason": None,
            "segment_ids": None,
            "segmentation_source": None,
            "mesh": None,
            "coordinates": None,
            "voxel_size_nm": None,
            "provenance": None,
        }
        try:
            if sid in segment_overrides:
                seg_ids = segment_overrides[sid]["segment_ids"]
                source_url = segment_overrides[sid].get("source")
                entry["provenance"] = {"segment_ids_from": "supplied by hand",
                                       "state_read": False}
                if not source_url:
                    raise AccessError(
                        "segment ids were supplied but not the segmentation source; "
                        "meshes cannot be located without it")
                view = {}
            else:
                state = (load_local_state(state_dir, sid) if state_dir
                         else fetch_state(sid, token))
                layers = parse_segments(state)
                if not layers:
                    raise AccessError("state contains no segmentation layer")
                chosen = max(layers, key=lambda l: len(l["visible_segment_ids"]))
                seg_ids = chosen["visible_segment_ids"]
                if not seg_ids:
                    raise AccessError(
                        "segmentation layer has no visible selected segments "
                        f"(hidden: {len(chosen['hidden_segment_ids'])})")
                source_url = next((s for s in chosen["sources"]
                                   if s.startswith(("graphene://", "precomputed://"))),
                                  chosen["sources"][0] if chosen["sources"] else None)
                view = parse_view(state)
                entry["coordinates"] = view
                entry["voxel_size_nm"] = view.get("voxel_size_nm")
                entry["provenance"] = {
                    "segment_ids_from": "saved Neuroglancer state",
                    "state_read": True,
                    "state_source": ("local file" if state_dir else "state service"),
                    "layer_name": chosen["layer_name"],
                    "all_segmentation_layers": [l["layer_name"] for l in layers],
                    "hidden_segment_ids": chosen["hidden_segment_ids"],
                }
            entry["segment_ids"] = seg_ids
            entry["segmentation_source"] = source_url

            if skip_meshes:
                raise AccessError("mesh download skipped (--skip-meshes)")
            meshes = fetch_meshes(source_url, seg_ids, token)
            entry["mesh"] = meshes_to_glb(
                meshes, out_dir / f"source_{i}_state_{sid}.glb",
                entry.get("voxel_size_nm"))
            entry["status"] = "ok"
            resolved += 1
        except AccessError as exc:
            entry["status"] = "unavailable"
            entry["status_reason"] = str(exc)
        sources.append(entry)
        print(f"  source {i} [{entry['status']:11s}] "
              f"{entry['status_reason'] or str(entry['segment_ids'])}")

    manifest = {
        "schema": "microns-neuron-sources/1",
        "generated": datetime.datetime.now(datetime.timezone.utc)
                     .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {"name": "MICrONS minnie65",
                    "portal": "https://www.microns-explorer.org/"},
        "access_status": {
            "resolved": resolved == len(STATE_IDS),
            "n_resolved": resolved,
            "n_total": len(STATE_IDS),
            "token_supplied": bool(token),
        },
        "sources": sources,
    }
    (out_dir / "neurons_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"\n{resolved}/{len(STATE_IDS)} sources resolved -> "
          f"{out_dir / 'neurons_manifest.json'}")
    if resolved < len(STATE_IDS):
        print("Unresolved sources keep status 'unavailable' and their original "
              "Neuroglancer link. No placeholder geometry was written.")
    return manifest


def _parse_overrides(text):
    out = {}
    for chunk in (text or "").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        state_id, _, rest = chunk.partition("=")
        ids = [s for s in rest.split(",") if s.strip().isdigit()]
        if not ids:
            raise SystemExit(f"no numeric segment ids in {chunk!r}")
        out[state_id.strip()] = {"segment_ids": ids}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="assets/neurons")
    ap.add_argument("--segments", help="STATE_ID=segid,segid;STATE_ID=segid")
    ap.add_argument("--source", help="segmentation source for --segments entries")
    ap.add_argument("--state-dir",
                    help="directory of state JSONs saved elsewhere with caveclient "
                         "(state_<id>.json); skips the authenticated fetch entirely")
    ap.add_argument("--skip-meshes", action="store_true",
                    help="resolve ids only, do not download meshes")
    a = ap.parse_args()
    overrides = _parse_overrides(a.segments)
    for v in overrides.values():
        v["source"] = a.source
    token = os.environ.get("CAVE_TOKEN") or os.environ.get("MICRONS_TOKEN")
    if not token and not overrides and not a.state_dir:
        print("No CAVE_TOKEN in the environment: state documents will not be "
              f"readable. Create a token at {TOKEN_URL}\n")
    resolve(a.out_dir, token, overrides, a.skip_meshes, a.state_dir)
