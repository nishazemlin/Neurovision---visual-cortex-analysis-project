"""Execute an original Colab notebook headlessly, with parameter overrides.

Only three things are changed, all mechanical:
  * cells that import google.colab / mount Drive are skipped;
  * ``project_dir`` points at the local data directory;
  * ``display`` is stubbed and matplotlib uses the Agg backend (no windows).
Parameter overrides replace the right-hand side of the FIRST top-level
assignment to that name (e.g. ``chosen_area = "VISal"``), exactly as a person
editing the parameter cell would.
"""

from __future__ import annotations

import io
import json
import re
import contextlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_cells(path: Path) -> list[str]:
    nb = json.loads(Path(path).read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def apply_overrides(cells: list[str], overrides: dict) -> list[str]:
    done = set()
    out = []
    for src in cells:
        for name, value in overrides.items():
            if name in done:
                continue
            pat = re.compile(rf"^({re.escape(name)}\s*=\s*)(.+?)(\s*#.*)?$", re.M)
            if pat.search(src):
                src = pat.sub(lambda m: m.group(1) + repr(value) + (m.group(3) or ""), src, count=1)
                done.add(name)
        out.append(src)
    missing = set(overrides) - done
    if missing:
        raise KeyError(f"no assignment found for {sorted(missing)}")
    return out


def run_notebook(path, data_dir, overrides=None, stop_after=None, skip_patterns=()) -> dict:
    cells = apply_overrides(load_cells(path), overrides or {})
    ns = {"display": lambda *a, **k: None, "__name__": "__notebook__"}
    log = io.StringIO()
    for i, src in enumerate(cells):
        if "google.colab" in src or "drive.mount" in src:
            continue
        if any(p in src for p in skip_patterns):
            continue
        src = re.sub(r"project_dir\s*=\s*Path\([^)]*\)", f"project_dir = Path({str(data_dir)!r})", src)
        with contextlib.redirect_stdout(log):
            exec(compile(src, f"{Path(path).name}[code {i}]", "exec"), ns)
        plt.close("all")
        if stop_after and stop_after in src:
            break
    ns["_stdout"] = log.getvalue()
    return ns
