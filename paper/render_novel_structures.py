#!/usr/bin/env python3
"""
Ray-traced PyMOL renders of representative newly reported peptides (manuscript Section 3.2).

PyMOL is driven as a subprocess (``pymol -cq``) rather than imported: it is installed system
wide at /usr/bin/pymol and is not importable from any of this project's conda environments, and
adding it to the web environment to draw four figures would not be a reasonable trade.

Each panel shows the AlphaFold2 model coloured by per-residue pLDDT, so the figure reports the
confidence of the prediction alongside its shape rather than presenting a model as though it
were a solved structure.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

PAPER_DIR = Path(__file__).resolve().parent
REPO_DIR = PAPER_DIR.parent
STRUCT_DIR = REPO_DIR / "data" / "sample_enriched_release" / "structures"
OUT_DIR = PAPER_DIR / "figures" / "novel_structures"
#: The Debian wrapper runs ``python -m pymol`` against whatever python is first on PATH, which
#: inside a conda environment is a python with no pymol in it. Invoke the system interpreter
#: directly so the launcher cannot pick the wrong one.
SYSTEM_PYTHON = "/usr/bin/python3"
PYMOL = shutil.which("pymol") or "/usr/bin/pymol"

#: Rendered well above the final placement size; see the figure generators for the reasoning
#: about publication dpi.
WIDTH, HEIGHT, DPI = 1600, 1400, 300

# pLDDT is written into the B-factor column by the ColabFold step, so the standard AlphaFold
# confidence palette can be applied directly from it.
PML = """
load {pdb}, pep
hide everything
bg_color white
set ray_opaque_background, 1
set antialias, 2
set ray_trace_mode, 0
set cartoon_transparency, 0.0
set cartoon_fancy_helices, 1
set specular, 0.2
set ambient, 0.18
set direct, 0.55
set ray_shadow, 0

show cartoon, pep
show sticks, pep and sidechain and not (name C+N+O)
set stick_radius, 0.13
color grey70, pep

# AlphaFold pLDDT bands, from the B-factor column.
color orange,    pep and b < 50
color yellow,    pep and b > 50 and b < 70
color skyblue,   pep and b > 70 and b < 90
color marine,    pep and b > 90

orient pep
zoom pep, 2.0
turn x, -10
ray {w}, {h}
png {png}, dpi={dpi}
"""


def render(entry_id: str, out_png: Path) -> bool:
    """:returns: Whether the render produced a file."""
    pdb = STRUCT_DIR / f"{entry_id}.pdb"
    if not pdb.exists():
        print(f"  {entry_id}: no PDB model on file")
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".pml", delete=False) as fh:
        fh.write(PML.format(pdb=pdb, png=out_png, w=WIDTH, h=HEIGHT, dpi=DPI))
        script = fh.name
    try:
        proc = subprocess.run(
            [SYSTEM_PYTHON, "-m", "pymol", "-cq", script],
            capture_output=True, text=True, timeout=600,
            # Strip the conda environment out of the child's PATH for the same reason.
            env={k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")},
        )
    finally:
        os.unlink(script)
    if not out_png.exists():
        print(f"  {entry_id}: pymol produced no image\n{proc.stderr[-400:]}")
        return False
    print(f"  {entry_id}: {out_png.name} ({out_png.stat().st_size:,} bytes)")
    return True


def main() -> int:
    picked: List[Dict[str, Any]] = json.load(
        open(PAPER_DIR.parent / "sel_novel.json", encoding="utf-8")
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for p in picked:
        if render(p["entry_id"], OUT_DIR / f"{p['entry_id']}.png"):
            ok += 1
    print(f"rendered {ok}/{len(picked)} structures into {OUT_DIR}")
    return 0 if ok == len(picked) else 1


if __name__ == "__main__":
    raise SystemExit(main())


def compose_panel() -> Path:
    """Assembles the four renders into one 2x2 figure sized for the manuscript."""
    import json as _json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from PIL import Image

    picked = _json.load(open(PAPER_DIR.parent / "sel_novel.json", encoding="utf-8"))
    # Drawn at 9.0 in for a 6.2 in placement, so nothing lands under the 4.5 pt type minimum.
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.4), dpi=400, facecolor="white")
    letters = "ABCD"
    for ax, letter, p in zip(axes.ravel(), letters, picked):
        img = Image.open(OUT_DIR / f"{p['entry_id']}.png")
        ax.imshow(img)
        ax.axis("off")
        # Identifier and length only. The measured activity and the sequence are reported in
        # the caption and in the accompanying table, where they are readable and can carry their
        # assay context; repeating them over the render crowded the structure without adding
        # anything a reader could act on.
        ax.set_title(
            f"{letter}. {p['entry_id']}  ({int(p['len'])} aa)",
            fontsize=11.5, fontweight="bold", pad=4,
        )

    handles = [
        Patch(facecolor="#1f4e9c", label="pLDDT > 90 (very high)"),
        Patch(facecolor="#87ceeb", label="70-90 (confident)"),
        Patch(facecolor="#ffff00", label="50-70 (low)"),
        Patch(facecolor="#ffa500", label="< 50 (very low)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9.5,
               frameon=True, edgecolor="#94a3b8", bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(hspace=0.28)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=3.0)
    out = PAPER_DIR / "figures" / "20_novel_peptide_structures.png"
    fig.savefig(out, dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"composed {out} ({out.stat().st_size:,} bytes)")
    return out
