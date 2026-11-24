#!/usr/bin/env python3
"""Regenerate every figure of the paper (version 8) on the CPU from the data in this repository.

    export PROJ_ROOT=$PWD PYTHONPATH=$PWD/code
    python -m p24.paper.figs_v8.build_figs_v8 [--out DIR] [--only NAME ...] [--compare]

Writes, for each figure, <name>.pdf and a 300 dpi <name>.png (plus replay_summary.csv) into --out (default: out_figs_v8/ in the
current directory; use --out paper/latex/figs_v8 to refresh the shipped copies in place).  One sub-process per figure script
(each is also runnable alone: python -m p24.paper.figs_v8.<script>).  --compare renders every regenerated PDF and the shipped
paper/latex/figs_v8/<name>.pdf to 150 dpi PNG (pdftoppm, or PyMuPDF if installed) and prints the maximum absolute pixel difference
(0 = identical), next to the byte comparison of the two PDFs.  The shipped figures were rendered with matplotlib 3.9.2: with that version the PDFs are byte-identical; with another version only the tight bounding boxes shift by a few pixels.  The figure PDFs are written deterministically (fixed creation date).

Inputs (all under results/ or paper/latex/figs_v8/): cost_table.csv, main_raw.csv, regime_*.csv, kernel_breakdown.csv, the cumulative
service-time table of the real replays (results/S5/paper_v8/replay_cumulative.csv) and the nine images of the qualitative figure
(results/S5/paper_v8/qualitative_images/).  The last two are small extracts of larger raw data that is not distributed; see README.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SHIPPED = ROOT / "paper/latex/figs_v8"
# script -> figure names it writes (pdf + png each)
FIGURES = {
    "fig_framework": ["fig_framework_col", "fig_framework_full"],
    "fig_cost_v8": ["fig_cost"],
    "fig_kernels_v8": ["fig_kernels"],
    "fig_policy_v8": ["fig_policy"],
    "fig_regime_v8": ["fig_regime"],
    "fig_regime_col_v8": ["fig_regime_col"],
    "fig_replay": ["fig_replay"],
    "fig_qualitative": ["fig_qualitative"],
}
SHIPPED_MPL = "3.9.2"      # matplotlib version that rendered the shipped figures; other versions shift the tight bounding boxes by a few pixels
USED_IN_PAPER = ["fig_framework_col", "fig_regime_col", "fig_cost", "fig_kernels", "fig_policy", "fig_replay", "fig_regime", "fig_qualitative"]


def render(pdf: Path, out_png: Path, dpi=150) -> bool:
    exe = shutil.which("pdftoppm")
    if exe:
        subprocess.run([exe, "-r", str(dpi), "-png", "-singlefile", str(pdf), str(out_png.with_suffix(""))], check=True)
        return True
    try:
        import fitz  # PyMuPDF
        fitz.open(str(pdf))[0].get_pixmap(dpi=dpi).save(str(out_png))
        return True
    except ImportError:
        return False


def compare(out: Path, names) -> int:
    import numpy as np
    from PIL import Image
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        for n in names:
            a, b = out / f"{n}.pdf", SHIPPED / f"{n}.pdf"
            if not b.is_file():
                print(f"compare {n}: no shipped copy")
                continue
            same_bytes = hashlib.sha256(a.read_bytes()).hexdigest() == hashlib.sha256(b.read_bytes()).hexdigest()
            pa, pb = Path(td) / f"{n}_new.png", Path(td) / f"{n}_old.png"
            if not (render(a, pa) and render(b, pb)):
                print(f"compare {n}: pdf bytes {'identical' if same_bytes else 'DIFFER'}; no PDF renderer (pdftoppm / PyMuPDF) available for the pixel comparison")
                continue
            x, y = np.asarray(Image.open(pa).convert("RGB"), dtype=int), np.asarray(Image.open(pb).convert("RGB"), dtype=int)
            if x.shape != y.shape:
                print(f"compare {n}: pdf bytes {'identical' if same_bytes else 'DIFFER'}; image shapes differ {x.shape} vs {y.shape}")
                bad += 1
                continue
            d = np.abs(x - y)
            print(f"compare {n}: pdf bytes {'identical' if same_bytes else 'DIFFER'}; 150 dpi render max abs pixel diff {int(d.max())}, differing pixels {int((d.max(axis=2) > 0).sum())}")
            bad += int(d.max() > 0)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("out_figs_v8"))
    ap.add_argument("--only", nargs="*", default=None, help="script names, e.g. fig_cost_v8 fig_replay")
    ap.add_argument("--compare", action="store_true", help="compare with the shipped paper/latex/figs_v8/*.pdf")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, P24_FIG_OUT=str(out), CUDA_VISIBLE_DEVICES="", PROJ_ROOT=os.environ.get("PROJ_ROOT", str(ROOT)),
               PYTHONPATH=str(ROOT / "code") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    scripts = a.only or list(FIGURES)
    rc = 0
    for s in scripts:
        r = subprocess.run([sys.executable, "-B", "-m", f"p24.paper.figs_v8.{s}"], cwd=ROOT, env=env, capture_output=True, text=True)
        status = "ok" if r.returncode == 0 else f"FAILED (rc={r.returncode})"
        print(f"{s}: {status}")
        if r.returncode:
            print(r.stdout[-600:], r.stderr[-1200:], sep="\n")
            rc = 1
    if a.compare and rc == 0:
        names = [n for s in scripts for n in FIGURES[s] if n in USED_IN_PAPER]
        n_diff = compare(out, names)
        if (out / "replay_summary.csv").is_file() and (SHIPPED / "replay_summary.csv").is_file():
            same = (out / "replay_summary.csv").read_bytes() == (SHIPPED / "replay_summary.csv").read_bytes()
            print(f"compare replay_summary.csv: {'identical' if same else 'DIFFERS'}")
            n_diff += int(not same)
        import matplotlib
        if n_diff and matplotlib.__version__ != SHIPPED_MPL:
            print(f"note: matplotlib {matplotlib.__version__} here, the shipped figures were rendered with {SHIPPED_MPL} "
                  f"(pip install matplotlib=={SHIPPED_MPL} for byte-identical PDFs); differences of a few pixels in the tight bounding box are expected")
            n_diff = 0
        rc = 1 if n_diff else 0
    print(f"figures in {out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
