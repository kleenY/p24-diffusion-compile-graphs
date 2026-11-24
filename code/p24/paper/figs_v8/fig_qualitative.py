"""Fig. (v8) qualitative outputs: Eager | Compile+capture | AOT | amplified |CG - E| | amplified |AOT - E| (extra) for three GenEval prompts.  CPU only, read-only.

    python -B code/p24/paper/figs_v8/fig_qualitative.py   -> paper/latex/figs_v8/fig_qualitative.{pdf,png}, qualitative_metrics.csv,
                                                              qualitative_metrics_population.csv

Images (512x512, fp16, 4 LCM steps, guidance 1.0, one request per image):  Eager = results/S4/geneval/images/E0,
Compile+capture = .../S4/geneval/images/C1G1, AOT = results/S4X/x4/images/AOT;  CFG pairs (guidance 1.5): x4/images/E0CFG, C1G1CFG
(metrics only).

Pairing check (asserted before anything is plotted): in all five folders the manifest seed of every (prompt_idx, sample_idx) equals
202612020000 + 100*prompt_idx + sample_idx (the seed rule in meta.json 'seed_rule'), and metadata.jsonl of every prompt folder equals
line prompt_idx of data/geneval/src/prompts/evaluation_metadata.jsonl -> same prompt id and sample index = same prompt and same seed.

Prompt selection (deterministic; one per GenEval task type single_object, colors, two_object): among images that the official GenEval
detector judges correct in all three arms (E, CG, AOT) and whose PSNR(E, CG) lies within +-1 dB of the median PSNR(E, CG) of that task
type (all 4 samples of all prompts of the type), take the one with the highest minimum detector confidence (over arms and required
classes) = clearest content; ties -> smaller (prompt_idx, sample_idx).  Typical rather than best/worst agreement, recognisable content.
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import style_v8 as sv
from PIL import Image

ROOT, FIG = sv.ROOT, sv.FIG_DIR
R = ROOT / "results"
DIRS = {"E0": R / "S4/geneval/images/E0", "C1G1": R / "S4/geneval/images/C1G1", "AOT": R / "S4X/x4/images/AOT",
        "E0CFG": R / "S4X/x4/images/E0CFG", "C1G1CFG": R / "S4X/x4/images/C1G1CFG"}
RESULTS = {"E0": R / "S4/geneval/results/E0.jsonl", "C1G1": R / "S4/geneval/results/C1G1.jsonl", "AOT": R / "S4X/x4/results/AOT.jsonl"}
SRC_META = ROOT / "data/geneval/src/prompts/evaluation_metadata.jsonl"
PAIRS = [("E0", "C1G1", "E vs CG"), ("E0", "AOT", "E vs AOT"), ("C1G1", "AOT", "CG vs AOT"), ("E0CFG", "C1G1CFG", "E vs CG (CFG 1.5)")]
TAGS = ["single_object", "colors", "two_object"]
AMP = 32                                   # amplification of |CG - E| (mean over RGB, 8-bit levels); colour scale saturates at 255/AMP
LPIPS_PY = sys.executable
HELPER = Path(__file__).with_name("_lpips_cpu.py")
SEED0 = 202612020000
FIG_METRICS = ROOT / "paper/latex/figs_v8/qualitative_metrics.csv"      # shipped copy of the metrics of the shown images

CACHE = ROOT / "results/S5/paper_v8/qualitative_images"      # the 9 shown images (3 prompts x E0 / C1G1 / AOT), copied unchanged
CACHE_MODE = not all(d.is_dir() for d in DIRS.values())      # the full GenEval image folders (2212 images x 5) are not distributed


def png(group, pi, si):
    if CACHE_MODE:
        return CACHE / f"{group}_{pi:05d}_{si:02d}.png"
    return DIRS[group] / f"{pi:05d}/samples/{si:05d}.png"


def read(group, pi, si):
    return np.asarray(Image.open(png(group, pi, si)).convert("RGB"), dtype=np.int16)


def pair_metrics(a, b):
    d = np.abs(a - b)
    mse = float((d.astype(np.float64) ** 2).mean())
    return dict(max_abs_diff=int(d.max()), mean_abs_diff=float(d.mean()),
                psnr_db=float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else float("inf"),
                identical_pixel_frac=float((d.max(axis=2) == 0).mean()), identical_value_frac=float((d == 0).mean()))


def verify_pairing():
    src = [json.loads(l) for l in open(SRC_META)]
    assert len(src) == 553
    for g, d in DIRS.items():
        man = list(csv.DictReader(open(d / "manifest.csv")))
        assert len(man) == 2212, (g, len(man))
        for r in man:
            assert int(r["seed"]) == SEED0 + 100 * int(r["prompt_idx"]) + int(r["sample_idx"]), (g, r)
        for pi in range(553):
            assert json.loads(open(d / f"{pi:05d}/metadata.jsonl").readline()) == src[pi], (g, pi)
    return src


def detector_info():
    info = {}
    for g, f in RESULTS.items():
        for l in open(f):
            o = json.loads(l)
            m = re.search(r"images/" + g + r"/(\d+)/samples/(\d+)\.png", o["filename"])
            md, det = json.loads(o["metadata"]), json.loads(o["details"])
            conf = min(max([x[4] for x in det.get(i["class"], [])] or [0.0]) for i in md["include"])
            info[(g, int(m[1]), int(m[2]))] = dict(correct=bool(o["correct"]), conf=conf, tag=o["tag"], prompt=o["prompt"])
    return info


def population(pairs):
    """metrics for all 2212 (prompt, sample) of the requested pairs; returns {(pi, si): {pair_label: metrics}}"""
    out = {}
    for pi in range(553):
        for si in range(4):
            imgs = {}
            row = {}
            for a, b, lab in pairs:
                for g in (a, b):
                    if g not in imgs:
                        imgs[g] = read(g, pi, si)
                row[lab] = pair_metrics(imgs[a], imgs[b])
            out[(pi, si)] = row
    return out


def select(pop, info):
    chosen = []
    for tag in TAGS:
        keys = [k for k in pop if info[("E0", *k)]["tag"] == tag]
        med = float(np.median([pop[k]["E vs CG"]["psnr_db"] for k in keys]))
        cand = [k for k in keys if all(info[(g, *k)]["correct"] for g in RESULTS) and abs(pop[k]["E vs CG"]["psnr_db"] - med) <= 1.0]
        cand.sort(key=lambda k: (-min(info[(g, *k)]["conf"] for g in RESULTS), k))
        chosen.append((tag, cand[0], med, len(cand)))
    return chosen


def lpips_values(pairs_paths):
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TORCH_HOME=os.environ.get("TORCH_HOME", str(Path.home() / ".cache" / "torch")))
        r = subprocess.run([LPIPS_PY, "-B", str(HELPER)], input=json.dumps([[str(a), str(b)] for a, b in pairs_paths]),
                           capture_output=True, text=True, env=env, timeout=600)
        if r.returncode != 0:
            sys.stderr.write(f"LPIPS skipped (rc={r.returncode}): {r.stderr[-300:]}\n")
            return [None] * len(pairs_paths)
        return json.loads(r.stdout)
    except Exception as e:                                           # noqa: BLE001
        sys.stderr.write(f"LPIPS skipped: {e}\n")
        return [None] * len(pairs_paths)


def cached_inputs():
    """chosen items / prompts from the shipped metrics csv; PSNR and max-difference are recomputed from the 9 images"""
    rows = list(csv.DictReader(open(FIG_METRICS)))
    chosen, info, pop = [], {}, {}
    for r in (r for r in rows if r["pair"] == "E vs CG"):
        pi, si = int(r["prompt_idx"]), int(r["sample_idx"])
        chosen.append((r["tag"], (pi, si), float("nan"), 0))
        info[("E0", pi, si)] = dict(prompt=r["prompt"])
        e, cg, ao = read("E0", pi, si), read("C1G1", pi, si), read("AOT", pi, si)
        pop[(pi, si)] = {"E vs CG": pair_metrics(e, cg), "E vs AOT": pair_metrics(e, ao)}
    return chosen, pop, info, rows


def main():
    if CACHE_MODE:
        chosen, pop, info, rows = cached_inputs()
    else:
        verify_pairing()
        info = detector_info()
        pop = population(PAIRS)
        chosen = select(pop, info)

        # ---- metrics csv (shown images) and population summary
        rows = []
        for r, (tag, (pi, si), med, ncand) in enumerate(chosen, 1):
            for a, b, lab in PAIRS:
                m = pop[(pi, si)][lab]
                rows.append(dict(figure_row=r, tag=tag, prompt_idx=pi, sample_idx=si, seed=SEED0 + 100 * pi + si,
                                 prompt=info[("E0", pi, si)]["prompt"], pair=lab, reference=a, test=b, **m))
        lp = lpips_values([(png(r["reference"], r["prompt_idx"], r["sample_idx"]), png(r["test"], r["prompt_idx"], r["sample_idx"])) for r in rows])
        for r, v in zip(rows, lp):
            r["lpips_alex"] = "" if v is None else round(v, 6)
        for r in rows:
            r["mean_abs_diff"] = round(r["mean_abs_diff"], 4)
            r["psnr_db"] = round(r["psnr_db"], 2)
            r["identical_pixel_frac"] = round(r["identical_pixel_frac"], 4)
            r["identical_value_frac"] = round(r["identical_value_frac"], 4)
        FIG.mkdir(parents=True, exist_ok=True)
        with open(FIG / "qualitative_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        prow = []
        for a, b, lab in PAIRS:
            for key in ("max_abs_diff", "mean_abs_diff", "psnr_db", "identical_pixel_frac"):
                v = np.array([pop[k][lab][key] for k in pop], dtype=float)
                prow.append(dict(pair=lab, metric=key, n_pairs=len(v), median=round(float(np.median(v)), 4),
                                 q25=round(float(np.percentile(v, 25)), 4), q75=round(float(np.percentile(v, 75)), 4),
                                 min=round(float(v.min()), 4), max=round(float(v.max()), 4), mean=round(float(v.mean()), 4)))
        with open(FIG / "qualitative_metrics_population.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(prow[0].keys()))
            w.writeheader()
            w.writerows(prow)

    # ---- figure (full text width, 3 rows)
    plt = sv.mpl(7.5)
    from matplotlib import cm
    from matplotlib.colors import Normalize
    cell, gap, head = 0.86, 0.03, 0.26
    left_w, cb_w = 1.12, 0.05
    right_w, rx_gap = 1.02, 0.33
    W = left_w + 5 * cell + 4 * gap + 0.07 + cb_w + rx_gap + right_w
    H = head + 3 * cell + 2 * gap
    fig = plt.figure(figsize=(W, H))
    x0 = left_w

    def ax_at(x, y, w, h):
        a = fig.add_axes([x / W, y / H, w / W, h / H])
        a.set_xticks([]), a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.4), s.set_color(sv.INK2)
        return a

    heads = ["Eager (E)", "Compile + capture\n(CG)", "AOT", f"|CG $-$ E|, $\\times${AMP}", f"|AOT $-$ E|, $\\times${AMP}"]
    for c in range(5):
        fig.text((x0 + c * (cell + gap) + cell / 2) / W, (H - 0.02) / H, heads[c], ha="center", va="top", fontsize=7, linespacing=1.0)
    fig.text((x0 + 5 * (cell + gap) - gap + 0.07 + cb_w + rx_gap) / W, (H - 0.02) / H, "PSNR (dB), max $|\\Delta|$\nvs. Eager (8-bit levels)", ha="left", va="top",
             fontsize=7, linespacing=1.0)
    norm = Normalize(0, 255.0 / AMP)
    for r, (tag, (pi, si), med, ncand) in enumerate(chosen):
        y = H - head - (r + 1) * cell - r * gap
        e, cg, ao = read("E0", pi, si), read("C1G1", pi, si), read("AOT", pi, si)
        diff, diff_a = np.abs(e - cg).mean(axis=2), np.abs(e - ao).mean(axis=2)
        for c, im in enumerate([e, cg, ao]):
            a = ax_at(x0 + c * (cell + gap), y, cell, cell)
            a.imshow(im.astype(np.uint8), interpolation="antialiased")
        for c, dd in ((3, diff), (4, diff_a)):
            a = ax_at(x0 + c * (cell + gap), y, cell, cell)
            a.imshow(dd, cmap="magma", norm=norm, interpolation="nearest")
        prompt = info[("E0", pi, si)]["prompt"]
        yc = (y + cell / 2) / H
        fig.text((left_w - 0.08) / W, yc + 0.016, f"“{prompt}”", ha="right", va="center", fontsize=6.5, style="italic", wrap=False)
        fig.text((left_w - 0.08) / W, yc - 0.020, f"GenEval prompt {pi}, sample {si}", ha="right", va="center", fontsize=6, color=sv.INK2)
        m1, m2 = pop[(pi, si)]["E vs CG"], pop[(pi, si)]["E vs AOT"]
        fig.text((x0 + 5 * (cell + gap) - gap + 0.07 + cb_w + rx_gap) / W, yc,
                 f"CG:  {m1['psnr_db']:.1f} dB, {m1['max_abs_diff']}\nAOT: {m2['psnr_db']:.1f} dB, {m2['max_abs_diff']}",
                 ha="left", va="center", fontsize=6.8, linespacing=1.35)
    # colour bar for the difference column (same scale in all rows)
    cax = ax_at(x0 + 5 * (cell + gap) - gap + 0.07, H - head - 3 * cell - 2 * gap, cb_w, 3 * cell + 2 * gap)
    cax.imshow(np.linspace(1, 0, 256)[:, None], cmap="magma", aspect="auto", extent=[0, 1, 0, 255.0 / AMP])
    cax.yaxis.tick_right()
    cax.set_yticks([0, 2, 4, 6, 8])
    cax.tick_params(axis="y", labelsize=6, length=1.8, width=0.4, pad=1.2)
    cax.set_ylabel("mean over RGB of |difference| (8-bit levels)", fontsize=6, labelpad=2)
    cax.yaxis.set_label_position("right")
    # the label and the right-hand text are positioned in figure coordinates; keep the label left of the text column
    sv.save(fig, "fig_qualitative")
    for r in rows:
        print(r["figure_row"], r["tag"], r["prompt_idx"], r["sample_idx"], r["prompt"], r["pair"], r["max_abs_diff"], r["mean_abs_diff"],
              r["psnr_db"], r["identical_pixel_frac"], r["lpips_alex"])
    for tag, k, med, n in chosen:
        print("selected", tag, k, "median PSNR", round(med, 2), "candidates", n)


if __name__ == "__main__":
    main()
