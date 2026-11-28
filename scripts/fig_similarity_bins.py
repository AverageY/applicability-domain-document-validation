"""Figure + producer: error rate and compound mass by neighbour-similarity bin.

Replaces manuscript Table 6, and shows the two mechanisms of the section 3.6
decomposition in one display:

  (a) error-floor elevation -- at the SAME closest-neighbour similarity,
      molecules from withheld or future publications err more often than
      molecules from seen publications.
  (b) range restriction -- holding publications out moves the compound mass out
      of the high-similarity bins, where the AD discriminates, into the low ones,
      where it does not.

Panel (b) is why panel (a) understates the damage: condition B has only a
handful of compounds left in the bins where the AD works, so the gap at the top
of panel (a) rests on few molecules. Both panels carry the per-bin counts for
that reason.

Writes the bin table as a frozen artifact, so Table 6's eighteen cells have a
producer rather than living only in the manuscript.

Tier 1: reads only data/processed/panel_ad_lgbm_*.csv. No refits, no network.

Output: _local/manuscript_src/fig_similarity_bins.png, reports/fig_similarity_bins.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS  # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
LABEL = {"seen_same": "A  publications seen",
         "unseen_same": "B  publications withheld",
         "unseen_future": "C  future publications"}
SHORT = {"seen_same": "A", "unseen_same": "B", "unseen_future": "C"}
EDGES = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
BINS = ["below 0.5", "0.5–0.6", "0.6–0.7", "0.7–0.8", "0.8–0.9", "0.9–1.0"]
ERR_THRESH = 1.0

# Categorical slots 1-3 of the validated palette: the only three that clear the
# all-pairs floors. Identity is additionally carried by marker and dash pattern,
# which ACS requires and which the aqua slot's contrast relief rule also needs.
SERIES = {"seen_same": ("#2a78d6", "o", "-"),
          "unseen_same": ("#eb6834", "s", "--"),
          "unseen_future": ("#1baf7a", "^", "-.")}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"


def compute() -> dict:
    out = {}
    for c in CELLS:
        sims, errs = [], []
        for p in sorted(PROCESSED.glob(f"panel_ad_lgbm_*_{c}.csv")):
            d = pd.read_csv(p)
            sims.append(d["sim"].to_numpy()); errs.append(d["err"].to_numpy())
        s, e = np.concatenate(sims), np.concatenate(errs)
        y = e > ERR_THRESH
        idx = np.digitize(s, EDGES[1:-1], right=False)
        rows = []
        for i, lab in enumerate(BINS):
            m = idx == i
            n = int(m.sum())
            rows.append({"bin": lab, "n": n,
                         "error_rate": float(y[m].mean()) if n else None,
                         "share_of_compounds": n / len(s)})
        out[c] = {"label": LABEL[c], "n_total": int(len(s)), "bins": rows}
    # the error-floor ratio B/A and C/A per bin, which is section 3.6's claim
    ratios = {}
    for c in ("unseen_same", "unseen_future"):
        ratios[c] = []
        for i in range(len(BINS)):
            a = out["seen_same"]["bins"][i]["error_rate"]
            b = out[c]["bins"][i]["error_rate"]
            ratios[c].append(None if not a or not b else b / a)
    return {"definition": (f"closest-neighbour ECFP4 Tanimoto bin vs rate of errors "
                           f"above {ERR_THRESH:.0f} log, all 39 targets pooled by compound"),
            "err_threshold_log": ERR_THRESH, "edges": EDGES[:-1] + [1.0],
            "cells": out, "error_floor_ratio_vs_A": ratios}


def render_md(d: dict) -> str:
    L = ["# Error rate by closest-neighbour similarity (Table 6)", "",
         d["definition"] + ".", "",
         "| closest neighbour similarity | "
         + " | ".join(f"{SHORT[c]}: n | {SHORT[c]}: error" for c in CELLS) + " |",
         "|---|---|---|---|---|---|---|"]
    for i, lab in enumerate(BINS):
        cells = []
        for c in CELLS:
            r = d["cells"][c]["bins"][i]
            cells.append(f"{r['n']:,}")
            cells.append("—" if r["error_rate"] is None else f"{r['error_rate']:.3f}")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += ["", "Error-floor ratio against condition A at the same similarity:", "",
          "| bin | B / A | C / A |", "|---|---|---|"]
    for i, lab in enumerate(BINS):
        rb = d["error_floor_ratio_vs_A"]["unseen_same"][i]
        rc = d["error_floor_ratio_vs_A"]["unseen_future"][i]
        L.append(f"| {lab} | " + ("—" if rb is None else f"{rb:.2f}×") + " | "
                 + ("—" if rc is None else f"{rc:.2f}×") + " |")
    rr = [r for r in d["error_floor_ratio_vs_A"]["unseen_same"] if r]
    L += ["", f"Across bins the B/A ratio runs {min(rr):.1f}× to {max(rr):.1f}×."]
    return "\n".join(L) + "\n"


def draw(d: dict, dest: Path) -> None:
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif",
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.9, 2.9))
    x = np.arange(len(BINS))

    for c in CELLS:
        col, mk, ls = SERIES[c]
        er = [r["error_rate"] for r in d["cells"][c]["bins"]]
        axa.plot(x, er, color=col, marker=mk, linestyle=ls, linewidth=1.6,
                 markersize=4.2, markeredgecolor="white", markeredgewidth=0.5,
                 label=LABEL[c], zorder=3)
        axa.annotate(SHORT[c], xy=(x[-1] + 0.14, er[-1]), color=col, fontsize=7,
                     fontweight="bold", va="center", annotation_clip=False)
    axa.set_xticks(x); axa.set_xticklabels(BINS, fontsize=6, color=INK2, rotation=30,
                                           ha="right")
    axa.set_xlim(-0.3, len(BINS) - 0.55)
    axa.set_ylim(0, 0.47)
    axa.set_ylabel("rate of errors above 1 log", fontsize=7.5, color=INK)
    axa.yaxis.grid(True, color=GRID, linewidth=0.6); axa.set_axisbelow(True)
    for s in ("top", "right"): axa.spines[s].set_visible(False)
    for s in ("left", "bottom"): axa.spines[s].set_color(BASELINE)
    axa.tick_params(colors=MUTED, length=2.5)
    leg = axa.legend(frameon=False, fontsize=6.3, loc="lower left",
                     handlelength=2.3, borderpad=0.1, labelspacing=0.22)
    for t in leg.get_texts(): t.set_color(INK2)
    axa.set_title("(a) large errors by similarity group",
                  fontsize=7.5, color=INK, loc="left", pad=5)

    w = 0.27
    for j, c in enumerate(CELLS):
        col, _, _ = SERIES[c]
        sh = [100 * r["share_of_compounds"] for r in d["cells"][c]["bins"]]
        axb.bar(x + (j - 1) * w, sh, width=w * 0.92, color=col, zorder=3,
                linewidth=0.6, edgecolor="white", label=LABEL[c])
    axb.set_xticks(x); axb.set_xticklabels(BINS, fontsize=6, color=INK2, rotation=30,
                                           ha="right")
    axb.set_ylabel("share of test molecules (%)", fontsize=7.5, color=INK)
    axb.yaxis.grid(True, color=GRID, linewidth=0.6); axb.set_axisbelow(True)
    for s in ("top", "right"): axb.spines[s].set_visible(False)
    for s in ("left", "bottom"): axb.spines[s].set_color(BASELINE)
    axb.tick_params(colors=MUTED, length=2.5)
    axb.set_title("(b) where the test molecules fall",
                  fontsize=7.5, color=INK, loc="left", pad=5)
    nb = d["cells"]["unseen_same"]["bins"]
    axb.annotate(f"B: only {nb[4]['n'] + nb[5]['n']} molecules\nat 0.8 or higher",
                 xy=(4.5, 30), fontsize=6, color=INK2, ha="center", va="center")

    fig.tight_layout(pad=0.6, w_pad=2.0)
    for dd in (dest, REPORTS / dest.name):
        fig.savefig(dd, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def check_frozen() -> int:
    d = json.loads((REPORTS / "fig_similarity_bins.json").read_text())
    got, want = render_md(d), (REPORTS / "fig_similarity_bins.md").read_text()
    if got == want:
        print("fig_similarity_bins.md: PASS (re-render is byte-identical)")
        return 0
    import difflib
    sys.stdout.writelines(difflib.unified_diff(
        want.splitlines(True), got.splitlines(True), "frozen", "re-rendered"))
    return 1


def main() -> None:
    t0 = time.time()
    d = compute()
    for c in CELLS:
        print(f"  {SHORT[c]}: " + " ".join(
            f"{r['n']}/{r['error_rate']:.3f}" if r["error_rate"] is not None else f"{r['n']}/-"
            for r in d["cells"][c]["bins"]))
    d["elapsed_s"] = round(time.time() - t0, 1)
    (REPORTS / "fig_similarity_bins.json").write_text(json.dumps(d, indent=2))
    (REPORTS / "fig_similarity_bins.md").write_text(render_md(d))
    draw(d, ROOT / "_local" / "manuscript_src" / "fig_similarity_bins.png")
    print(f"wrote _local/manuscript_src/fig_similarity_bins.png + reports/fig_similarity_bins.json/.md "
          f"({time.time()-t0:.0f}s)")


def plot_only() -> None:
    """Redraw from the saved results. Rewrites no report."""
    draw(json.loads((REPORTS / "fig_similarity_bins.json").read_text()),
         ROOT / "_local" / "manuscript_src" / "fig_similarity_bins.png")


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check_frozen())
    if "--plot-only" in sys.argv:
        sys.exit(plot_only())
    main()
