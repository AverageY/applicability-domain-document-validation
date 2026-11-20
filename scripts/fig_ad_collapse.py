"""Figure: the AD's error-detection AUC collapses across the three conditions.

Replaces manuscript Table 1. Two panels:

  (a) Pooled AUC per condition for all three model families, equal weight per
      target, with 95% target-level bootstrap intervals. LightGBM is the primary
      model and carries the accent colour; the random forest and graph neural
      network are replication and are drawn in grey.
  (b) Per-target A->B change for the primary model, so the reader can see that
      the collapse is population-wide rather than carried by a few targets.

The AD similarity is model-independent by construction: the random forest shares
LightGBM's training rows, and the GNN's similarities were computed against the
tree models' training rows (section 2.5). Only the error labels differ between
models. This script therefore takes `sim` from the frozen panel_ad_lgbm_* files
and recomputes `err` from each model's own frozen predictions, which makes all
three rows reproducible offline -- `panel_ad_{rf,gnn}_*.csv` are not shipped.

Every number is read from reports/R12_model_rows.json, which owns the
computation; this script only draws. Run R12 first.

Tier 1: reads only reports/. No refits, no network.

Output: _local/manuscript_src/fig_ad_collapse.png
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import REPORTS  # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
XLAB = ["A\npublications\nseen", "B\npublications\nwithheld", "C\nfuture\npublications"]
MODELS = [("lgbm", "LightGBM"), ("rf", "Random forest"), ("gnn", "Graph NN")]

# Validated categorical slot 1 for the primary series; the replication models
# take neutral greys so identity never rests on colour alone (ACS requires a
# non-colour channel, supplied here by marker and dash pattern).
ACCENT = "#2a78d6"
GREY_D, GREY_L = "#52514e", "#898781"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
STYLE = {"lgbm": (ACCENT, "o", "-", 2.0, 5.0),
         "rf":   (GREY_D, "s", "--", 1.4, 3.0),
         "gnn":  (GREY_L, "^", "-.", 1.4, 3.0)}


def load() -> dict:
    """Read R12's artifact; the figure never recomputes what a producer owns."""
    p = REPORTS / "R12_model_rows.json"
    if not p.exists():
        raise SystemExit("run scripts/R12_model_rows.py first (it writes "
                         "reports/R12_model_rows.json)")
    return json.loads(p.read_text())


def draw(d: dict, dest: Path) -> None:
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif",
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})
    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(6.9, 2.9), gridspec_kw={"width_ratios": [1.0, 1.15]})
    x = np.arange(3)

    # ---- (a) pooled AUC by condition, three models -------------------------
    for key, label in MODELS:
        col, mk, ls, lw, ms = STYLE[key]
        m = np.array([d["models"][key]["cells"][c]["mean"] for c in CELLS])
        lo = np.array([d["models"][key]["cells"][c]["ci"][0] for c in CELLS])
        hi = np.array([d["models"][key]["cells"][c]["ci"][1] for c in CELLS])
        axa.errorbar(x, m, yerr=[m - lo, hi - m], color=col, marker=mk,
                     linestyle=ls, linewidth=lw, markersize=ms, capsize=2.2,
                     elinewidth=0.9, markeredgecolor="white", markeredgewidth=0.5,
                     label=label, zorder=3 if key == "lgbm" else 2)
    axa.axhline(0.5, color=BASELINE, linestyle=(0, (4, 3)), linewidth=0.8, zorder=1)
    axa.annotate("chance", xy=(2.33, 0.5), va="center", ha="left",
                 fontsize=6, color=MUTED, annotation_clip=False)
    axa.set_xticks(x); axa.set_xticklabels(XLAB, fontsize=6.5, color=INK2)
    axa.set_xlim(-0.35, 2.3); axa.set_ylim(0.44, 0.73)
    axa.set_ylabel("AD error-detection AUC", fontsize=7.5, color=INK)
    axa.yaxis.grid(True, color=GRID, linewidth=0.6); axa.set_axisbelow(True)
    for s in ("top", "right"): axa.spines[s].set_visible(False)
    for s in ("left", "bottom"): axa.spines[s].set_color(BASELINE)
    axa.tick_params(colors=MUTED, length=2.5)
    leg = axa.legend(frameon=False, fontsize=6.5, loc="lower left",
                     handlelength=2.4, borderpad=0.1, labelspacing=0.25)
    for t in leg.get_texts(): t.set_color(INK2)
    axa.set_title("(a) all three model families", fontsize=7.5, color=INK,
                  loc="left", pad=5)

    # ---- (b) per-target A->B drop about zero -------------------------------
    # Delta against a baseline: a diverging lollipop, sorted, so the reader can
    # see at once that the collapse is population-wide and not a few targets.
    p = d["paired_AB_primary"]["per_target"]
    ts = sorted(p, key=lambda t: p[t]["drop"])
    for i, t in enumerate(ts):
        dr = p[t]["drop"]
        col = ACCENT if dr > 0 else GREY_L
        axb.plot([0, dr], [i, i], color=col, linewidth=1.3, zorder=2,
                 solid_capstyle="round")
        axb.plot(dr, i, marker="o", markersize=3.2, color=col, zorder=3,
                 markeredgecolor="white", markeredgewidth=0.4)
    axb.axvline(0, color=BASELINE, linewidth=0.9, zorder=1)
    med = d["paired_AB_primary"]["median_drop"]
    axb.axvline(med, color=INK2, linestyle=(0, (3, 2)), linewidth=0.9, zorder=1)
    axb.set_yticks([]); axb.set_ylim(-2.4, len(ts) + 0.3)
    axb.set_xlabel("change in AD AUC, A → B (one row per target)",
                   fontsize=7.5, color=INK)
    axb.xaxis.grid(True, color=GRID, linewidth=0.6); axb.set_axisbelow(True)
    for s in ("top", "right", "left"): axb.spines[s].set_visible(False)
    axb.spines["bottom"].set_color(BASELINE)
    axb.tick_params(colors=MUTED, length=2.5)
    nd, n = d["paired_AB_primary"]["n_declining"], d["paired_AB_primary"]["n_targets"]
    axb.set_title(f"(b) per target ({nd} of {n} decline)",
                  fontsize=7.5, color=INK, loc="left", pad=5)
    lo, hi = min(p[t]["drop"] for t in ts), max(p[t]["drop"] for t in ts)
    axb.set_xlim(lo - 0.055, hi + 0.045)
    axb.annotate("AD gets worse →", xy=(hi + 0.038, len(ts) * 0.52),
                 fontsize=6, color=ACCENT, ha="right", va="center")
    axb.annotate("← better", xy=(lo - 0.048, len(ts) * 0.12),
                 fontsize=6, color=MUTED, ha="left", va="center")
    axb.annotate(f"median {med:+.3f}", xy=(med, -1.1), fontsize=6, color=INK2,
                 ha="center", va="top")

    fig.tight_layout(pad=0.6, w_pad=1.8)
    for dd in (dest, REPORTS / dest.name):
        fig.savefig(dd, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    d = load()
    for key, label in MODELS:
        row = " ".join(f"{d['models'][key]['cells'][c]['mean']:.3f} "
                       f"[{d['models'][key]['cells'][c]['ci'][0]:.3f},"
                       f"{d['models'][key]['cells'][c]['ci'][1]:.3f}]" for c in CELLS)
        print(f"  {label:15} {row}")
    pa = d["paired_AB_primary"]
    print(f"  paired A->B: {pa['n_declining']}/{pa['n_targets']} decline, "
          f"mean {pa['mean_drop']:+.3f}, median {pa['median_drop']:+.3f}")
    draw(d, ROOT / "_local" / "manuscript_src" / "fig_ad_collapse.png")
    print(f"wrote _local/manuscript_src/fig_ad_collapse.png ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
