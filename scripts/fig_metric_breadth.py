"""Figure: every AD definition and every uncertainty score degrades together.

Replaces manuscript Table 7. Nine reliability scores, each traced across the
three conditions. The claim the table makes in 55 numbers -- that the collapse
is not an artefact of one similarity definition or one model's uncertainty
estimate -- is a shape: nine lines, all sloping down, none flat.

Nine series is past what a categorical palette can separate, so colour encodes
the three KINDS of score rather than the nine scores: the primary metric, the
five other similarity definitions, and the three model-based uncertainty scores.
That grouping is the distinction section 2.6 draws anyway.

Reads the assembled values from the same frozen artifacts as the table
(ad_metric_breadth.json for the similarity metrics, E8b_model_scores_full.json
and E8b_conformal_oof.json for the model-based scores), so the figure and
Table 7 cannot diverge.

Tier 1: reads only reports/. No refits, no network.

Output: _local/manuscript_src/fig_metric_breadth.png, reports/fig_metric_breadth.json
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

CELLS = ["A", "B", "C"]
XLAB = ["A\npublications\nseen", "B\npublications\nwithheld", "C\nfuture\npublications"]

SIM_METRICS = [("max_tanimoto_ecfp4", "Max-Tanimoto ECFP4", True),
               ("knn5_mean_ecfp4", "kNN-5 mean ECFP4", False),
               ("knn10_mean_ecfp4", "kNN-10 mean ECFP4", False),
               ("max_tanimoto_ecfp6", "Max-Tanimoto ECFP6", False),
               ("max_tanimoto_maccs", "Max-Tanimoto MACCS", False),
               ("n_neighbors_gt04", "Neighbour count > 0.4", False)]
UQ_SCORES = [("rf_tree_variance", "Random-forest tree variance"),
             ("lgb_bag_variance", "Bagged-LightGBM variance"),
             ("conformal_width_oof", "Split-conformal width (OOF)")]

PRIMARY, OTHER_SIM, MODEL_BASED = "#2a78d6", "#898781", "#eb6834"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"


def load() -> dict:
    """Same artifacts and same keys as scripts/E8_combined_report.py (Table 7)."""
    sim = json.loads((REPORTS / "ad_metric_breadth.json").read_text())
    uq = json.loads((REPORTS / "R8_table7_uq_ci.json").read_text())
    if sim["n_targets"] != 39 or uq["n_targets"] != 39:
        raise SystemExit("inputs are not the full 39-target panel")
    series = []
    for key, label, is_primary in SIM_METRICS:
        m = sim["metrics"][key]
        series.append({"key": key, "label": label,
                       "group": "primary" if is_primary else "other_similarity",
                       "values": [m["A"], m["B"], m["C"]],
                       "drop_AB": m["A"] - m["B"]})
    for key, label in UQ_SCORES:
        s = uq["scores"][key]
        series.append({"key": key, "label": label, "group": "model_based",
                       "values": [s[c]["mean"] for c in CELLS],
                       "drop_AB": s["drop_AB"]["mean"]})
    return {"definition": ("equal-weight-per-target AUC for flagging >1-log errors, "
                           "by reliability score and condition; 39 targets"),
            "sources": ["reports/ad_metric_breadth.json",
                        "reports/R8_table7_uq_ci.json"],
            "series": series}


def draw(d: dict, dest: Path) -> None:
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif",
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    x = np.arange(3)
    style = {"primary": (PRIMARY, 2.0, "-", 4.6, 5),
             "other_similarity": (OTHER_SIM, 1.1, "-", 2.8, 3),
             "model_based": (MODEL_BASED, 1.4, "--", 3.2, 4)}
    for s in d["series"]:
        col, lw, ls, ms, z = style[s["group"]]
        ax.plot(x, s["values"], color=col, linewidth=lw, linestyle=ls, marker="o",
                markersize=ms, markeredgecolor="white", markeredgewidth=0.4, zorder=z,
                alpha=1.0 if s["group"] == "primary" else 0.85)
    ax.axhline(0.5, color=BASELINE, linestyle=(0, (4, 3)), linewidth=0.8, zorder=1)
    ax.annotate("chance", xy=(0.95, 0.503), fontsize=6, color=MUTED, va="bottom",
                ha="center")
    # label the primary metric and the one outlier, not all nine
    prim = next(s for s in d["series"] if s["group"] == "primary")
    ax.annotate(prim["label"], xy=(2.06, prim["values"][2]), fontsize=6.2,
                color=PRIMARY, va="center", annotation_clip=False)
    top = max((s for s in d["series"] if s["group"] == "model_based"),
              key=lambda s: s["values"][0])
    ax.annotate(top["label"], xy=(0.07, top["values"][0]), fontsize=6.2,
                color=MODEL_BASED, va="center", ha="left")
    handles = [plt.Line2D([], [], color=PRIMARY, linewidth=2.0, marker="o",
                          markersize=4.6, label="primary metric"),
               plt.Line2D([], [], color=OTHER_SIM, linewidth=1.1, marker="o",
                          markersize=2.8, label="5 other similarity definitions"),
               plt.Line2D([], [], color=MODEL_BASED, linewidth=1.4, linestyle="--",
                          marker="o", markersize=3.2,
                          label="3 model-based uncertainty scores")]
    leg = ax.legend(handles=handles, frameon=False, fontsize=6.2, loc="lower left",
                    handlelength=2.3, borderpad=0.1, labelspacing=0.25)
    for t in leg.get_texts(): t.set_color(INK2)
    ax.set_xticks(x); ax.set_xticklabels(XLAB, fontsize=6.5, color=INK2)
    ax.set_xlim(-0.1, 2.0); ax.set_ylim(0.47, 0.75)
    ax.set_ylabel("AUC for flagging errors above 1 log", fontsize=7.5, color=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(BASELINE)
    ax.tick_params(colors=MUTED, length=2.5)
    # A descriptive title. Five similarity scores have no intervals, so the
    # title makes no claim about which scores reach chance.
    ax.set_title(f"{len(d['series'])} reliability scores in the three conditions",
                 fontsize=8, color=INK, loc="left", pad=6)
    fig.tight_layout(pad=0.6)
    for dd in (dest, REPORTS / dest.name):
        fig.savefig(dd, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    d = load()
    for s in d["series"]:
        print(f"  {s['label']:30} " + " ".join(f"{v:.3f}" for v in s["values"])
              + f"   dAB {s['drop_AB']:+.3f}")
    drops = [s["drop_AB"] for s in d["series"]]
    print(f"  all {len(drops)} drops positive: {all(x > 0 for x in drops)}  "
          f"range {min(drops):+.3f} to {max(drops):+.3f}")
    d["all_drops_positive"] = bool(all(x > 0 for x in drops))
    d["drop_AB_range"] = [min(drops), max(drops)]
    d["elapsed_s"] = round(time.time() - t0, 2)
    (REPORTS / "fig_metric_breadth.json").write_text(json.dumps(d, indent=2))
    draw(d, ROOT / "_local" / "manuscript_src" / "fig_metric_breadth.png")
    print(f"wrote _local/manuscript_src/fig_metric_breadth.png ({time.time()-t0:.0f}s)")


def plot_only() -> None:
    """Redraw from the saved results. Rewrites no report."""
    draw(load(), ROOT / "_local" / "manuscript_src" / "fig_metric_breadth.png")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        sys.exit(plot_only())
    main()
