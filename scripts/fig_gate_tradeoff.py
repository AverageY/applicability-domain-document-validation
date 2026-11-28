"""Figure + producer: the similarity gate's coverage/accuracy trade-off.

Replaces manuscript Table 9, which samples the trade-off at four cutoffs. The
trade-off is a curve, and reading it as a curve makes the point Table 9 can only
imply:

  (a) inside-domain error against the coverage that buys it, traced over the
      whole cutoff grid. Under conventional validation the curve sits low and
      flat -- a practitioner can keep almost every molecule and still be right.
      With publications held out the curve lifts and the left end runs away:
      low error is only reachable by discarding nearly everything.
  (b) the separation the gate actually provides -- outside-domain error minus
      inside-domain error -- against the cutoff. A gate that works sits well
      above zero. Under publication holdout it sits near zero until the cutoff
      is so strict that almost nothing passes.

Writes the sweep as a frozen artifact, so Table 9's twelve cells and the curve
behind them have a producer.

Tier 1: reads only data/processed/panel_ad_lgbm_*.csv. No refits, no network.

Output: _local/manuscript_src/fig_gate_tradeoff.png, reports/fig_gate_tradeoff.json / .md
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
GRID_CUTS = np.round(np.arange(0.20, 0.9001, 0.025), 3)
TABLE_CUTS = [0.35, 0.50, 0.60, 0.70]      # the four Table 9 samples
MIN_SIDE = 30                               # a side needs this many to be scored
ERR_THRESH = 1.0

SERIES = {"seen_same": ("#2a78d6", "o", "-"),
          "unseen_same": ("#eb6834", "s", "--"),
          "unseen_future": ("#1baf7a", "^", "-.")}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"


def load() -> dict:
    out = {}
    for c in CELLS:
        s, e = [], []
        for p in sorted(PROCESSED.glob(f"panel_ad_lgbm_*_{c}.csv")):
            d = pd.read_csv(p)
            s.append(d["sim"].to_numpy()); e.append(d["err"].to_numpy())
        out[c] = (np.concatenate(s), np.concatenate(e) > ERR_THRESH)
    return out


def sweep(data: dict) -> dict:
    res = {}
    for c in CELLS:
        s, y = data[c]
        rows = []
        for cut in GRID_CUTS:
            ins = s >= cut
            n_in, n_out = int(ins.sum()), int((~ins).sum())
            rows.append({"cutoff": float(cut), "coverage": float(ins.mean()),
                         "n_in": n_in, "n_out": n_out,
                         "err_in": float(y[ins].mean()) if n_in >= MIN_SIDE else None,
                         "err_out": float(y[~ins].mean()) if n_out >= MIN_SIDE else None})
        for r in rows:
            r["separation"] = (None if r["err_in"] is None or r["err_out"] is None
                               else r["err_out"] - r["err_in"])
        res[c] = {"label": LABEL[c], "n_total": int(len(s)), "sweep": rows}
    return res


def render_md(d: dict) -> str:
    L = ["# Similarity-gate coverage/accuracy trade-off (Table 9)", "",
         d["definition"] + ".", "",
         "Table 9's four sampled cutoffs:", "",
         "| cutoff | " + " | ".join(
             f"{SHORT[c]}: coverage / err in / err out" for c in CELLS) + " |",
         "|---|---|---|---|"]
    for cut in TABLE_CUTS:
        cells = []
        for c in CELLS:
            r = next(x for x in d["cells"][c]["sweep"] if abs(x["cutoff"] - cut) < 1e-9)
            cells.append(f"{100*r['coverage']:.0f}% / {r['err_in']:.3f} / {r['err_out']:.3f}")
        L.append(f"| {cut:.2f} | " + " | ".join(cells) + " |")
    L += ["", "Separation (outside-domain error minus inside-domain error) at the "
          "same cutoffs; a gate that works is well above zero:", "",
          "| cutoff | " + " | ".join(SHORT[c] for c in CELLS) + " |", "|---|---|---|---|"]
    for cut in TABLE_CUTS:
        vals = []
        for c in CELLS:
            r = next(x for x in d["cells"][c]["sweep"] if abs(x["cutoff"] - cut) < 1e-9)
            vals.append("—" if r["separation"] is None else f"{r['separation']:+.3f}")
        L.append(f"| {cut:.2f} | " + " | ".join(vals) + " |")
    return "\n".join(L) + "\n"


def draw(d: dict, dest: Path) -> None:
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif",
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.9, 2.9))

    for c in CELLS:
        col, mk, ls = SERIES[c]
        rows = [r for r in d["cells"][c]["sweep"] if r["err_in"] is not None]
        cov = [100 * r["coverage"] for r in rows]
        ei = [r["err_in"] for r in rows]
        axa.plot(cov, ei, color=col, linestyle=ls, linewidth=1.6, zorder=3,
                 label=LABEL[c])
        pts = [r for r in rows if any(abs(r["cutoff"] - t) < 1e-9 for t in TABLE_CUTS)]
        axa.plot([100 * r["coverage"] for r in pts], [r["err_in"] for r in pts],
                 linestyle="none", marker=mk, markersize=4.2, color=col,
                 markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        for r in pts:
            if c == "seen_same":
                axa.annotate(f"{r['cutoff']:.2f}", xy=(100 * r["coverage"], r["err_in"]),
                             xytext=(0, -8), textcoords="offset points", fontsize=5.5,
                             color=MUTED, ha="center")
    axa.set_xlabel("coverage: molecules inside the cutoff (%)", fontsize=7.5, color=INK)
    axa.set_ylabel("share of large errors inside", fontsize=7.5, color=INK)
    axa.set_xlim(-3, 103); axa.set_ylim(0, 0.45)
    axa.grid(True, color=GRID, linewidth=0.6); axa.set_axisbelow(True)
    for s in ("top", "right"): axa.spines[s].set_visible(False)
    for s in ("left", "bottom"): axa.spines[s].set_color(BASELINE)
    axa.tick_params(colors=MUTED, length=2.5)
    leg = axa.legend(frameon=False, fontsize=6.3, loc="upper left",
                     handlelength=2.3, borderpad=0.1, labelspacing=0.22)
    for t in leg.get_texts(): t.set_color(INK2)
    axa.set_title("(a) errors inside the cutoff", fontsize=7.5, color=INK,
                  loc="left", pad=5)
    axa.annotate("labels: cutoff", xy=(50, 0.02), fontsize=5.5, color=MUTED)

    # Separation is plotted against COVERAGE, not cutoff. Against cutoff, B and C
    # appear to separate better than A at strict cutoffs -- an artefact of an
    # inside-set of a few dozen molecules. On a coverage axis those points sit at
    # the far left where they belong, and the comparison is like for like.
    for c in CELLS:
        col, mk, ls = SERIES[c]
        rows = [r for r in d["cells"][c]["sweep"] if r["separation"] is not None]
        cov = [100 * r["coverage"] for r in rows]
        sep = [r["separation"] for r in rows]
        axb.plot(cov, sep, color=col, linestyle=ls, linewidth=1.6, zorder=3,
                 label=LABEL[c])
        pts = [r for r in rows if any(abs(r["cutoff"] - t) < 1e-9 for t in TABLE_CUTS)]
        axb.plot([100 * r["coverage"] for r in pts], [r["separation"] for r in pts],
                 linestyle="none", marker=mk, markersize=4.2, color=col,
                 markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        i = int(np.argmax(cov))
        axb.annotate(SHORT[c], xy=(cov[i] + 1.5, sep[i]), color=col, fontsize=7,
                     fontweight="bold", va="center", annotation_clip=False)
    axb.axhline(0, color=BASELINE, linewidth=0.9, zorder=1)
    axb.annotate("zero gap", xy=(3, 0.012), fontsize=5.5, color=MUTED,
                 va="bottom")
    axb.set_xlabel("coverage: molecules inside the cutoff (%)", fontsize=7.5, color=INK)
    axb.set_ylabel("share of large errors, outside minus inside",
                   fontsize=7.5, color=INK)
    axb.set_xlim(-3, 108)
    axb.grid(True, color=GRID, linewidth=0.6); axb.set_axisbelow(True)
    for s in ("top", "right"): axb.spines[s].set_visible(False)
    for s in ("left", "bottom"): axb.spines[s].set_color(BASELINE)
    axb.tick_params(colors=MUTED, length=2.5)
    axb.set_title("(b) gap, outside minus inside", fontsize=7.5, color=INK,
                  loc="left", pad=5)

    fig.tight_layout(pad=0.6, w_pad=2.0)
    for dd in (dest, REPORTS / dest.name):
        fig.savefig(dd, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def check_frozen() -> int:
    d = json.loads((REPORTS / "fig_gate_tradeoff.json").read_text())
    got, want = render_md(d), (REPORTS / "fig_gate_tradeoff.md").read_text()
    if got == want:
        print("fig_gate_tradeoff.md: PASS (re-render is byte-identical)")
        return 0
    import difflib
    sys.stdout.writelines(difflib.unified_diff(
        want.splitlines(True), got.splitlines(True), "frozen", "re-rendered"))
    return 1


def main() -> None:
    t0 = time.time()
    d = {"definition": (f"similarity cutoff sweep: coverage and the rate of errors "
                        f"above {ERR_THRESH:.0f} log inside and outside the domain, "
                        f"39 targets pooled by compound, LightGBM"),
         "grid": GRID_CUTS.tolist(), "table_cutoffs": TABLE_CUTS,
         "min_side_n": MIN_SIDE, "err_threshold_log": ERR_THRESH,
         "cells": sweep(load())}
    for cut in TABLE_CUTS:
        parts = []
        for c in CELLS:
            r = next(x for x in d["cells"][c]["sweep"] if abs(x["cutoff"] - cut) < 1e-9)
            parts.append(f"{SHORT[c]} {100*r['coverage']:.0f}%/{r['err_in']:.3f}/{r['err_out']:.3f}")
        print(f"  cut {cut:.2f}: " + "  ".join(parts))
    d["elapsed_s"] = round(time.time() - t0, 1)
    (REPORTS / "fig_gate_tradeoff.json").write_text(json.dumps(d, indent=2))
    (REPORTS / "fig_gate_tradeoff.md").write_text(render_md(d))
    draw(d, ROOT / "_local" / "manuscript_src" / "fig_gate_tradeoff.png")
    print(f"wrote _local/manuscript_src/fig_gate_tradeoff.png + reports/fig_gate_tradeoff.json/.md "
          f"({time.time()-t0:.0f}s)")


def plot_only() -> None:
    """Redraw from the saved results. Rewrites no report."""
    draw(json.loads((REPORTS / "fig_gate_tradeoff.json").read_text()),
         ROOT / "_local" / "manuscript_src" / "fig_gate_tradeoff.png")


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check_frozen())
    if "--plot-only" in sys.argv:
        sys.exit(plot_only())
    main()
