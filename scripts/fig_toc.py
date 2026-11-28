#!/usr/bin/env python
"""TOC graphic for JCIM (8.16 x 4.88 cm at 600 dpi).

Concept: lead with the OTHER-paper column — the part that is not true by
construction. Standard validation: 55% of test molecules have an own-publication
close neighbour, 9% an other-publication one. Unseen/future papers: 8% / 3%
have any close neighbour. All are means over targets. Writes one file,
_local/manuscript_src/toc_graphic.png. Minimal text, nothing overlapping the bars.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORTS = Path(__file__).resolve().parents[1] / "reports"
ROOT = Path(__file__).resolve().parents[1]
W_CM, H_CM = 8.16, 4.88
C_BLUE, C_ORANGE = "#3B6FB6", "#E08A3C"

fig, ax = plt.subplots(figsize=(W_CM / 2.54, H_CM / 2.54))
fig.subplots_adjust(left=0.185, right=0.98, top=0.78, bottom=0.20)

x = np.arange(3)
w = 0.36
# values read from the frozen provenance artifact (≥0.7 shares), not typed
import json
_prov = json.loads((REPORTS / "fig_neighbor_provenance.json").read_text())["thresholds"]["0.7"]["target_mean"]
same = [round(100 * _prov[c]["own_paper"]) for c in ("A", "B", "C")]
other = [round(100 * _prov[c]["other_paper"]) for c in ("A", "B", "C")]
labels = ["standard\nvalidation", "unseen\npapers", "future\npapers"]
ax.bar(x - w / 2, same, w, color=C_BLUE)
ax.bar(x + w / 2, other, w, color=C_ORANGE)
for xi, s_, o_ in zip(x, same, other):
    if s_ > 0:
        ax.text(xi - w / 2, s_ + 2, f"{s_}%", ha="center", fontsize=7.5,
                color=C_BLUE, fontweight="bold")
    else:
        ax.text(xi - w / 2, 3, "0%", ha="center", fontsize=6.5, color="#999999")
    ax.text(xi + w / 2, o_ + 2, f"{o_}%", ha="center", fontsize=7.5,
            color=C_ORANGE, fontweight="bold")

ax.set_title("close training neighbours\n(max Tanimoto ≥ 0.7)",
             fontsize=6.3, color="#333333", pad=4)
ax.set_ylabel("% of test molecules,\nmean over targets", fontsize=5.5, color="#555555",
              rotation=90, labelpad=2)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=6.5)
ax.set_ylim(0, 78)
ax.set_yticks([])
ax.tick_params(axis="x", length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.spines["left"].set_visible(True)
ax.spines["left"].set_color("#888888")
ax.spines["left"].set_bounds(0, 70)
ax.spines["bottom"].set_visible(True)
ax.spines["bottom"].set_color("#888888")

# compact legend in the empty upper-right of the plot area (no rotated labels:
# they collide at this figure size)
handles = [plt.Rectangle((0, 0), 1, 1, color=C_BLUE),
           plt.Rectangle((0, 0), 1, 1, color=C_ORANGE)]
ax.legend(handles, ["own paper", "other paper"], loc="upper right",
          fontsize=5.5, frameon=False, handlelength=1.0, handleheight=0.8,
          borderaxespad=0.2, labelspacing=0.25)

# The TOC graphic is submission cover art, not an analysis artifact, so it is
# written beside the manuscript sources rather than into reports/.
for _dest in (ROOT / "_local" / "manuscript_src" / "toc_graphic.png",):
    fig.savefig(_dest, dpi=600)
print("wrote _local/manuscript_src/toc_graphic.png (8.16 x 4.88 cm @ 600 dpi)")
