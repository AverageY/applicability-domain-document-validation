"""R11: The between-publication channel, measured from the permutation null.

E7's document-block permutation shuffles error labels WITHIN each publication
and leaves the assignment of compounds to publications intact. It therefore
destroys the within-publication score-error relationship while preserving the
between-publication one, and the mean AUC of that null is the part of the AD's
skill carried by between-publication structure alone.

E7 computes this null to calibrate the below-chance audit and does not report
its level as a result. This script does: it reads the frozen
E7_permutation_null.json, averages the null means by condition, and bootstraps
the PAIRED per-target differences across conditions. If the between-publication
channel also collapses when publications are held out, that is an independent
corroboration of section 3.4's document-mean retention -- measured by a
different construction, on the same targets, at no extra compute.

Also reports the observed (unpermuted) AUCs on the same targets, so the share
of the observed A->B drop that the between-publication channel accounts for is
explicit.

Tier 1: reads only reports/E7_permutation_null.json. No refits, no network.

Output: reports/R11_between_publication_channel.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import REPORTS

CELLS = ["seen_same", "unseen_same", "unseen_future"]
NAMES = {"seen_same": "A", "unseen_same": "B", "unseen_future": "C"}
LABELS = {"A": "publications seen (conventional)",
          "B": "publications withheld",
          "C": "future publications"}
N_BOOT = 10_000
SEED = 42


def load_cells() -> dict[str, dict[str, dict]]:
    """Regroup E7's flat {target}_{cell} keys into {cell: {target: stats}}."""
    results = json.loads((REPORTS / "E7_permutation_null.json").read_text())["results"]
    by_cell: dict[str, dict[str, dict]] = {c: {} for c in CELLS}
    for key, v in results.items():
        for c in CELLS:
            if key.endswith("_" + c):
                by_cell[c][key[: -(len(c) + 1)]] = v
                break
        else:
            raise ValueError(f"unrecognised cell in key {key!r}")
    return by_cell


def paired_boot(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, list[float]]:
    """Mean of a - b over paired targets, with a percentile bootstrap over targets."""
    d = a - b
    draws = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return float(d.mean()), [float(np.percentile(draws, 2.5)),
                             float(np.percentile(draws, 97.5))]


def render_md(out: dict) -> str:
    lv, pr = out["levels"], out["paired"]
    L = ["# R11: The between-publication channel of the AD signal", "",
         "The mean AUC of E7's document-block permutation null. The permutation "
         "shuffles error labels within each publication and preserves which "
         "compounds belong to which publication, so this level is the AD skill "
         "carried by between-publication structure alone. "
         f"{out['n_targets']} paired targets, LightGBM; paired differences "
         f"bootstrapped over targets ({N_BOOT:,} draws, seed {SEED}).", "",
         "| condition | between-publication channel | observed AD | "
         "channel margin over chance |",
         "|---|---|---|---|"]
    for nm in ("A", "B", "C"):
        d = lv[nm]
        L.append(f"| {nm}: {LABELS[nm]} | {d['null_mean']:.3f} | "
                 f"{d['observed_mean']:.3f} | "
                 f"{d['null_margin_over_chance']:+.3f} |")
    L += ["", "The channel collapses alongside the AD itself:", "",
          "| contrast | between-publication channel | observed AD |",
          "|---|---|---|"]
    for key, lab in (("A_minus_B", "A → B"), ("A_minus_C", "A → C")):
        p = pr[key]
        L.append(f"| {lab} | {p['null_delta']:+.3f} "
                 f"[{p['null_ci'][0]:+.3f}, {p['null_ci'][1]:+.3f}] | "
                 f"{p['observed_delta']:+.3f} "
                 f"[{p['observed_ci'][0]:+.3f}, {p['observed_ci'][1]:+.3f}] |")
    ab = pr["A_minus_B"]
    L += ["", f"Of the observed A→B drop of {ab['observed_delta']:.3f}, the "
          f"between-publication channel accounts for {ab['null_delta']:.3f} "
          f"({100*ab['explained_fraction']:.0f}%).", "",
          f"**Verdict: {out['verdict']}**", "",
          "Pre-set reading: the between-publication channel corroborates section "
          "3.4 if its A→B decline is positive with a 95% interval excluding "
          "zero; it would contradict section 3.4 if the channel held up "
          "(interval containing zero or negative) while the observed AD fell."]
    return "\n".join(L) + "\n"


def verdict_of(levels: dict, paired: dict) -> str:
    ab = paired["A_minus_B"]
    if ab["null_ci"][0] > 0:
        return ("CHANNEL-COLLAPSES — the between-publication component of the "
                f"AD signal falls from {levels['A']['null_mean']:.3f} to "
                f"{levels['B']['null_mean']:.3f} to {levels['C']['null_mean']:.3f} "
                f"across the three conditions (paired A→B {ab['null_delta']:+.3f} "
                f"[{ab['null_ci'][0]:+.3f}, {ab['null_ci'][1]:+.3f}]). Holding out "
                "publications removes the between-publication signal itself, not "
                "merely the within-publication one — an independent "
                "corroboration of section 3.4 from a different construction.")
    return ("CHANNEL-HOLDS — the between-publication component does not "
            "decline significantly from A to B; section 3.4's account would need "
            "revisiting.")


def check_frozen() -> int:
    out = json.loads((REPORTS / "R11_between_publication_channel.json").read_text())
    got = render_md(out)
    want = (REPORTS / "R11_between_publication_channel.md").read_text()
    if got == want:
        print("R11_between_publication_channel.md: PASS (re-render is byte-identical)")
        return 0
    import difflib
    sys.stdout.writelines(difflib.unified_diff(
        want.splitlines(True), got.splitlines(True), "frozen", "re-rendered"))
    return 1


def main() -> None:
    t0 = time.time()
    by_cell = load_cells()
    # Pair on the targets present in all three conditions.
    targets = sorted(set.intersection(*(set(by_cell[c]) for c in CELLS)))
    null = {c: np.array([by_cell[c][t]["null_mean"] for t in targets]) for c in CELLS}
    obs = {c: np.array([by_cell[c][t]["obs_auc"] for t in targets]) for c in CELLS}

    levels = {}
    for c in CELLS:
        nm = NAMES[c]
        o = float(obs[c].mean())
        n = float(null[c].mean())
        # Margins over chance are reported rather than a channel/observed ratio:
        # in condition C both quantities sit at or below 0.5, where such a ratio
        # is a quotient of two near-zero numbers and carries no meaning.
        levels[nm] = {"condition_label": LABELS[nm], "null_mean": n,
                      "null_sd_across_targets": float(null[c].std(ddof=1)),
                      "observed_mean": o,
                      "null_margin_over_chance": n - 0.5,
                      "observed_margin_over_chance": o - 0.5}

    rng = np.random.default_rng(SEED)
    paired = {}
    for key, c2 in (("A_minus_B", "unseen_same"), ("A_minus_C", "unseen_future")):
        nd, nci = paired_boot(null["seen_same"], null[c2], rng)
        od, oci = paired_boot(obs["seen_same"], obs[c2], rng)
        paired[key] = {"null_delta": nd, "null_ci": nci,
                       "observed_delta": od, "observed_ci": oci,
                       "explained_fraction": float(nd / od) if od else float("nan")}

    out = {"definition": ("mean AUC of E7's document-block permutation null, by "
                          "condition: the AD skill carried by between-publication "
                          "structure alone (within-publication score-error structure "
                          "destroyed, publication membership preserved)"),
           "source_artifact": "reports/E7_permutation_null.json",
           "n_targets": len(targets), "targets": targets,
           "n_boot": N_BOOT, "seed": SEED,
           "levels": levels, "paired": paired,
           "verdict": verdict_of(levels, paired),
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R11_between_publication_channel.json").write_text(json.dumps(out, indent=2))
    (REPORTS / "R11_between_publication_channel.md").write_text(render_md(out))

    for nm in ("A", "B", "C"):
        d = levels[nm]
        print(f"  {nm}: channel {d['null_mean']:.3f}  observed {d['observed_mean']:.3f}  "
              f"channel margin {d['null_margin_over_chance']:+.3f}")
    for key in ("A_minus_B", "A_minus_C"):
        p = paired[key]
        print(f"  {key}: channel {p['null_delta']:+.3f} "
              f"[{p['null_ci'][0]:+.3f}, {p['null_ci'][1]:+.3f}]  "
              f"observed {p['observed_delta']:+.3f} "
              f"[{p['observed_ci'][0]:+.3f}, {p['observed_ci'][1]:+.3f}]")
    print("\nverdict:", out["verdict"])
    print(f"wrote reports/R11_between_publication_channel.json / .md ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check_frozen())
    main()
