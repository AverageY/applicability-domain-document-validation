#!/usr/bin/env python
"""Fill {{TOKEN}} placeholders in the v6 drafts from the frozen artifacts.

Resolution order per token:
  1. an explicit override (values corrected during the audit);
  2. the artifact file and JSON path named in the manifest, formatted to match
     the manuscript's existing print format;
  3. the manifest's recorded value, which the audit verified against artifacts.

Anything that resolves to none of these is left as a visible {{TOKEN}} and
listed in the gap report, so an unfilled number can never pass silently.

Whole tables, lists and pipeline settings are GENERATED tokens: they are built
from artifacts, from btkml/config.py or from the code line that applies a limit,
by the functions in GENERATED, so no row, name or setting is ever typed. They have no manifest row.

The run fails on DRIFT, meaning an artifact value that disagrees with the
manifest's recorded value. After a legitimate change, update the recorded value.

The main text and the SI are filled the same way and share one manifest, so a
token keeps its artifact binding when text moves from one draft to the other:

    manuscript_v6_draft.md             ->  manuscript_v6.md
    manuscript_supplement_v6_draft.md  ->  manuscript_supplement_v6.md

Edit the drafts only. The outputs are generated. fill_state.json records what
was last generated; if an output has been changed by hand since then, the run
stops without writing anything rather than overwrite the edit.

Tier 1. Writes the two outputs, fill_report.md and fill_state.json into the
manuscript source folder (_local/manuscript_src), which is not published.
"""
from __future__ import annotations
import hashlib, json, re, sys, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS, REPORTS = ROOT / "_local" / "manuscript_src", ROOT / "reports"
PAIRS = (("manuscript_v6_draft.md", "manuscript_v6.md"),
         ("manuscript_supplement_v6_draft.md", "manuscript_supplement_v6.md"))
STATE = "fill_state.json"

# Values corrected during the audit; these win over everything else.
# Values that outrank the artifact. This dict is resolution step 1, so an entry
# here is immune to a producer re-run AND to the unsourced-number gate below --
# which is how S2_SHARE_GE06 and B_SHARE_GE06 kept printing 12% and 29% after
# R2_S_shares was re-run and gave 10% and 24%. Both were removed on 2026-11-26.
# Add an entry only for a number no artifact path can express, and expect
# check_overrides() to fail the build if the artifact later disagrees.
OVERRIDE = {
    # the registry's own size; no JSON path expresses "number of entries"
    "N_CAND": "49", "N_CAND_NONKINASE": "16",
    # R10 stores coverage unrounded; the manuscript prints one decimal
    "COV_CAL_B": "2.3%",
}

# The values that reach the paper without being read from a saved result. S2.7 of
# the paper and the README say there are three, so the fill stops if this changes.
# The two N_CAND counts have no readable path. OWN_OTHER_RATIO is a spoken ratio.
HAND_SET = {"N_CAND", "N_CAND_NONKINASE", "OWN_OTHER_RATIO"}

# Numbers allowed to carry no artifact of their own. Both exemptions are
# deliberate and narrow; anything else without a source fails the build.
#   REF<n>_*  values quoted from a cited paper, which this repo cannot produce.
ALLOW_UNSOURCED = re.compile(r"^REF\d+_")
#   OWN_OTHER_RATIO renders as "6:1", a spoken ratio rather than a number, so
#   fmt_like cannot format it. Its path documents the division; the quotient is
#   0.5544/0.0903 = 6.1.
ALLOW_UNRESOLVED = {"OWN_OTHER_RATIO"}

_cache = {}
def load(f):
    if f not in _cache:
        _cache[f] = json.loads((REPORTS / Path(f).name).read_text())
    return _cache[f]


def gen_table_s1():
    """SI Table S1, built by the same function that si_table_s1.py checks with."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from si_table_s1 import build_table
    return "\n".join(build_table(load("panel_ad_pool_lgbm.json")["targets"]))


def gen_list_not_declining_ab():
    """Names of the targets whose AD AUC does not decline from A to B.

    Read from R12 and recomputed from the per-target pool; both must agree."""
    r12 = load("R12_model_rows.json")["paired_AB_primary"]
    pool = load("panel_ad_pool_lgbm.json")["targets"]
    again = sorted(t for t, v in pool.items()
                   if v["unseen_same"]["auc"] >= v["seen_same"]["auc"])
    names = sorted(r12["improving_targets"])
    if names != again or len(names) != r12["n_improving"] or len(names) < 2:
        raise ValueError("R12 and the per-target pool disagree on the target list")
    return ", ".join(names[:-1]) + " and " + names[-1]


def gen_setting(name):
    """A pipeline setting, read from the same constant the curation code uses."""
    def make():
        sys.path.insert(0, str(ROOT / "src"))
        from btkml import config
        value = getattr(config, name)
        if value != int(value):
            raise ValueError(f"{name}={value} is not a whole number; set a format")
        return f"{int(value):,}"
    return make


def _one_match(path, pattern):
    found = re.findall(pattern, (ROOT / path).read_text(), re.M)
    if len(found) != 1:
        raise ValueError(f"{pattern!r} matches {len(found)} times in {path}")
    return found[0]


def _percent(fraction):
    shown = round(100 * float(fraction), 6)
    if shown != int(shown):
        raise ValueError(f"{fraction} is not a whole percentage")
    return f"{int(shown)}%"


def gen_code(script, pattern, show=lambda x: f"{int(x):,}"):
    """A value written inside a script, read from that exact line. The pattern
    must match exactly once, so a changed or moved line fails the fill."""
    def make():
        return show(_one_match(f"scripts/{script}", pattern))
    return make


def gen_lgb(key, show=str):
    """A LightGBM setting, read from the dictionary the fits use."""
    def make():
        sys.path.insert(0, str(ROOT / "src"))
        from btkml.model import REG_PARAMS
        return show(REG_PARAMS[key])
    return make


def gen_pin(listing, package):
    """A software version from the repository's version list."""
    def make():
        return _one_match(f"config/{listing}", rf"^{package}==([0-9.]+)\s*$")
    return make


def gen_saved(artifact, key):
    """A run setting recorded inside the artifact that the run wrote."""
    def make():
        return f"{int(load(artifact)[key]):,}"
    return make


# Every producer of an in-text interval that the paper says uses the usual count.
DEFAULT_DRAW_LINES = (
    ("E1_matched_composition.py", r"^N_BOOT = (\d+)"),
    ("E3_cell_S_audit.py", r"^B = (\d+)"),
    ("R17_orphan_descriptives.py", r"^def boot_ci\(v, n=(\d+)\):"),
    ("R20_prune_reinstatement.py", r"^N_BOOT = (\d+)"),
    ("R30_seed_pool_sizes.py", r"^N_BOOT = (\d+)"),
    ("R29_S2_equal_size.py", r"^N_BOOT = (\d+)"),
    ("R32_group_level_checks.py", r"^N_BOOT = (\d+)"),
    ("R33_bins_within_target.py", r"^N_BOOT = (\d+)"),
    ("R35_descriptor_drops.py", r"^N_BOOT = (\d+)"),
    ("R38_gate_checks.py", r"^N_BOOT = (\d+)"),
    ("R4b_e5b_percompound.py", r"^N_BOOT = (\d+)"),
    ("R45_matching_draws.py", r"^N_BOOT = (\d+)"),
    ("R47_missing_intervals.py", r"^N_BOOT = (\d+)"),
    ("R15_oracle_centering.py", r"^N_BOOT = (\d+)"),
    ("R48_review_checks.py", r"^N_BOOT = (\d+)"),
    ("R22_descriptor_ad.py", r"^N_BOOT = (\d+)"),
    ("R26_journal_only.py", r"^N_BOOT = (\d+)"),
    ("R4d_swap_percompound.py", r"^BOOT = (\d+)"),
    ("manuscript_audit.py", r"^B = (\d+)"))


def gen_default_draws():
    found = {int(_one_match(f"scripts/{s_}", pat)) for s_, pat in DEFAULT_DRAW_LINES}
    if len(found) != 1:
        raise ValueError(f"the usual-interval scripts disagree on draws: {sorted(found)}")
    return f"{found.pop():,}"


def _dropout_rules():
    """The publication bootstrap's exclusion rules, read from the script that
    produces the intervals. The diagnostic that counts dropouts must apply the
    same three limits, or the printed rates would describe other rules."""
    n_mol = int(_one_match("scripts/E7a_clustered_bootstrap.py", r"if keep\.sum\(\) < (\d+):"))
    each = _one_match("scripts/E7a_clustered_bootstrap.py",
                      r"if yy\.sum\(\) < (\d+) or \(~yy\.astype\(bool\)\)\.sum\(\) < (\d+):")
    diag = _one_match("scripts/R24_resampling_diagnostics.py",
                      r"ok = m\.sum\(\) >= (\d+) and y\[m\]\.sum\(\) >= (\d+) and \(1 - y\[m\]\)\.sum\(\) >= (\d+)")
    if each[0] != each[1] or tuple(map(int, diag)) != (n_mol, int(each[0]), int(each[0])):
        raise ValueError("the bootstrap and the dropout diagnostic use different rules")
    return n_mol, int(each[0])


def _dropout():
    return load("R24_resampling_diagnostics.json")["dropout_audit"]


def gen_ab_with_and_without_dropout():
    """The A to B drop that the text calls the same with and without dropout."""
    v = _dropout()["drop_bias"]["seen_same->unseen_same"]
    a, b = f"{v['bootstrap_drop_plain']:.3f}", f"{v['bootstrap_drop_stratified']:.3f}"
    if a != b:
        raise ValueError(f"A to B differs with ({a}) and without ({b}) dropout")
    return a


def gen_shuffle_seed():
    """Both shuffling tests; the text gives one seed, so they must agree."""
    a = _one_match("scripts/E7_permutation.py", r"^RNG = np\.random\.default_rng\((\d+)\)")
    b = _one_match("scripts/R24_resampling_diagnostics.py", r"^SEED = (\d+)")
    if a != b:
        raise ValueError(f"the two shuffling tests use different seeds: {a}, {b}")
    return a


def gen_below_line():
    """The AUC line used to count below-chance results, the same in both tests."""
    a = _one_match("scripts/E7_permutation.py", r"p_lt045 = float\(\(null < (0\.\d+)\)\.mean\(\)\)")
    b = _one_match("scripts/R24_resampling_diagnostics.py", r"^BELOW = (0\.\d+)")
    if a != b:
        raise ValueError(f"the two shuffling tests count below different lines: {a}, {b}")
    return a


def gen_min_per_kind():
    """Fewest large and fewest other errors for an AUC, in both limit analyses."""
    a = _one_match("scripts/manuscript_audit.py",
                   r"if \(ya\.sum\(\) >= (\d+) and \(~ya\)\.sum\(\) >= \d+ and yb\.sum")
    b = _one_match("scripts/E6_noise_floor.py", r"if y2\.sum\(\) >= (\d+) and \(~y2\)\.sum")
    if a != b:
        raise ValueError(f"the fixed and noise-scaled limits use different minimums: {a}, {b}")
    return a


def gen_n_targets_low_limit():
    n = load("manuscript_audit.json")["A6_threshold_deltas"]["0.5"]["n_targets"]
    if n != len(load("panel_ad_pool_lgbm.json")["targets"]):
        raise ValueError(f"the 0.5 log row no longer covers the whole panel ({n})")
    return str(n)


def gen_limits_where_a_exceeds_c():
    """Printed as a count in the claim that A's mean exceeds C's at every limit."""
    means = load("ad_mechanism_deep.json")["threshold_sensitivity"]
    pool = load("panel_ad_pool_lgbm.json")["pooled"]
    audit = load("manuscript_audit.json")["A6_threshold_deltas"]["0.5"]
    same = lambda x, y: f"{x:.3f}" == f"{y:.3f}"
    if not (same(means["1.0"]["seen_same"]["mean"], pool["seen_same"]["mean_auc"])
            and same(means["1.0"]["unseen_future"]["mean"], pool["unseen_future"]["mean_auc"])
            and same(means["0.5"]["seen_same"]["mean"], audit["A"])
            and same(means["0.5"]["unseen_same"]["mean"], audit["B"])):
        raise ValueError("ad_mechanism_deep no longer agrees with the paper's own results")
    if sorted(means) != ["0.5", "1.0", "1.5"] or not all(
            v["seen_same"]["mean"] > v["unseen_future"]["mean"] for v in means.values()):
        raise ValueError("condition A no longer exceeds condition C at every limit")
    return "all three"


_LIMITS = ("2_sigma", "1_sigma")
_LETTER = (("seen_same", "A"), ("unseen_same", "B"), ("unseen_future", "C"))


def _noise_limits(rule="identical_value_rule"):
    """Noise-scaled limits under one rule for repeated values (R41)."""
    return load("R41_noise_copies.json")["noise_by_rule"][rule]["limits"]


def gen_noise_missing(key):
    """The target-condition pairs with no AUC at a noise-scaled limit, by target."""
    def make():
        gone = {}
        for cell, letter in _LETTER:
            for target in _noise_limits()[key][cell]["skipped"]:
                gone.setdefault(target, []).append(letter)
        if not gone:
            raise ValueError(f"{key}: nothing is missing, so the sentence must change")
        def listed(items):
            return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

        return listed([f"{t} in condition{'s' if len(c) > 1 else ''} {listed(c)}"
                       for t, c in sorted(gone.items())])
    return make


def _noise_counts(rule):
    return sorted({_noise_limits(rule)[k][cell]["n_targets"]
                   for k in _LIMITS for cell, _ in _LETTER})


def gen_noise_target_counts():
    return " or ".join(map(str, _noise_counts("identical_value_rule")))


def gen_flag_target_counts():
    counts = _noise_counts("flag_rule")
    return f"{counts[0]} to {counts[-1]}"


def _noise_a_above_b():
    return all(_noise_limits()[k]["seen_same"]["mean_auc"]
               > _noise_limits()[k]["unseen_same"]["mean_auc"] for k in _LIMITS)


def _noise_c_near_chance():
    return all(abs(_noise_limits()[k]["unseen_future"]["mean_auc"] - 0.5) <= 0.01
               for k in _LIMITS)


def _cuts():
    """Saved time-cutoff results for the cutoffs where any target qualified."""
    saved = load("cut_sensitivity.json")["cuts"]
    cuts = {int(k): v for k, v in saved.items() if v["targets"]}
    years = sorted(cuts)
    if len(years) != 5 or years != list(range(years[0], years[0] + 5)):
        raise ValueError(f"the text describes five consecutive cutoffs, found {years}")
    return cuts, years


def _step(cut, earlier, later):
    """Mean and interval of earlier minus later. cut_sensitivity.py stores each
    interval as later minus earlier under the key '<earlier>_minus_<later>', so
    the sign is turned back here."""
    names = cut["targets"]
    mean = statistics.mean(v[earlier]["auc"] - v[later]["auc"] for v in names.values())
    lo, hi = cut["pooled"][f"{earlier}_minus_{later}"]["ci"]
    lo, hi = -hi, -lo
    if not lo < mean < hi:
        raise ValueError("a time-cutoff mean lies outside its sign-corrected interval")
    return mean, lo, hi


def gen_cut_claims():
    """Guards: at every cutoff A to C and A to B have intervals above zero, and
    A to B is the larger estimate of the two steps. Across cutoffs, A to B also
    varies less than B to C, which the text calls steadier."""
    cuts, years = _cuts()
    spread = lambda a, b: (lambda v: max(v) - min(v))([_step(cuts[y], a, b)[0] for y in years])
    if not spread("seen_same", "unseen_same") < spread("unseen_same", "unseen_future"):
        raise ValueError("the publication step no longer varies less than the time step")
    for y in years:
        ac = _step(cuts[y], "seen_same", "unseen_future")
        ab = _step(cuts[y], "seen_same", "unseen_same")
        bc = _step(cuts[y], "unseen_same", "unseen_future")
        if not (ac[1] > 0 and ab[1] > 0 and ab[0] > bc[0]):
            raise ValueError(f"cutoff {y}: a statement made for all cutoffs fails")
    return "five"


def gen_cut_time_step_years():
    cuts, years = _cuts()
    hit = []
    for y in years:
        _, lo, hi = _step(cuts[y], "unseen_same", "unseen_future")
        if lo > 0 or hi < 0:
            hit.append(y)
    if len(hit) < 2 or hit != years[:len(hit)] or len(hit) == len(years):
        raise ValueError(f"the text says only the earliest cutoffs, found {hit}")
    return ", ".join(map(str, hit[:-1])) + f" and {hit[-1]}"


_COUNT_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def _cut_c():
    """R42 results for each cutoff, only while they describe the saved cutoff runs."""
    cuts, years = _cuts()
    r42 = load("R42_cut_c_intervals.json")
    main = load("panel_ad_pool_lgbm.json")["pooled"]["unseen_future"]["mean_auc"]
    if sorted(map(int, r42["cuts"])) != years:
        raise ValueError("R42 and cut_sensitivity.json list different cutoffs")
    rows = {y: r42["cuts"][str(y)] for y in years}
    for y in years:
        if rows[y]["targets"] != sorted(cuts[y]["targets"]) or any(
                abs(rows[y]["at_cutoff"][c]["mean"] - cuts[y]["pooled"][c]["mean"]) > 1e-12
                for c, _ in _LETTER):
            raise ValueError(f"R42 is stale for cutoff {y}")
    return rows, years, main


def _cut_c_above_years():
    """Cutoffs whose interval for C lies above 0.5. Every other one must include it."""
    rows, years, _ = _cut_c()
    above = []
    for y in years:
        lo, hi = rows[y]["at_cutoff"]["unseen_future"]["ci"]
        if lo > 0.5:
            above.append(y)
        elif hi < 0.5:
            raise ValueError(f"cutoff {y}: C lies below 0.5, which the text does not say")
    if len(above) != 2:
        raise ValueError(f"the text names two cutoffs with C above 0.5, found {above}")
    return above


def gen_cut_c_above_years():
    return " or ".join(map(str, _cut_c_above_years()))


def gen_cut_c_above_n():
    return _COUNT_WORDS[len(_cut_c_above_years())]


def gen_cut_c_other_n():
    return _COUNT_WORDS[len(_cut_c()[1]) - len(_cut_c_above_years())]


def gen_cut_c_above_lows():
    rows = _cut_c()[0]
    return " and ".join(f"{rows[y]['at_cutoff']['unseen_future']['ci'][0]:.3f}"
                        for y in _cut_c_above_years())


def _cut_c_just_above():
    rows = _cut_c()[0]
    return all(rows[y]["at_cutoff"]["unseen_future"]["ci"][0] - 0.5 <= 0.01
               for y in _cut_c_above_years())


def _cut_c_above_many_draws():
    rows = _cut_c()[0]
    return all(rows[y]["C_interval_many_draws"][0] > 0.5 for y in _cut_c_above_years())


def _cut_c_rises():
    rows, years, main = _cut_c()
    v = [main] + [rows[y]["at_cutoff"]["unseen_future"]["mean"] for y in years]
    return all(a < b for a, b in zip(v, v[1:]))


def _cut_same_targets_main_higher():
    """The text says part of the rise goes with the targets: on each cutoff's targets
    the main design's C is above its all-target value, and at the cutoffs above
    chance it is still below the C found at the cutoff."""
    rows, years, main = _cut_c()
    same = {y: rows[y]["main_design_same_targets"]["unseen_future"]["mean"] for y in years}
    return (all(same[y] > main for y in years)
            and all(same[y] < rows[y]["at_cutoff"]["unseen_future"]["mean"]
                    for y in _cut_c_above_years()))


def _cut_same_targets_main_at_chance():
    rows = _cut_c()[0]
    return all(lo < 0.5 < hi for lo, hi in
               (r["main_design_same_targets"]["unseen_future"]["ci"] for r in rows.values()))


def _cut_c_change_at_zero():
    rows = _cut_c()[0]
    return all(lo < 0 < hi for lo, hi in
               (r["C_change_from_main_same_targets"]["ci"] for r in rows.values()))


def gen_cut_c_change_range():
    v = [r["C_change_from_main_same_targets"]["mean"] for r in _cut_c()[0].values()]
    return f"{min(v):+.3f} to {max(v):+.3f}"


def gen_cut_list():
    rows, years, _ = _cut_c()
    out = []
    for y in years:
        a, b, c = (rows[y]["at_cutoff"][k] for k, _letter in _LETTER)
        same = rows[y]["main_design_same_targets"]["unseen_future"]["mean"]
        out.append(f"- Training ends in {y}, {rows[y]['n_targets']} targets: A {a['mean']:.3f}, "
                   f"B {b['mean']:.3f}, C {c['mean']:.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]. "
                   f"Main design, same targets: C {same:.3f}.")
    return "\n".join(out)


def gen_cut_first_dropped():
    """Targets lost at the first cutoff, all for a small condition B test set."""
    cuts, years = _cuts()
    gone = cuts[years[0]]["skipped"]
    if len(gone) < 2 or set(gone.values()) != {"unseen_same test too small"}:
        raise ValueError(f"first-cutoff drops are no longer all condition B: {gone}")
    names = sorted(gone)
    return ", ".join(names[:-1]) + " and " + names[-1]


_MODELS = ("LightGBM", "Random forest", "GNN")
_CONDS = ("seen_same", "unseen_same", "unseen_future")


def gen_table_s3():
    """SI Table S3, model performance, from the artifact si_table_s2.py writes
    (the file kept the table's earlier number)."""
    saved = load("si_table_s2.json")
    head = ["| model | A: R² | RMSE | MAE | ρ | B: R² | RMSE | MAE | ρ | C: R² | RMSE | MAE | ρ |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for m in _MODELS:
        cells = []
        for c in _CONDS:
            v = saved[m][c]
            cells += [f"{v['r2']:+.3f}", f"{v['rmse']:.3f}", f"{v['mae']:.3f}", f"{v['spearman']:.3f}"]
        rows.append(f"| {m} | " + " | ".join(x.replace("-", "\u2212") for x in cells) + " |")
    return "\n".join(head + rows)


def _claim(ok, phrase, what):
    """A printed phrase that is only allowed while the saved results support it."""
    def make():
        if not ok():
            raise ValueError(f"no longer true: {what}")
        return phrase
    return make


def _families_drop():
    cells = load("R12_model_rows.json")["models"]
    return all(v["cells"]["seen_same"]["mean"] > v["cells"]["unseen_same"]["mean"] for v in cells.values())


def _gnn_smaller_and_overlapping():
    cells = load("R12_model_rows.json")["models"]
    drop = {m: v["cells"]["seen_same"]["mean"] - v["cells"]["unseen_same"]["mean"] for m, v in cells.items()}
    a, b = cells["gnn"]["cells"]["seen_same"]["ci"], cells["gnn"]["cells"]["unseen_same"]["ci"]
    return drop["gnn"] < min(drop["lgbm"], drop["rf"]) and a[0] <= b[1] and b[0] <= a[1]


def _models_better_in_a():
    """A beats B and C for every model on R2, RMSE, MAE and rank correlation."""
    t = load("si_table_s2.json")
    return all((t[m]["seen_same"][k] > t[m][c][k]) == (k in ("r2", "spearman"))
               for m in _MODELS for c in _CONDS[1:] for k in ("r2", "rmse", "mae", "spearman"))


def _b_c_order_varies():
    t = load("si_table_s2.json")
    return len({t[m]["unseen_same"][k] > t[m]["unseen_future"][k]
                for m in _MODELS for k in ("r2", "rmse", "mae", "spearman")}) == 2


def _gnn_behind_trees_in_a():
    t = load("si_table_s2.json")
    r2 = {m: t[m]["seen_same"]["r2"] for m in _MODELS}
    return r2["GNN"] < min(r2["LightGBM"], r2["Random forest"]) and abs(r2["LightGBM"] - r2["Random forest"]) < 0.05


def _all_r2_negative_in_b_c():
    t = load("si_table_s2.json")
    return all(t[m][c]["r2"] < 0 for m in _MODELS for c in _CONDS[1:])


def _mean_r2_below_median():
    t, med = load("si_table_s2.json"), load("R17_orphan_descriptives.json")["model_r2"]
    return all(t["LightGBM"][c]["r2"] < med[c]["median"] for c in _CONDS[1:])


def _few_poor_targets_pull_the_mean():
    """The mean R2 is below the median, and removing the three lowest targets closes at least half of that gap."""
    med = load("R17_orphan_descriptives.json")["model_r2"]
    return _mean_r2_below_median() and all(
        med[c]["tail"]["n_below_minus1"] >= 1
        and med[c]["tail"]["mean_without_lowest_3"] - med[c]["mean"] >= 0.5 * (med[c]["median"] - med[c]["mean"])
        for c in _CONDS[1:])


def _s2_ends_close_to_b():
    mean = load("E3_cell_S_audit.json")["deltas"]["S2-B"]["mean"]
    return _spans_zero(_e3_delta("S2-B")) and abs(mean) < 0.02


def _c06_spans_zero_07_below():
    g = _gc()["per_target_gap"]
    return g["0.6"]["C"]["ci"][0] < 0 < g["0.6"]["C"]["ci"][1] and g["0.7"]["C"]["ci"][1] < 0


def _median_r2_near_zero_in_b_c():
    med = load("R17_orphan_descriptives.json")["model_r2"]
    return all(abs(med[c]["median"]) < 0.05 for c in _CONDS[1:])


def _subgroups_all_drop():
    a, b = load("R5_predictive_subgroup.json")["groups"], load("R17_orphan_descriptives.json")["ad_drop_by_model_r2"]
    same = f"{a['r2_ge_0']['drop_AB']:.3f}" == f"{b['r2_ge_0']['drop']:.3f}" and a["r2_ge_0"]["n"] == b["r2_ge_0"]["n"]
    return same and all(g["drop_AB"] > 0 for g in a.values() if g["n"]) and b["r2_lt_0"]["drop"] > 0


def _oracle_b():
    return load("R15_oracle_centering.json")["cells"]["unseen_same"]


def _oracle_typical_about_same():
    """The median target is close to zero. The mean alone does not show this."""
    return load("R15_oracle_centering.json")["model"] == "lgbm" and abs(_oracle_b()["r2_centered_median"]) < 0.05


def _oracle_two_pull_the_mean():
    v = _oracle_b()
    return v["r2_centered"] < -0.1 and v["r2_centered"] < v["r2_centered_median"] and _oracle_rest_near_zero()


def _oracle_rest_near_zero():
    v = _oracle_b()
    low = v["r2_centered_two_lowest"]
    per = {t: x["r2"] for t, x in v["r2_centered_by_target"].items()}
    rest = [x for t, x in per.items() if t not in low]
    return (len(low) == 2 and sorted(per, key=per.get)[:2] == low
            and abs(sum(rest) / len(rest)) < 0.01)


def _oracle_second_lowest_one_publication():
    v = _oracle_b()
    low = v["r2_centered_two_lowest"]
    return low[1] == "CDK9" and v["r2_centered_by_target"]["CDK9"]["n_publications"] == 1


def gen_oracle_median():
    return f"{_oracle_b()['r2_centered_median']:.2f}"


def gen_oracle_n_above():
    v = _oracle_b()
    return f"{v['n_targets_r2_centered_above0']} of {v['n_targets']}"


def gen_oracle_two_lowest():
    v = _oracle_b()
    return " and ".join(f"{t} ({v['r2_centered_by_target'][t]['r2']:.2f})" for t in v["r2_centered_two_lowest"])


def _publications_counted_on_test_files():
    """E7a counts the publications of the saved A, B and C test sets only."""
    code = (ROOT / "scripts" / "E7a_clustered_bootstrap.py").read_text()
    return all(x in code for x in ('CELLS = ["seen_same", "unseen_same", "unseen_future"]',
                                   'PROCESSED.glob(f"panel_ad_lgbm_*_{c}.csv")',
                                   'docs.update(d[c]["doc_id"].dropna().unique())'))


def _journal_train_rule_as_main():
    def limit(script, pattern):
        found = re.findall(pattern, (ROOT / "scripts" / script).read_text())
        return found[0] if len(found) == 1 else None
    main = limit("document_split_panel.py", r"if n_match < (\d+):")
    return main is not None and main == limit("R26_journal_only.py", r"if n_train < (\d+):")


def _oracle_r2_rises_usual():
    v = load("R15_oracle_centering.json")["cells"]["unseen_same"]
    return v["r2_raw"] < 0 < v["r2_centered_target_baseline"]


def _oracle_means_higher():
    v = load("R15_oracle_centering.json")["cells"]["unseen_same"]
    return v["r2_publication_mean_only"] > v["r2_centered_target_baseline"]


def _risk_correlation_falls():
    v = load("R17_orphan_descriptives.json")["rho_risk_abs_error"]
    return v["seen_same"] > v["unseen_same"] > v["unseen_future"]


def _close_neighbours_fewer_errors():
    cells = load("fig_similarity_bins.json")["cells"]
    return all(cells[c]["bins"][3]["error_rate"] < cells[c]["bins"][0]["error_rate"] for c in _CONDS[1:])


def gen_share(artifact, *keys, nd=0):
    """A saved fraction shown as a percentage with nd decimals."""
    def make():
        v = load(artifact)
        for k in keys:
            v = v[k]
        return f"{100 * float(v):.{nd}f}%"
    return make


def _filtered_much_closer():
    s = load("R16_split_descriptives.json")["summary"]
    return all(s[f"{c}_pruned_ge07"]["mean"] >= 3 * s[f"{c}_kept_ge07"]["mean"] for c in "BC")


def _putting_back_raises_share():
    e = load("R20_prune_reinstatement.json")["equal_target"]
    return all(e[f"{c}_full"]["share_ge07"] > e[f"{c}_pruned"]["share_ge07"] for c in "BC")


def _c_full_at_chance():
    c = load("R20_prune_reinstatement.json")["equal_target"]["C_full"]
    return c["auc_ci"][0] <= 0.5 <= c["auc_ci"][1] and c["n_targets"] == load("R20_prune_reinstatement.json")["n_targets"]


def _lift_interval(cell):
    return load("R20_prune_reinstatement.json")[f"reinstatement_lift_{cell}"]["ci"]


def _lifts_about_a_tenth():
    r = load("R20_prune_reinstatement.json")
    return all(0.075 <= r[f"reinstatement_lift_{c}"]["mean"] / r[f"drop_A_{c}_published_basis"] <= 0.125 for c in "BC")


def _filter_not_most_of_drop():
    r = load("R20_prune_reinstatement.json")
    return all(r[f"reinstatement_lift_{c}"]["ci"][1] < 0.5 * r[f"drop_A_{c}_published_basis"] for c in "BC")


def _matched_b():
    return load("R20b_reinstated_summary.json")["matched"]["B"]


def _filtered_lower_error():
    return _matched_b()["err_gap_survivors_minus_reinstated"]["ci"][0] > 0


def _gap_about_seven():
    return round(100 * _matched_b()["err_gap_survivors_minus_reinstated"]["mean"]) == 7


def _filtered_well_above_inside_a():
    inside = load("R1_gate_threshold_sweep.json")["0.35"]["seen_same"]["prev_in"]
    return _matched_b()["reinstated"]["err_rate"] >= 1.5 * inside


def gen_count(artifact, *keys):
    """A saved whole number, read by its key path."""
    def make():
        v = load(artifact)
        for k in keys:
            v = v[k]
        if int(v) != v:
            raise ValueError(f"{keys} is not a whole number: {v}")
        return f"{int(v):,}"
    return make


def _seed_rows():
    return load("R25_multiseed_B.json")["equal_target"]


def _seed_drops_above_zero():
    r = load("R25_multiseed_B.json")
    return all(r[block][s]["A_minus_B_ci"][0] > 0
               for block in ("equal_target", "exclude_large_doc") for s in ("42", "43", "44"))


def _first_seed_smallest_drop():
    r, e = load("R25_multiseed_B.json"), _seed_rows()
    drops = all(min(("42", "43", "44"), key=lambda s: r[block][s]["A_minus_B"]) == "42"
                for block in ("equal_target", "exclude_large_doc"))
    return drops and max(e, key=lambda s: e[s]["B"]) == "42" and e["42"]["B_ci"][0] > 0.5


def _seed_pools():
    return load("R30_seed_pool_sizes.json")["summary"]


def _first_seed_full_size():
    return _seed_pools()["42"]["n_short"] == 0


def _seed_lowest():
    s = _seed_pools()
    return min((s[k] for k in ("43", "44")), key=lambda v: v["lowest_share"])


def _unscored_by_publications():
    """Each target left out fails the publication rule and passes the size rule."""
    min_n = int(_one_match("scripts/R25_multiseed_B.py", r"if len\(test\) < (\d+) or"))
    min_docs = int(_one_match("scripts/R25_multiseed_B.py", r'test\["doc_id"\]\.nunique\(\) < (\d+):'))
    pools = _seed_pools()
    left = pools["44"]["unscored"]
    return (not pools["42"]["unscored"] and not pools["43"]["unscored"]
            and sorted(left) == ["IGF1R", "ROCK1"]
            and all(v["n_test"] >= min_n and v["n_docs"] < min_docs for v in left.values()))


def _seed_full(seed):
    return _seed_pools()[seed]["full_size_only"]


def _seed_full_text(seed):
    def make():
        v = _seed_full(seed)
        return f"{v['A_minus_B']:.3f} [{v['A_minus_B_ci'][0]:.3f}, {v['A_minus_B_ci'][1]:.3f}]"
    return make


def _seed_full_holds():
    first = _seed_rows()["42"]["A_minus_B"]
    return (abs(_seed_full("42")["A_minus_B"] - first) < 1e-12
            and all(_seed_full(s)["A_minus_B_ci"][0] > 0 and _seed_full(s)["A_minus_B"] > first
                    for s in ("43", "44")))


def _clean_sizes():
    """Training size in the shared-molecule rerun, as a share of the matched size."""
    clean = load("R27_clean_B_labels.json")["per_target"]
    matched = load("panel_matched_lgbm.json")["targets"]
    return {t: v["n_train"] / matched[t]["n_train"] for t, v in clean.items()}


def _clean_lowest():
    share = _clean_sizes()
    return min(share, key=lambda t: (share[t], t))


def _clean_drop_holds():
    r = load("R27_clean_B_labels.json")
    e = r["equal_target"]
    return (r["n_targets"] == len(load("panel_matched_lgbm.json")["targets"])
            and e["A_minus_B_clean"]["ci"][0] > 0
            and abs(e["A_minus_B_clean"]["mean"] - e["A_minus_B_published"]["mean"]) < 0.005)


def _overlap_top(side, key, place, name):
    """A target named in the text must still hold that place in the saved counts."""
    def make():
        rows = sorted(load("R9_condition_B_overlap_audit.json")["per_target"], key=lambda r: -r[key])
        if rows[place]["target"] != name:
            raise ValueError(f"{name} is no longer number {place + 1} on the {side} side")
        return name
    return make


def _doc_types(cell):
    return load("R23_document_types.json")["pooled"][cell]


def _nonjournal_documents_are_large():
    """Pooled, non-journal documents are a smaller share of documents than of molecules."""
    for cell in ("seen_same", "unseen_same"):
        rows = [v[cell] for v in load("R23_document_types.json")["per_target"].values() if cell in v]
        docs = sum(r["frac_docs_no_journal"] * r["n_docs"] for r in rows) / sum(r["n_docs"] for r in rows)
        if not docs < _doc_types(cell)["frac_compounds_no_journal_pooled"]:
            return False
    return True


def _pooled_above_target_mean():
    return all(_doc_types(c)["frac_compounds_no_journal_pooled"] > _doc_types(c)["frac_compounds_no_journal_target_mean"]
               for c in ("seen_same", "unseen_same"))


def _two_extreme_targets():
    """AURKA and CDK9 lead both the B test share and the single-document share."""
    held = load("R16_split_descriptives.json")["per_target"]
    docs = load("R23_document_types.json")["per_target"]
    pair = {"AURKA", "CDK9"}
    top_held = set(sorted(held, key=lambda t: -held[t]["B_holdout_share_post_prune"])[:2])
    top_doc = set(sorted(docs, key=lambda t: -docs[t]["unseen_same"]["largest_doc_share"])[:2])
    return top_held == pair and top_doc == pair and all(
        not docs[t]["unseen_same"]["largest_doc_is_article"]
        and docs[t]["unseen_same"]["largest_doc_share"] > 0.9 for t in pair)


def _two_extreme_below_chance():
    t = load("panel_ad_pool_lgbm.json")["targets"]
    return all(t[n]["unseen_same"]["auc"] < 0.5 for n in ("AURKA", "CDK9"))


def _low_b():
    """Targets with a condition B AUC below 0.5, lowest first, only while the saved
    reports agree on which they are and on how their test sets are made up."""
    pool = load("panel_ad_pool_lgbm.json")
    t = pool["targets"]
    low = sorted((n for n in t if t[n]["unseen_same"]["auc"] < 0.5),
                 key=lambda n: t[n]["unseen_same"]["auc"])
    pairs = load("R36_text_claim_checks.json")["b_targets_below_chance"]
    docs = load("R23_document_types.json")["per_target"]
    if sorted(pairs) != sorted(low) or len(low) != pool["pooled"]["unseen_same"]["n_below_chance"]:
        raise ValueError("R36, the pooled report and its count disagree on the targets below 0.5")
    for n in low:
        if abs(pairs[n]["largest_publication_share"] - docs[n]["unseen_same"]["largest_doc_share"]) > 1e-9:
            raise ValueError(f"R36 and R23 disagree on the largest B document of {n}")
    shuffled = load("E7_permutation_null.json")["results"]
    for n in t:
        if (t[n]["unseen_same"]["auc"] < 0.45) != (shuffled[f"{n}_unseen_same"]["obs_auc"] < 0.45):
            raise ValueError(f"the shuffling report and the pooled report disagree for {n}")
    return t, low, pairs, docs


def gen_low_b_n():
    return str(len(_low_b()[1]))


def gen_low_b_other_n():
    low = _low_b()[1]
    if not {"AURKA", "CDK9"} <= set(low):
        raise ValueError("AURKA and CDK9 are no longer both below 0.5")
    return str(len(low) - 2)


def gen_low_b_lowest():
    return _low_b()[1][0]


def gen_low_b_lowest_auc():
    t, low = _low_b()[:2]
    return f"{t[low[0]]['unseen_same']['auc']:.3f}"


def gen_low_b_lowest_doc_share():
    _, low, _, docs = _low_b()
    return f"{100 * docs[low[0]]['unseen_same']['largest_doc_share']:.0f}%"


def gen_low_b_lowest_pairs():
    _, low, pairs, _ = _low_b()
    return f"{100 * pairs[low[0]]['pairs_inside_largest']:.0f}%"


def _low_b_lowest_non_journal():
    _, low, _, docs = _low_b()
    return low[0] not in ("AURKA", "CDK9") and not docs[low[0]]["unseen_same"]["largest_doc_is_article"]


def _low_b_none_wholly_below():
    t, low = _low_b()[:2]
    return all(t[n]["unseen_same"]["ci"][1] >= 0.5 for n in low)


def _b_above():
    t = _low_b()[0]
    return [v["unseen_same"] for v in t.values() if v["unseen_same"]["auc"] > 0.5]


def gen_b_above_n():
    return str(len(_b_above()))


def gen_b_above_clear_n():
    clear = sum(v["ci"][0] > 0.5 for v in _b_above())
    if not clear < len(_b_above()) / 2:
        raise ValueError("most B intervals above 0.5 now exclude it, so 'often wide' must change")
    return str(clear)


def gen_pairs_inside(target):
    def make():
        return f"{100 * _low_b()[2][target]['pairs_inside_largest']:.0f}%"
    return make


def _other_pairs():
    pairs = _low_b()[2]
    return [v["pairs_inside_largest"] for n, v in pairs.items() if n not in ("AURKA", "CDK9")]


def gen_pairs_others_under():
    """The whole percent that every other target below 0.5 stays under."""
    return f"{int(100 * max(_other_pairs())) + 1}%"


def _others_much_less():
    pairs = _low_b()[2]
    return (min(pairs[n]["pairs_inside_largest"] for n in ("AURKA", "CDK9")) > 0.8
            and max(_other_pairs()) < 0.35)


def _two_different_documents():
    docs = _low_b()[3]
    return docs["AURKA"]["unseen_same"]["largest_doc"] != docs["CDK9"]["unseen_same"]["largest_doc"]


def _r45():
    """The repeated matches, only while they describe the saved E1 report and its fixed target order."""
    r, e = load("R45_matching_draws.json"), load("E1_matched_composition.json")
    code = (ROOT / "scripts" / "E1_matched_composition.py").read_text()
    if "return {t: data[t] for t in sorted(data) if len(data[t]) == 3}" not in code:
        raise ValueError("E1 no longer fixes the order of its targets")
    if (abs(r["all_targets"]["raw_drop"] + e["raw"]["dAB_equal"]) > 1e-12
            or r["all_targets"]["n_targets"] != e["n_targets"]
            or r["e1_single_draw"] != {k: e[k] for k in ("b_sim_equalized", "c_sim_err_equalized")}):
        raise ValueError("R45 is stale: it does not describe the saved E1 report")
    return r


def _md(kind="similarity"):
    return _r45()[kind]["sets"]


def _md_side(ci):
    """+1 above zero, -1 below zero, 0 when the interval includes zero."""
    return 1 if ci[0] > 0 else -1 if ci[1] < 0 else 0


def _md_two_above():
    return _md_side(_md()["every"]["ci"]) == 1 and _md_side(_md()["half"]["ci"]) == 1


def _md_ever_includes():
    return _md_side(_md()["ever"]["ci"]) == 0


def _md_stable():
    """Every averaged interval keeps its side with further seeds and with more bootstrap draws."""
    r = _r45()["similarity"]
    for key, v in r["sets"].items():
        side = _md_side(v["ci"])
        others = [v["ci_many_draws"]]
        for block in r["other_seed_blocks"]:
            others += [block["sets"][key]["ci"], block["sets"][key]["ci_many_draws"]]
        if any(_md_side(ci) != side for ci in others):
            return False
    return len(r["other_seed_blocks"]) == 2


def _md_weak():
    """Weak: some averaged interval includes zero, the others start within 0.01 of it,
    and most single repeats do not lie above zero."""
    sets = _md().values()
    return (any(_md_side(v["ci"]) == 0 for v in sets) and all(v["ci"][0] < 0.01 for v in sets)
            and _r45()["similarity"]["single_repeats"]["share_of_repeats_interval_above_zero"] < 0.5
            and _md_stable())


def _md_part():
    return all(v["drop"] > 0 and 0 < v["share_like_for_like"] < 1 for v in _md().values())


def _md_err_includes():
    r = _r45()["similarity_and_error"]
    cis = [v["ci"] for v in r["sets"].values()]
    cis += [v["ci"] for b in r["other_seed_blocks"] for v in b["sets"].values()]
    return all(_md_side(ci) == 0 for ci in cis)


def _md_err():
    """The joint match scores the same targets in every repeat, so its three sets are one."""
    r = _r45()["similarity_and_error"]
    sets, single = r["sets"], r["single_repeats"]
    if not (sets["every"] == sets["half"] == sets["ever"]
            and single["n_scored_min"] == single["n_scored_max"] == sets["every"]["n_targets"]):
        raise ValueError("the match with errors no longer scores the same targets in every repeat")
    return sets["every"]


def gen_md_n(key):
    return lambda: str(_md()[key]["n_targets"])


def gen_md_ci(key):
    return lambda: f"{_md()[key]['drop']:+.3f} [{_md()[key]['ci'][0]:+.3f}, {_md()[key]['ci'][1]:+.3f}]"


def gen_md_raw(key):
    return lambda: f"{_md()[key]['raw_drop_same_targets']:.3f}"


def gen_md_share(key):
    return lambda: f"{100 * _md()[key]['share_like_for_like']:.0f}%"


def gen_md_share_range():
    shares = [_md()[k]["share_like_for_like"] for k in ("ever", "half", "every")]
    if shares != sorted(shares):
        raise ValueError("the shares no longer rise from the ever-scored set to the every-repeat set")
    return f"{100 * shares[0]:.0f}% to {100 * shares[-1]:.0f}%"


def gen_md_half_left_n():
    return str(len(_md()["half"]["targets_left_out"]))


def gen_md_half_left():
    names = _md()["half"]["targets_left_out"]
    if len(names) < 2:
        raise ValueError("the text lists several targets outside the half set")
    return ", ".join(names[:-1]) + " and " + names[-1]


def gen_md_single(key, show):
    return lambda: show(_r45()["similarity"]["single_repeats"][key])


def gen_md_repeats():
    n = _r45()["n_repeats"]
    if n != int(_one_match("scripts/R45_matching_draws.py", r"^N_REPEATS = (\d+)")):
        raise ValueError("R45's saved repeat count differs from its code")
    return f"{n:,}"


def gen_md_seeds():
    first, last = _r45()["seeds"]
    return f"{first} to {last}"


def gen_md_extra_blocks():
    n = len(_r45()["similarity"]["other_seed_blocks"])
    return {2: "two"}[n]


def _r44():
    """Paired A to B drops by model, only while they follow R12's saved values."""
    r, cells = load("R44_model_paired_drops.json")["models"], load("R12_model_rows.json")["models"]
    for m, v in r.items():
        drop = cells[m]["cells"]["seen_same"]["mean"] - cells[m]["cells"]["unseen_same"]["mean"]
        if abs(v["mean_drop"] - drop) > 1e-12:
            raise ValueError(f"R44 is stale for {m}")
    return r


def _model_drops_exclude_zero():
    r = _r44()
    return all(r[m][k][0] > 0 for m in ("rf", "gnn") for k in ("ci", "ci_many_draws"))


def _gnn_smaller():
    r = _r44()
    return r["gnn"]["mean_drop"] < min(r["lgbm"]["mean_drop"], r["rf"]["mean_drop"])


def _publication_shifts():
    """How far each publication-level mean in Table 1's cells lies from its plug-in estimate."""
    cells = load("R13_table2_deltas.json")["cells"]
    out = {k: abs(v["bootstrap_mean"] - v["delta"]) for k, v in cells.items() if "bootstrap_mean" in v}
    # Table 1 prints the target-level interval for B to C with equal weight, so its
    # publication-level mean comes from E7a, which stores B minus C.
    out["B->C|equal"] = abs(-load("E7a_dBC.json")["summary"]["dBC_equal"][0] - cells["B->C|equal"]["delta"])
    if len(out) != 6:
        raise ValueError(f"expected six publication-resampled drops, found {sorted(out)}")
    return out


def _bc_shift_largest():
    s = _publication_shifts()
    return max(s, key=s.get) == "B->C|equal"


def _ac_shift_smaller():
    s = _publication_shifts()
    cells = load("R13_table2_deltas.json")["cells"]
    return (_bc_shift_largest() and 0 < s["A->C|equal"] < s["B->C|equal"]
            and cells["A->C|equal"]["ci_unit"] == "publication" and cells["B->C|equal"]["ci_unit"] == "target")


def _ac_target():
    saved = load("manuscript_audit.json")["A1_table2"]["deltas"]["A->C"]["equal"]
    if abs(saved["delta"] - load("R13_table2_deltas.json")["cells"]["A->C|equal"]["delta"]) > 1e-12:
        raise ValueError("the two reports disagree on the A to C drop")
    return saved


def gen_ac_target():
    v = _ac_target()
    return f"{v['delta']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"


def _nine_include_ad():
    """The nine scores of Table S5 include the primary AD itself."""
    sim, model = _all_nine()
    primary = _sim_scores()["max_tanimoto_ecfp4"]
    pooled = load("panel_ad_pool_lgbm.json")["pooled"]
    return (len(sim) + len(model) == 9 and _SIM_SCORES[0][0] == "max_tanimoto_ecfp4"
            and all(abs(primary[k] - pooled[cell]["mean_auc"]) < 0.001
                    for k, cell in (("A", "seen_same"), ("B", "unseen_same"))))


def _first_year_from_target_ic50():
    """A molecule's first year comes from this target's IC50 records, all of them,
    before the assay filters. Read from the code that fetches and builds the data."""
    for script, line in (
            ("fetch_assay_annotations.py", r'params = \{"target_chembl_id": target_id, "standard_type": "IC50"'),
            ("assay_control.py", r'act = pd\.read_csv\(RAW / "chembl" / f"chembl_\{name\}_IC50_full\.csv"'),
            ("document_split_matched.py", r'chem = ac\.standardize_measurements\(ac\.load_chembl\(name\)\)'),
            ("document_split_matched.py", r'raw_first = chem\.groupby\("inchikey"\)\["year"\]\.min\(\)'),
            ("R26_journal_only.py", r'raw_first = chem\.groupby\("inchikey"\)\["year"\]\.min\(\)')):
        _one_match(f"scripts/{script}", line)
    return True


def _cutoff_coverage_pooled():
    """The 0.35 coverage values pool the molecules of all targets."""
    _one_match("scripts/R1_gate_sweep.py", r'data = \{c: \(np\.concatenate\(v\["sim"\]\), np\.concatenate\(v\["err"\]\)\)')
    _one_match("scripts/R1_gate_sweep.py", r'rec = \{"coverage": float\(inside\.mean\(\)\)')
    return True


def _two_extreme_pool_sets_size():
    """The B training pool at the main seed equals the matched size used by A, B and C."""
    r = load("R30_seed_pool_sizes.json")["per_target"]
    return all(r[n]["seeds"]["42"]["pool"] == r[n]["n_matched"] for n in ("AURKA", "CDK9"))


def _journal_sizes(kind):
    def make():
        mine = load("R26_journal_only.json")["per_target"]
        main_run = load("panel_matched_lgbm.json")["targets"]
        test = {"smaller": lambda a, b: a < b, "equal": lambda a, b: a == b, "larger": lambda a, b: a > b}[kind]
        return str(sum(test(v["n_train"], main_run[t]["n_train"]) for t, v in mine.items()))
    return make


def _journal_all_three():
    r = load("R26_journal_only.json")
    same = load("R28_journal_matched.json")
    return (r["common_targets"]["n"] == r["n_targets"] == same["n_targets"]
            and sorted(r["per_target"]) == same["targets"])


def _jo(cell):
    return load("R26_journal_only.json")["equal_target"][cell]


def _journal_c_above_not_all_documents():
    return _jo("C")["ci"][0] > 0.5 and load("R28_journal_matched.json")["cells"]["C"]["ci"][0] < 0.5


def _r47():
    """The quick-check intervals, only while their point estimates are those of the saved sources."""
    r = load("R47_missing_intervals.json")
    r4, e2b = load("R4_percompound_decomposition.json"), load("E2b_similarity_swap_full.json")
    r28, r14 = load("R28_journal_matched.json"), load("R14_bin_decomposition.json")["counterfactual"]
    jo = {c: r28["cells"][c]["journal_only_auc"] for c in "ABC"}
    full = {c: r28["cells"][c]["auc"] for c in "ABC"}
    pairs = [(r["neighbour_scores"]["levels"][k]["mean"], r4["pooled"][k]) for k in ("auc_own", "auc_other", "auc_any")]
    pairs += [(r["publication_swap"]["auc_random"], e2b["pooled"]["auc_A_sub"]),
              (r["publication_swap"]["auc_without"], e2b["pooled"]["auc_other_only"]),
              (r["journals"]["journals_C_minus_B"]["mean"], jo["C"] - jo["B"]),
              (r["journals"]["all_documents_C_minus_B"]["mean"], full["C"] - full["B"]),
              (r["journals"]["change_B"]["mean"], jo["B"] - full["B"]),
              (r["journals"]["change_C"]["mean"], jo["C"] - full["C"]),
              (r["journals"]["change_A_to_B_drop"]["mean"], (jo["A"] - jo["B"]) - (full["A"] - full["B"])),
              (r["one_factor"]["lower_similarity_share"], r14["range_restriction"]["share_of_drop"]),
              (r["one_factor"]["more_errors_share"], r14["error_floor_elevation"]["share_of_drop"])]
    if any(abs(a - b) > 1e-9 for a, b in pairs):
        raise ValueError("R47 is stale against its sources")
    return r


def _signed_ci(v):
    return f"{v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"


def _includes_zero(ci):
    return ci[0] < 0 < ci[1]


def gen_nb_paired(block, key, side=None):
    """A paired difference with its interval; side = 1 requires the interval above zero."""
    def make():
        v = _r47()[block][key]
        if side == 1 and not v["ci"][0] > 0:
            raise ValueError(f"the text reads {key} as above zero, but its interval no longer is")
        return _signed_ci(v)
    return make


def gen_nb_same_full():
    v = _r47()["neighbour_scores"]["same_minus_full"]
    if max(abs(x) for x in v["ci"]) > 0.02:
        raise ValueError("the same-publication score is no longer within 0.02 of the full AD across its interval")
    return _signed_ci(v)


def gen_nb_other_ci():
    ci = _r47()["neighbour_scores"]["levels"]["auc_other"]["ci"]
    if not ci[0] > 0.5:
        raise ValueError("the other-publication interval no longer lies above 0.5")
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _bands():
    v = load("R4b_e5b_percompound.json")
    b = v["within_band_targets"]
    if abs(b["mean"] - v["pooled"]["within_band"]) > 1e-12:
        raise ValueError("the per-target band values do not give the saved mean")
    return b


def gen_nb_band_ci():
    b = _bands()
    return f"{b['mean']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}]"


def gen_nb_swap_diff():
    return gen_nb_paired("publication_swap", "auc_random_minus_without", side=1)()


def gen_nb_swap_mae_ci():
    w = _r47()["publication_swap"]
    if not w["mae_rise_share_ci"][0] > 0:
        raise ValueError("the rise in error no longer excludes zero")
    return f"[{100 * w['mae_rise_share_ci'][0]:.0f}%, {100 * w['mae_rise_share_ci'][1]:.0f}%]"


def gen_nb_share_ci(key):
    def make():
        lo, hi = _r47()["one_factor"][key]
        return f"[{100 * lo:.0f}%, {100 * hi:.0f}%]"
    return make


def _cf_inconclusive():
    """Both shares have wide intervals and the second includes zero."""
    o = _r47()["one_factor"]
    low, more = o["lower_similarity_ci"], o["more_errors_ci"]
    return _includes_zero(more) and low[1] - low[0] > 0.5 and more[1] - more[0] > 0.5


def _drawn_once():
    """Only condition B is redrawn among the split designs; the others use the one split seed."""
    code = lambda name: (ROOT / "scripts" / name).read_text()
    r25 = code("R25_multiseed_B.py")
    return ("def unseen_for_seed(" in r25 and "seen_cell(" not in r25.replace("unseen_cell(", "")
            and "rng = np.random.default_rng(SEED)\n    rng.shuffle(clusters)" in code("E3_cell_S_audit.py")
            and "random_state=SEED" in code("cut_sensitivity.py") and "random_state=SEED" in code("R26_journal_only.py")
            and len(load("R25_multiseed_B.json")["seeds"]) == 3)


def _by_class():
    r = load("R17_orphan_descriptives.json")["by_class"]
    return r["kinase"], r["non_kinase"]


def _groups_fall():
    return all(g["A"] > g["B"] > g["C"] for g in _by_class())


def _groups_close():
    kin, other = _by_class()
    return all(abs(kin[c] - other[c]) < 0.02 for c in ("A", "B", "C", "drop_AB"))


def _two_biases_opposite():
    """Reinstating filtered molecules lowers the A to B drop; removing shared ones raises it."""
    main_drop = load("R25_multiseed_B.json")["equal_target"]["42"]["A_minus_B"]
    lower = load("R20_prune_reinstatement.json")["drop_A_B_reinstated"]
    higher = load("R27_clean_B_labels.json")["equal_target"]["A_minus_B_clean"]["mean"]
    return lower < main_drop < higher


def _val(artifact, *keys):
    v = load(artifact)
    for k in keys:
        v = v[k]
    return float(v)


def _r4(key):
    return _val("R4_percompound_decomposition.json", "pooled", key)


def _r4b(block, key):
    return _val("R4b_e5b_percompound.json", block, key)


def _same_close_to_full():
    full = _val("panel_ad_pool_lgbm.json", "pooled", "seen_same", "mean_auc")
    return abs(_r4("auc_any") - full) < 0.001 and abs(_r4("auc_own") - full) < 0.01


def _other_a_little_above():
    return 0.5 < _r4("auc_other") < 0.57 and _r4("auc_own") - _r4("auc_other") > 0.05


def _provenance_cap(kind):
    cap = 100 * _r4(f"share_{kind}_ge07")
    full = 100 * _val("R3b_provenance_percompound_full.json", "target_mean", f"{kind}_0.7")
    return abs(full - cap) < 2


def _random_split_ratio():
    e = load("R21_split_provenance.json")["equal_target"]
    s, r = e["scaffold"], e["random"]
    return (abs(s["ratio_ge07"] - r["ratio_ge07"]) < 0.5 and r["own_ge07"] > s["own_ge07"]
            and r["other_ge07"] > s["other_ge07"])


def _group_fewer_errors():
    return (_r4b("pooled_rates", "sub_err_pooled") < _r4b("pooled_rates", "rest_err_pooled")
            and _r4b("pooled", "sub_err") < _r4b("pooled", "rest_err"))


def _ci_text(v):
    return f"{v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"


def r29_mean(block, key):
    return lambda: f"{_val('R29_S2_equal_size.json', block, 'mean_auc', key):.3f}"


def r29_diff(block, key):
    return lambda: _ci_text(load("R29_S2_equal_size.json")[block]["differences"][key])


def r29_retained(block, key):
    return lambda: f"{100 * _val('R29_S2_equal_size.json', block, 'margin_retained', key):.0f}%"


def _r29_interval(block, key):
    return load("R29_S2_equal_size.json")[block]["differences"][key]["ci"]


def _excludes_zero_below(*intervals):
    return all(hi < 0 for lo, hi in intervals)


def _spans_zero(*intervals):
    return all(lo < 0 < hi for lo, hi in intervals)


def _e3_delta(key):
    return load("E3_cell_S_audit.json")["deltas"][key]["ci"]


def _publications_partly_kept():
    k = load("R31_removal_test_counts.json")["summary"]["publications_kept"]
    return k["A"] > k["S"] > k["S2"] > k["B"] == 0


def _swap_all_other_pool():
    w = load("R31_removal_test_counts.json")["summary"]["swap"]
    return w["n_left_out_other_pool_small"] == w["n_left_out"] > 0 and w["n_left_out_same_pool_small"] == 0


def _s2_residual_mostly_four():
    per = load("R2_S_neighbour_shares.json")["per_target"]
    share = {t: v["S2"]["share_ge_07"] for t, v in per.items()}
    named = ("ABL1", "MTOR", "PIK3CD", "SRC")
    e3 = load("E3_cell_S_audit.json")["per_target"]
    at_one = sorted(t for t, v in e3.items() if v["S2"]["tau"] > 0.999)
    return sum(share[t] for t in named) > 0.8 * sum(share.values()) and at_one == sorted(named)


def _swap_also_less_similar():
    pooled = load("E2b_similarity_swap_full.json")["pooled"]
    return pooled["mean_sim_other_only"] < pooled["mean_sim_A_sub"]


def _distance_means_fall():
    p = load("E3_cell_S_audit.json")["pooled"]
    return p["S@0.3"] > p["S"] > p["S@0.5"] and all(
        t.get("S@0.3") and t.get("S@0.5") for t in load("E3_cell_S_audit.json")["per_target"].values())


def _retention(grouping):
    return load("E4_group_means.json")["retention"][grouping]["seen_same"]


def gen_table_s4():
    """SI Table S4, group-mean controls in condition A."""
    two = lambda g: f"{_retention(g):.2f}"
    # E4 computes the distance 0.6 value for groups of at least 5 but does not save it,
    # so that cell comes from R32. Where both save a value, they must agree.
    r32 = load("R32_group_level_checks.json")["retention_min5"]
    for g in ("document", "butina_04", "scaffold"):
        if abs(r32[g]["retention_vs_all_molecules"] - _retention(f"{g}_min5")) > 1e-9:
            raise ValueError(f"Table S4: R32 and E4 disagree for {g}, groups of at least 5")
    broad = f"{r32['butina_06']['retention_vs_all_molecules']:.2f}"
    rows = [("publication average", two("document"), two("document_min5")),
            ("chemical cluster average, distance 0.4", two("butina_04"), two("butina_04_min5")),
            ("chemical cluster average, distance 0.6", two("butina_06"), broad),
            ("average of nearest chemical neighbours", two("knn"), "not applicable"),
            ("random group average, sizes of publications", two("random"), "not applicable"),
            ("Murcko scaffold average", two("scaffold"), two("scaffold_min5"))]
    head = ["| score replaced by | retention, all groups | retention, groups of at least 5 |",
            "|---|---|---|"]
    return "\n".join(head + [f"| {a} | {b} | {c} |" for a, b, c in rows])


def _r32(*keys):
    return _val("R32_group_level_checks.json", *keys)


def gen_residual_ci(cell):
    def make():
        lo, hi = load("R32_group_level_checks.json")["within_publication"][cell]["ci"]
        return f"[{lo:.3f}, {hi:.3f}]"
    return make


def _residual_only_a_clear():
    w = load("R32_group_level_checks.json")["within_publication"]
    return (w["seen_same"]["ci"][0] > 0.5 and all(w[c]["ci"][0] < 0.5 < w[c]["ci"][1]
            for c in ("unseen_same", "unseen_future")))


def gen_kept(grouping):
    return lambda: f"{100 * _r32('retention_min5', grouping, 'molecules_kept'):.0f}%"


def gen_same_retention(grouping):
    return lambda: f"{_r32('retention_min5', grouping, 'retention_vs_same_molecules'):.2f}"


def _same_order_both_ways():
    r = load("R32_group_level_checks.json")["retention_min5"]
    for key in ("retention_vs_all_molecules", "retention_vs_same_molecules"):
        if not r["butina_04"][key] > r["scaffold"][key] > r["document"][key] > r["butina_06"][key]:
            return False
    return all(v["retention_vs_same_molecules"] > v["retention_vs_all_molecules"] for v in r.values())


def _broad_below_publications_ge5():
    r = load("R32_group_level_checks.json")["retention_min5"]
    return all(r["butina_06"][key] < r["document"][key]
               for key in ("retention_vs_all_molecules", "retention_vs_same_molecules"))


def _broad_closest_in_group_count():
    r = load("R32_group_level_checks.json")["retention_min5"]
    gap = {g: abs(r[g]["mean_n_groups"] - r["document"]["mean_n_groups"])
           for g in ("butina_04", "butina_06", "scaffold")}
    return gap["butina_06"] < min(gap["butina_04"], gap["scaffold"])


def _broad_about_publications():
    return abs(_retention("butina_06") - _retention("document")) < 0.02


def _chem_groups_mostly_single():
    r = load("R32_group_level_checks.json")["retention_min5"]
    return all(r[g]["mean_n_groups"] > r["document"]["mean_n_groups"]
               and r[g]["single_molecule_group_share"] > 0.5 for g in ("butina_04", "scaffold"))


def _cluster_at_least_publication():
    r = load("R32_group_level_checks.json")["retention_min5"]
    return (all(_retention(g + end) >= _retention("document" + end)
                for g in ("butina_04", "scaffold") for end in ("", "_min5"))
            and all(r[g]["retention_vs_same_molecules"] >= r["document"]["retention_vs_same_molecules"]
                    for g in ("butina_04", "scaffold")))


def _random_far_below():
    return _retention("document") - _retention("random") > 0.3


def _channel_falls():
    pairs = load("R11_between_publication_channel.json")["paired"]
    return all(pairs[k]["null_ci"][0] > 0 for k in ("A_minus_B", "A_minus_C"))


def _bins():
    d = load("fig_similarity_bins.json")
    if d["edges"] != [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        raise ValueError(f"the similarity groups changed: {d['edges']}")
    return d


def _rates(cell):
    return [b["error_rate"] for b in _bins()["cells"][cell]["bins"]]


def _a_falls_every_step():
    r = _rates("seen_same")
    return all(x > y for x, y in zip(r, r[1:]))


def _bc_fall_overall_not_every_step():
    return all(r[-1] < r[0] and any(x < y for x, y in zip(r, r[1:]))
               for r in (_rates("unseen_same"), _rates("unseen_future")))


def _bc_above_a_everywhere():
    ratios = _bins()["error_floor_ratio_vs_A"]
    return all(v > 1 for c in ("unseen_same", "unseen_future") for v in ratios[c])


def _largest_b_ratio_group():
    ratios = _bins()["error_floor_ratio_vs_A"]["unseen_same"]
    return ratios.index(max(ratios)) == 4


def _mass_moves_down():
    low = {c: _bins()["cells"][c]["bins"][0]["share_of_compounds"]
           for c in ("seen_same", "unseen_same", "unseen_future")}
    return low["unseen_same"] > 0.5 and low["unseen_future"] > 0.5 and low["seen_same"] < 0.15


def _within(cell="unseen_same"):
    return load("R33_bins_within_target.json")["minus_A"][cell]


def gen_within(i, part):
    """One similarity group of the within-target B minus A comparison."""
    def make():
        r = _within()[i]
        if part == "n":
            return str(r["n_targets"])
        return f"{r['mean']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
    return make


def _within_middle_above_zero(cell):
    return all(r["ci"] is not None and r["ci"][0] > 0 for r in _within(cell)[1:5])


def _xpub():
    return {t: v["auc_crossdoc_label"] for t, v in load("E6_noise_floor.json")["crossdoc_labels"].items()}


def _xpub_named(place_from_top, name):
    """A target named as one of the two highest or lowest must still be one."""
    def make():
        order = sorted(_xpub(), key=lambda t: -_xpub()[t])
        group = order[:2] if place_from_top else order[-2:]
        if name not in group:
            raise ValueError(f"{name} is no longer among the two {'highest' if place_from_top else 'lowest'}")
        return name
    return make


def _oracle(cell, *keys):
    v = load("R15_oracle_centering.json")["cells"][cell]
    for k in keys:
        v = v[k]
    return float(v)


def _oa():
    """Condition A treated like B and C, and the paired drops from A."""
    r = load("R15_oracle_centering.json")
    return r["condition_A"], r["paired_drops"], r["cells"]


def gen_oa_auc(key, pooled=False):
    def make():
        a = _oa()[0]
        return f"{(a['compound_pooled'] if pooled else a)[key]:.3f}"
    return make


def gen_oa_drop(step, kind, with_ci):
    def make():
        v = _oa()[1][step][kind]
        return f"{v['mean']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" if with_ci else f"{v['mean']:.3f}"
    return make


def _oa_stay_below():
    a, drops, cells = _oa()
    return (all(cells[c]["auc_centered"] < a["auc_centered"] and
                cells[c]["compound_pooled"]["auc_centered"] < a["compound_pooled"]["auc_centered"]
                for c in ("unseen_same", "unseen_future"))
            and all(drops[s]["offsets_removed"]["ci"][0] > 0 for s in ("A_to_B", "A_to_C")))


def _oa_ac_smaller():
    d = _oa()[1]["A_to_C"]
    return d["offsets_kept"]["mean"] - d["offsets_removed"]["mean"] > 0.03


def _oa_ab_little():
    d = _oa()[1]["A_to_B"]
    return abs(d["offsets_kept"]["mean"] - d["offsets_removed"]["mean"]) < 0.02


def _r48():
    r = load("R48_review_checks.json")
    pool = load("panel_ad_pool_lgbm.json")
    e7 = load("E7_permutation_null.json")
    own = pool["pooled"]["unseen_same"]["mean_auc_nweighted"] - pool["pooled"]["unseen_future"]["mean_auc_nweighted"]
    sh = r["shuffle_within_publications"]
    if (abs(r["B_to_C_size_weighted"]["own_sizes_each_condition"] - own) > 1e-9
            or sh["n_below_line"] != e7["n_below_045"] or sh["n_pairs"] != len(e7["results"])
            or sorted(sh["marked"]) != sorted(k for k, v in e7["results"].items()
                                               if v["obs_auc"] < sh["line"] and v["p_fdr"] < sh["alpha"])):
        raise ValueError("R48 is stale against its sources")
    return r


def _rv_within(t):
    return _r48()["within_largest_publication_B"][t]


def _rv_mark(key):
    return _r48()["shuffle_within_publications"]["marked"][key]


def _rv_reverse():
    return all(_rv_within(t)["auc"] < 0.45 for t in ("AURKA", "CDK9"))


def _rv_two_below():
    out = []
    for k in ("AURKA_unseen_same", "CDK9_unseen_same"):
        v = _rv_mark(k)
        out.append(v["side"] == "below" and v["auc"] < v["range"][0] and abs(v["shuffle_mean"] - 0.5) < 0.02)
    return all(out)


def _rv_four():
    return sorted(_r48()["shuffle_within_publications"]["marked"]) == [
        "AURKA_unseen_same", "CDK4_unseen_future", "CDK9_unseen_same", "THROMBIN_unseen_future"]


def _rv_thrombin():
    v = _rv_mark("THROMBIN_unseen_future")
    return v["side"] == "below" and v["range"][1] < 0.5 and v["range"][0] - v["auc"] < 0.02


def _rv_cdk4():
    v = _rv_mark("CDK4_unseen_future")
    return v["side"] == "above" and v["auc"] > v["range"][1]


def gen_rv_auc(t):
    return lambda: f"{_rv_within(t)['auc']:.3f}"


def gen_rv_obs(key):
    return lambda: f"{_rv_mark(key)['auc']:.3f}"


def gen_rv_range(key):
    return lambda: f"{_rv_mark(key)['range'][0]:.3f} to {_rv_mark(key)['range'][1]:.3f}"


def _wb():
    return _r48()["B_to_C_size_weighted"]


def gen_wb(name):
    def make():
        if name == "own":
            return f"{_wb()['own_sizes_each_condition']:.3f}"
        v = _wb()["same_weight_in_both"][name]
        return f"{v['drop']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]"
    return make


def gen_wb_about():
    drops = [v["drop"] for v in _wb()["same_weight_in_both"].values()]
    shown = {f"{x:.2f}" for x in drops}
    if len(shown) != 1 or min(drops) - _wb()["own_sizes_each_condition"] < 0.01:
        raise ValueError("the shared-weight drops no longer round to one value above the printed one")
    return shown.pop()


def _wb_depends():
    sides = [v["ci"][0] > 0 for v in _wb()["same_weight_in_both"].values()]
    return any(sides) and not all(sides)


def _oracle_schemes_disagree():
    out = []
    for c in ("unseen_same", "unseen_future"):
        equal = _oracle(c, "auc_centered") - _oracle(c, "auc_raw")
        pooled = _oracle(c, "compound_pooled", "auc_centered") - _oracle(c, "compound_pooled", "auc_raw")
        out.append(equal * pooled < 0)
    return all(out)


def _oracle_far_below_a():
    a = load("panel_ad_pool_lgbm.json")["pooled"]["seen_same"]["mean_auc"]
    values = [_oracle(c, *k) for c in ("unseen_same", "unseen_future")
              for k in (("auc_raw",), ("auc_centered",), ("compound_pooled", "auc_raw"),
                        ("compound_pooled", "auc_centered"))]
    return max(values) < a - 0.05


def _e1():
    return load("E1_matched_composition.json")


def _matching_range_lines():
    src = (ROOT / "scripts" / "E1_matched_composition.py").read_text()
    return (src.count("np.quantile(all_sims, 0.02), np.quantile(all_sims, 0.98)") == 2
            and 'pooled["sim"].quantile(0.02), pooled["sim"].quantile(0.98)' in src)


def _matching_equalises_error_counts():
    src = (ROOT / "scripts" / "E1_matched_composition.py").read_text()
    return ("min_pos[b] = min(min_pos[b], int((m & errs).sum()))" in src
            and "cap = min_pos[b] if is_err else min_neg[b]" in src)


def _cf(kind):
    return float(load("R14_bin_decomposition.json")["counterfactual"][kind]["share_of_drop"])


def _binned_b_above_unbinned():
    return load("R14_bin_decomposition.json")["binned_auc"]["B"] > _e1()["raw"]["AUCs"]["unseen_same"]["compound"]


def _largest_ratios_are_top_groups():
    ratios = load("fig_similarity_bins.json")["error_floor_ratio_vs_A"]["unseen_same"]
    return set(sorted(range(len(ratios)), key=lambda i: -ratios[i])[:3]) == {3, 4, 5}


def _score_models_same_inputs():
    """The main model and the three score models build their inputs the same way."""
    main_fit = (ROOT / "scripts" / "document_split_matched.py").read_text()
    scores = [(ROOT / "scripts" / n).read_text() for n in ("E8b_model_scores_full.py", "E8b_conformal_oof.py")]
    call = "X, _ = make_features(df, radii=(2, 3))"
    return "Xtr, _ = make_features(train, radii=(2, 3))" in main_fit and all(call in t for t in scores)


def _conformal_tree_counts_agree():
    found = {_one_match("scripts/E8b_conformal_oof.py", rf"{name} = lgb\.LGBMRegressor\(n_estimators=(\d+),")
             for name in ("mk", "main")}
    return len(found) == 1


_SIM_SCORES = (("max_tanimoto_ecfp4", "Max-Tanimoto ECFP4 (primary)"), ("knn5_mean_ecfp4", "kNN-5 mean ECFP4"),
               ("knn10_mean_ecfp4", "kNN-10 mean ECFP4"), ("max_tanimoto_ecfp6", "Max-Tanimoto ECFP6"),
               ("max_tanimoto_maccs", "Max-Tanimoto MACCS"), ("n_neighbors_gt04", "Neighbour count > 0.4"))
_MODEL_SCORES = (("rf_tree_variance", "Random-forest tree variance"), ("lgb_bag_variance", "Bagged-LightGBM variance"),
                 ("conformal_width_oof", "Split-conformal width (OOF)"))


def _sim_scores():
    return load("ad_metric_breadth.json")["metrics"]


def _model_scores():
    return load("R8_table7_uq_ci.json")["scores"]


def gen_score_table():
    """SI Table S5, the nine reliability scores. A drop is A minus B, taken before rounding."""
    rows = ["| score | A | B | C | drop A to B |", "|---|---|---|---|---|"]
    for key, label in _SIM_SCORES:
        v = _sim_scores()[key]
        rows.append(f"| {label} | {v['A']:.3f} | {v['B']:.3f} | {v['C']:.3f} | {v['A'] - v['B']:+.3f} |")
    for key, label in _MODEL_SCORES:
        v = _model_scores()[key]
        cells = [f"{v[c]['mean']:.3f} [{v[c]['ci'][0]:.3f}, {v[c]['ci'][1]:.3f}]" for c in "ABC"]
        rows.append(f"| {label} | " + " | ".join(cells) + f" | {v['drop_AB']['mean']:+.3f} |")
    return "\n".join(rows)


def _all_nine():
    """(A, B, C) means of all nine scores."""
    sim = [tuple(_sim_scores()[k][c] for c in "ABC") for k, _ in _SIM_SCORES]
    model = [tuple(_model_scores()[k][c]["mean"] for c in "ABC") for k, _ in _MODEL_SCORES]
    return sim, model


def _nine_fall():
    sim, model = _all_nine()
    return len(sim) + len(model) == 9 and all(a > b for a, b, _ in sim + model)


def _sim_c(pick):
    return lambda: f"{pick(c for _, _, c in _all_nine()[0]):.3f}"


def _model_above_chance(cell):
    return all(_model_scores()[k][cell]["ci"][0] > 0.5 for k, _ in _MODEL_SCORES)


def _models_weakly_above_chance_c():
    """All three model-based scores have C intervals above 0.5 and means below 0.6."""
    return _model_above_chance("C") and all(_model_scores()[k]["C"]["mean"] < 0.6 for k, _ in _MODEL_SCORES)


def _model_drops_clear():
    return all(_model_scores()[k]["drop_AB"]["ci"][0] > 0 for k, _ in _MODEL_SCORES)


def _b_to_c_pattern():
    sim, model = _all_nine()
    return all(c < b - 0.05 for _, b, c in sim) and all(abs(c - b) < 0.025 for _, b, c in model)


def _forest_above_ad_means():
    forest, ad = _model_scores()["rf_tree_variance"], _sim_scores()["max_tanimoto_ecfp4"]
    gaps = {c: forest[c]["mean"] - ad[c] for c in "ABC"}
    return all(g > 0 for g in gaps.values()) and min(gaps, key=gaps.get) == "B" and max(gaps, key=gaps.get) == "C"


def _forest_gap(cell):
    return load("R34_forest_vs_ad.json")["cells"][cell]


def gen_forest_ci(cell):
    def make():
        lo, hi = _forest_gap(cell)["ci"]
        return f"[{lo:+.3f}, {hi:+.3f}]"
    return make


def _forest_pattern():
    """Above zero in A and C, includes zero in B, drawn the same number of times as the score intervals."""
    same_draws = load("R34_forest_vs_ad.json")["n_boot"] == load("R8_table7_uq_ci.json")["n_boot"]
    return (same_draws and _forest_gap("A")["ci"][0] > 0 and _forest_gap("C")["ci"][0] > 0
            and _forest_gap("B")["ci"][0] < 0 < _forest_gap("B")["ci"][1])


def _lev(cell, metric="leverage"):
    return load("R22_descriptor_ad.json")["equal_target"][cell][metric]


def _descriptors_are_model_inputs():
    src = (ROOT / "src" / "btkml" / "features.py").read_text()
    block = src[src.index("DESCRIPTOR_COLUMNS = ["):src.index("]", src.index("DESCRIPTOR_COLUMNS = ["))]
    return re.findall(r'"([a-z0-9_]+)"', block) == load("R22_descriptor_ad.json")["descriptors"]


def _descriptor_anchor():
    panel = load("panel_ad_pool_lgbm.json")["pooled"]
    return all(abs(_lev(c, "max_tanimoto")["auc"] - panel[k]["mean_auc"]) < 1e-4
               for c, k in (("A", "seen_same"), ("B", "unseen_same"), ("C", "unseen_future")))


def _two_descriptor_scores_agree():
    return all(abs(_lev(c)["auc"] - _lev(c, "mahalanobis")["auc"]) < 0.0005
               and f"{_lev(c)['auc']:.3f}" == f"{_lev(c, 'mahalanobis')['auc']:.3f}" for c in "ABC")


def _descriptor_weak_in_a():
    return 0.5 < _lev("A")["ci"][0] and _lev("A")["ci"][1] < _lev("A", "max_tanimoto")["ci"][0] and _descriptor_anchor()


def _descriptor_means_fall_intervals_overlap():
    a, b, c = _lev("A"), _lev("B"), _lev("C")
    return a["auc"] > b["auc"] > c["auc"] and a["ci"][0] < b["ci"][1] and a["ci"][0] < c["ci"][1]


def gen_fingerprint_bits():
    n_bits = int(_one_match("src/btkml/features.py", r"^                  n_bits: int = (\d+), use_maccs"))
    radii = _one_match("src/btkml/features.py", r"^def make_features\(df: pd\.DataFrame, radii: tuple\[int, \.\.\.\] = \(([0-9, ]+)\),")
    maccs = int(_one_match("src/btkml/features.py", r"block = np\.zeros\(\(len\(smiles\), (\d+)\), dtype=np\.uint8\)"))
    return f"{len(radii.split(',')) * n_bits + maccs:,}"


def _desc_drop(name, metric="leverage"):
    return load("R35_descriptor_drops.json")["drops"][metric][name]


def gen_desc_drop(name):
    def make():
        return _ci_text(_desc_drop(name))
    return make


def _mahalanobis_drops_same():
    return all(_ci_text(_desc_drop(n)) == _ci_text(_desc_drop(n, "mahalanobis"))
               for n in ("A_minus_B", "A_minus_C"))


def _claims():
    return load("R36_text_claim_checks.json")


def _mostly_within_one_publication():
    return all(v["pairs_inside_largest"] > 0.8 for v in _claims()["two_targets"].values())


def _first_shuffle():
    return load("E7_permutation_null.json")


def _expected_mostly_from_observed_low():
    """In the within-publication shuffle, the pairs already below the line supply most of the expected count."""
    r = _first_shuffle()["results"].values()
    total = sum(v["p_lt045"] for v in r)
    return sum(v["p_lt045"] for v in r if v["obs_auc"] < 0.45) > 0.7 * total


def _second_shuffle():
    return load("R24_resampling_diagnostics.json")["block_permutation"]


def _second_fewer_in_a_and_b():
    cells = _second_shuffle()["per_cell"]
    return all(cells[c]["observed_below"] < cells[c]["expected_below_block_null"] for c in ("seen_same", "unseen_same"))


def _second_c_close():
    c = _second_shuffle()["per_cell"]["unseen_future"]
    return abs(c["observed_below"] - c["expected_below_block_null"]) < 1


def _two_below_line():
    r = _first_shuffle()["results"]
    return all(r[f"{t}_unseen_same"]["obs_auc"] < 0.45 for t in ("AURKA", "CDK9"))


def _line_range(cell):
    r = load("R37_below_line_ranges.json")
    return r["total"] if cell == "total" else r["cells"][cell]


def gen_line_range(cell):
    return lambda: f"{_line_range(cell)['low']} to {_line_range(cell)['high']}"


def _ranges_pattern():
    """A and the total fall under their ranges, B only just under, C inside."""
    a, b, c, t = (_line_range(k) for k in ("seen_same", "unseen_same", "unseen_future", "total"))
    return (a["observed"] < a["low"] and t["observed"] < t["low"] and b["low"] - b["observed"] == 1
            and c["low"] <= c["observed"] <= c["high"])


def _gc():
    return load("R38_gate_checks.json")


def gen_gc(*keys, fmt="{:.3f}"):
    """A value from the saved gate and calibration checks."""
    return lambda: fmt.format(_val("R38_gate_checks.json", *keys))


def gen_gap_at(cut, cell):
    return lambda: _ci_text(_gc()["per_target_gap"][cut][cell])


def _calib(cell):
    return [v[cell] for v in _gc()["calibration_splits"].values()]


def gen_calib_sum(cell, key):
    return lambda: f"{sum(v[key] for v in _calib(cell)):,}"


def gen_calib_median(cell, end):
    return lambda: f"{end(v['eval_n_in_median'] for v in _calib(cell)):g}"


def gen_calib_n(cell, i):
    return lambda: f"{_calib(cell)[0]['eval_n_in_range'][i]:,}"


def gen_calib_median42(cell):
    return lambda: f"{_calib(cell)[0]['eval_n_in_median']:g}"


def _both_sides_everywhere():
    n = len(load("R38_gate_checks.json")["per_target_gap"]["0.35"])
    return n == 3 and all(v["n_targets"] == load("R17_orphan_descriptives.json")["n_targets"]
                          for v in _gc()["per_target_gap"]["0.35"].values())


def _bc_signs_opposite():
    g, p = _gc()["per_target_gap"]["0.35"], _gc()["pooling"]
    return all(g[c]["mean"] * p[c]["pooled_gap"] < 0 and g[c]["ci"][0] < 0 < g[c]["ci"][1] for c in "BC")


def _b_rmse_order():
    p = _gc()["pooling"]
    return (p["B"]["rmse"]["pooled"] > p["C"]["rmse"]["pooled"]
            and p["B"]["rmse"]["equal_target"] < p["C"]["rmse"]["equal_target"]
            and p["B"]["rmse_without_top"]["pooled"] < p["C"]["rmse_without_top"]["pooled"])


def _b_sign_not_from_size_weight():
    g = _gc()["per_target_gap"]["0.35"]
    return g["B"]["weighted_by_target_size"] < 0 < _gc()["pooling"]["B"]["pooled_gap"]


def _c_sign_with_size_weight():
    g = _gc()["per_target_gap"]["0.35"]["C"]
    return g["weighted_by_target_size"] < 0 < g["mean"] and _gc()["pooling"]["C"]["pooled_gap"] < 0


def _strict_b_below_zero():
    return all(_gc()["per_target_gap"][c]["B"]["ci"][1] < 0 for c in ("0.6", "0.7"))


def _strict_c_only_07():
    g = _gc()["per_target_gap"]
    return g["0.6"]["C"]["ci"][0] < 0 < g["0.6"]["C"]["ci"][1] and g["0.7"]["C"]["ci"][1] < 0


def _a_always_feasible():
    r = load("R10_calibrated_gate.json")
    return r["robustness_ranges"]["A"]["n_feasible_range"] == [r["n_splits"]] * 2


def _b_table_is_top():
    r = load("R10_calibrated_gate.json")
    return r["results"]["B"]["optimism_err_in"] == r["robustness_ranges"]["B"]["optimism_range"][1]


def _b_optimism_positive_every_seed():
    return all(v["optimism_mean"] > 0 for v in _calib("B"))


def _one_target_skipped_b():
    return _gc()["targets_skipped_in_calibration"] == {"A": [], "B": ["MTOR"], "C": []}


def _b_gap_reaches_low():
    return _gc()["per_target_gap"]["0.35"]["B"]["ci"][0] < -0.1


def _three_explain_part():
    b = _gc()["pooling"]["B"]
    before = b["pooled_gap"] - _gc()["per_target_gap"]["0.35"]["B"]["mean"]
    after = b["pooled_gap_without_top"] - b["per_target_gap_without_top"]
    return 0.5 * abs(before) < abs(after) < abs(before)


def _a_keeps_limit():
    r = load("R10_calibrated_gate.json")
    return r["results"]["A"]["evaluation_half"]["err_in"] <= r["target_inside_error"] == 0.15


def _a_gate_works():
    pooled = load("R1_gate_threshold_sweep.json")["0.35"]["seen_same"]
    return (load("R17_orphan_descriptives.json")["gate_gap_035"]["seen_same"]["ci"][1] < 0
            and pooled["prev_in"] < pooled["prev_out"] and pooled["rmse_in"] < pooled["rmse_out"])


def _many_targets_small():
    g = _gc()["per_target_gap"]
    return all(g[c][n]["targets_few_in"] >= g[c][n]["n_targets"] / 6 for c in ("0.6", "0.7") for n in "BC")


def _strict_loses_most():
    r = load("R1_gate_threshold_sweep.json")
    return all(r[c][cell]["coverage"] < 0.5 for c in ("0.6", "0.7") for cell in ("unseen_same", "unseen_future"))


def _strict_error_not_carried():
    r = load("R1_gate_threshold_sweep.json")["0.7"]
    return all(r[c]["prev_in"] > 1.5 * r["seen_same"]["prev_in"] for c in ("unseen_same", "unseen_future"))


def _same_pattern_every_seed():
    r = load("R10_calibrated_gate.json")
    return all(v["A"]["n_feasible"] == r["n_splits"] and abs(v["A"]["optimism_err_in"]) < 0.02
               and all(v[c]["n_feasible"] < r["n_splits"] and v[c]["optimism_err_in"] > 0.05 for c in "BC")
               for v in r["robustness_per_seed"].values())


def _bc_small_share():
    r = load("R10_calibrated_gate.json")["robustness_ranges"]
    return all(r[c]["eval_coverage_range"][1] < 0.05 for c in "BC")


def gen_cov_range(cell, i):
    def make():
        r = load("R10_calibrated_gate.json")["robustness_ranges"][cell]
        return f"{100 * r['eval_coverage_range'][i]:.1f}%"
    return make


def _a_both_sides():
    v = _gc()["calibration_splits"]["42"]["A"]
    return 0 < v["n_delivered_within_limit"] < v["n_feasible"]


_AD_COND = ("seen_same", "unseen_same", "unseen_future")


def _ws(cell, calibrated=False):
    key = "whole_set_sweep_calibrated_targets" if calibrated else "whole_set_sweep"
    return load("R38_gate_checks.json")[key][cell]


def _ws_both(cell):
    """The sweep on all targets and on the targets the splits use."""
    return [_ws(cell), _ws(cell, True)]


def _ws_all_scored():
    return all(v["n_cutoffs_scored"] == _ws("A")["n_cutoffs_scored"]
               and v["highest_cutoff_scored"] == _ws("A")["highest_cutoff_scored"]
               for c in "ABC" for v in _ws_both(c))


def _ws_c_none():
    return _ws_all_scored() and all(not v["meeting_limit"] for v in _ws_both("C"))


def _ws_b_top_only():
    return _ws_all_scored() and all([r["cutoff"] for r in v["meeting_limit"]] == [v["highest_cutoff_scored"]]
                                    for v in _ws_both("B"))


def _ws_same_cutoffs():
    return all([r["cutoff"] for r in _ws(c)["meeting_limit"]] == [r["cutoff"] for r in _ws(c, True)["meeting_limit"]]
               for c in "ABC")


def gen_ws(cell, row, key, show):
    """A value of the whole-set sweep; row is "first" (lowest passing cutoff), "lowest" (share) or "top"."""
    def make():
        v = _ws(cell)
        if row == "lowest":
            r = v["lowest_share"]
        else:
            r = min(v["meeting_limit"], key=lambda x: x["cutoff"])
        return show(r[key])
    return make


def _ws_a_all_above_first():
    """In A every grid cutoff from the lowest passing one up to the top passes, on both sets of targets."""
    for v in _ws_both("A"):
        cuts = sorted(r["cutoff"] for r in v["meeting_limit"])
        step = (v["highest_cutoff_scored"] - 0.2) / (v["n_cutoffs_scored"] - 1)
        if len(cuts) != round((v["highest_cutoff_scored"] - cuts[0]) / step) + 1:
            return False
    return _ws_all_scored()


def _seeds_together(cell):
    return load("R38_gate_checks.json")["calibration_across_seeds"][cell]


def _b_passes_only_at_top():
    b, c = _seeds_together("B"), _seeds_together("C")
    top = _ws("B")["highest_cutoff_scored"]
    return (_ws_b_top_only() and b["cutoffs_passing_on_both_halves"] == [top] * b["n_within_limit"]
            and b["n_within_limit"] > 0 and not c["cutoffs_passing_on_both_halves"])


def _misses_mostly_certain():
    certain = lambda c: _seeds_together(c)["n_cutoff_fails_on_whole_set"] / _seeds_together(c)["n_missed"]
    return certain("B") > 0.5 and certain("C") == 1


def _same_score_equal_for_most():
    """The two scores are equal where the own-publication neighbour is clearly closest, given one training set."""
    line = "tr = tr.sample(n=min("
    same_training = all(line in (ROOT / "scripts" / f).read_text() and "seen_cell(" in (ROOT / "scripts" / f).read_text()
                        for f in ("R4_percompound.py", "R4d_swap_percompound.py"))
    return same_training and load("R4d_swap_percompound.json")["groups"]["owncloser"]["share"] > 0.5


def _no_cell_excess():
    d = _second_shuffle()
    rows = list(d["per_cell"].values()) + [d["total"]]
    return len(d["per_cell"]) == 3 and all(r["observed_below"] <= r["expected_below_block_null"] for r in rows)


def _ad_intervals(cond):
    """Target-level (R12) and hierarchical (pooled) intervals of the equal-weight LightGBM AD AUC."""
    return (load("R12_model_rows.json")["models"]["lgbm"]["cells"][cond]["ci"],
            load("panel_ad_pool_lgbm.json")["pooled"][cond]["cluster_ci"])


def _ab_above_chance():
    return all(lo > 0.5 for c in _AD_COND[:2] for lo, _ in _ad_intervals(c))


def _c_includes_chance():
    return all(lo < 0.5 < hi for lo, hi in _ad_intervals("unseen_future"))


def _t1(step, how):
    return load("R13_table2_deltas.json")["cells"][f"{step}|{how}"]


_T1_WAYS = ("equal", "nweighted", "compound")


def _pub_step_excludes_zero():
    return all(_t1("A->B", w)["ci"][0] > 0 for w in _T1_WAYS)


def _time_step_smaller():
    return all(0 < _t1("B->C", w)["delta"] < _t1("A->B", w)["delta"] for w in _T1_WAYS)


def _time_step_zero():
    has_zero = {w: _t1("B->C", w)["ci"][0] < 0 < _t1("B->C", w)["ci"][1] for w in _T1_WAYS}
    return has_zero == {"equal": False, "nweighted": True, "compound": True}


def _publication_drop_in_every_check():
    """Every row of main Table 2 keeps the AD AUC lower in B than in A."""
    if not _noise_a_above_b():
        raise ValueError("AD AUC is not higher in A than in B at both noise-scaled limits")
    gen_cut_claims()        # raises if the A to B interval reaches zero at any time cutoff
    limits = load("manuscript_audit.json")["A6_threshold_deltas"]
    journal = load("R28_journal_matched.json")["journal_minus_all_document"]
    back = load("R20_prune_reinstatement.json")
    return (all(limits[k]["delta"] > 0 for k in ("0.5", "1.0", "1.5"))
            and _families_drop() and _seed_drops_above_zero() and _clean_drop_holds() and _groups_fall()
            and journal["A_to_B_step_journal_only"] > 0 and back["drop_A_B_reinstated"] > 0)


def _s2_keeps_about_half():
    kept = load("R29_S2_equal_size.json")["all"]["margin_retained"]
    return all(0.45 <= kept[k] <= 0.55 for k in ("S2 of A_full", "S2 of A_equal"))


def _cm(cell, key):
    """The five seeds of one condition taken together (R38)."""
    return load("R38_gate_checks.json")["calibration_across_seeds"][cell][key]


def gen_cm(cell, key, show):
    return lambda: show(_cm(cell, key))


def gen_cm_seed(cell, i):
    return lambda: f"{_cm(cell, 'seed_mean_eval_err_in_range')[i]:.3f}"


def _cm_a_often_missed():
    return _cm("A", "n_missed") > 0.5 * _cm("A", "n_feasible") and \
        _cm("A", "n_within_limit") + _cm("A", "n_missed") == _cm("A", "n_feasible")


def _cm_by_much_less():
    """The typical miss in A is under 2 points, and at least five times smaller than in B and C."""
    a = _cm("A", "miss_excess_median")
    return a < 0.02 and all(_cm(c, "miss_excess_median") > max(0.05, 5 * a) for c in "BC")


def _cm_a_close_to_limit():
    return abs(_cm("A", "large_error_share_without_cutoff") - 0.15) < 0.01 and \
        all(_cm(c, "large_error_share_without_cutoff") > 0.3 for c in "BC")


def _cm_one_seed_above():
    return _cm("A", "n_seeds_mean_above_limit") == 1


def _strict_change(cut, cell):
    return load("R38_gate_checks.json")["gap_change_from_035"][cut][cell]


def gen_strict_change(cut, cell):
    return lambda: _ci_text(_strict_change(cut, cell))


def _strict_all(cell, test):
    return all(test(_strict_change(cut, cell)) for cut in ("0.6", "0.7"))


def _strict_c_better():
    return _strict_all("C", lambda v: v["ci"][1] < 0)


def _strict_b_not_shown():
    # No direction is claimed for B: it depends on targets with few molecules on a side.
    return _strict_all("B", lambda v: v["ci"][0] < 0 < v["ci"][1])


def _strict_a_less():
    return _strict_all("A", lambda v: v["ci"][0] > 0)


def _r46():
    """The data notes, only while their rules and panel are those of the main script."""
    r = load("R46_data_notes.json")
    code = (ROOT / "scripts" / "document_split_panel.py").read_text()
    limit = lambda pattern: int(re.findall(pattern, code)[0])
    want = {"min_records": limit(r'"--min-ic50", type=int, default=(\d+)'),
            "min_train": limit(r"if n_match < (\d+):"),
            "min_test": limit(r"if len\(te\) < (\d+) or"),
            "min_publications": limit(r'te\["doc_id"\]\.nunique\(\) < (\d+)')}
    if (r["rules"] != want or r["qualified"] != len(load("panel_matched_lgbm.json")["targets"])
            or r["candidates"] != len(load("target_registry.json"))
            or r["candidates"] != r["qualified"] + len(r["not_downloaded"]) + len(r["too_few_records"])
            + len(r["failed_split_rules"])):
        raise ValueError("R46 is stale or does not add up")
    return r


def _ar_no_response():
    registry = load("target_registry.json")
    return (_r46()["not_downloaded"] == {"AR": "no response"}
            and registry["AR"].get("error") == "no response" and not registry["AR"].get("target_chembl_id"))


def _failed():
    """The failed targets: all but one lack training molecules; that one lacks only future test molecules."""
    failed = _r46()["failed_split_rules"]
    train = [t for t, v in failed.items() if v["train_too_small"]]
    other = [t for t, v in failed.items() if not v["train_too_small"]]
    if len(other) != 1:
        raise ValueError("the text names one target that failed on a test set only")
    v = failed[other[0]]
    if (v["test_sets_too_small"] != ["unseen_future"]
            or v["test_sets"]["unseen_future"]["n"] >= _r46()["rules"]["min_test"]):
        raise ValueError("that target no longer fails on its number of future test molecules alone")
    return train, other[0]


def _ties_take_first_in_file():
    return all(v["tied"] > 0 and v["tied"] == v["tied_taking_first_in_file"] for v in _r46()["ties"].values())


def _tie(key):
    return _r46()["ties"]["learning_period"][key]


def _cs():
    """The range-matched comparison by target, only while it matches the saved means."""
    r = load("R4b_e5b_percompound.json")
    v = r["range_matched_targets"]
    for side in ("same", "other"):
        if (len(v[side]) != v[f"n_{side}"]
                or abs(sum(v[side].values()) / len(v[side]) - r["pooled"][f"auc_{side}_cs"]) > 1e-12):
            raise ValueError("the per-target values do not give the saved range-matched means")
    return v


def _cs_sets_differ():
    v = _cs()
    return set(v["same"]) != set(v["other"]) and v["n_both"] == len(set(v["same"]) & set(v["other"]))


def _restricted_keeps_more():
    ordered = (_r4b("pooled", "auc_same_cs") > _r4b("pooled", "auc_other_cs")
               and _r4b("pooled", "auc_other_cs") < 0.55)
    return ordered and _cs()["difference_ci"][0] > 0     # also on the targets both scores cover


def gen_r8_drop_ci(score):
    def make():
        ci = load("R8_table7_uq_ci.json")["scores"][score]["drop_AB"]["ci"]
        return f"[{ci[0]:.3f}, {ci[1]:.3f}]"
    return make


def _calibrated_cutoff_often_fails():
    """In B and C a cutoff is found in fewer splits than in A, and found ones usually miss the limit."""
    seeds = load("R38_gate_checks.json")["calibration_splits"].values()
    total = lambda cell, key: sum(v[cell][key] for v in seeds)
    return all(total(c, "n_feasible") < total("A", "n_feasible")
               and total(c, "n_delivered_within_limit") < 0.25 * total(c, "n_feasible") for c in "BC")


def _rdkit_style(version):
    year, month, patch = version.split(".")        # RDKit writes 2026.03.6
    return f"{year}.{int(month):02d}.{patch}"


def _removal_results():
    return load("E3_cell_S_audit.json")["per_target"]


def _names(names, expected):
    names = sorted(names)
    if len(names) != expected or len(names) < 2:
        raise ValueError(f"{len(names)} names, expected {expected}")
    return ", ".join(names[:-1]) + " and " + names[-1]


def gen_list_panel_s():
    return _names(_removal_results(), load("E3_cell_S_audit.json")["n_targets"])


def gen_list_panel_swap():
    swap = load("E2b_similarity_swap_full.json")
    return _names(swap["targets"], len(swap["per_target"]))


def gen_list_s2_threshold_one():
    """Targets where the S2 similarity threshold search ends at its upper end."""
    hit = [t for t, v in _removal_results().items() if v["S2"]["tau"] >= 0.999]
    return _names(hit, len(hit))


def _s2_shares():
    per = _removal_results()
    return {t: v["S2"]["n_train"] / v["n_match"] for t, v in per.items()}


def gen_s2_n_short():
    """Targets where S2 trained on fewer molecules than the matched size. The
    count must agree with the one R29 used to pick the targets it refit."""
    n = sum(x < 1 for x in _s2_shares().values())
    if n != load("R29_S2_equal_size.json")["n_affected"]:
        raise ValueError("E3 and R29 disagree on the number of short S2 targets")
    return str(n)


def gen_s2_size_mean():
    return f"{100 * statistics.mean(_s2_shares().values()):.0f}%"


def gen_s2_size_lowest():
    return f"{100 * min(_s2_shares().values()):.0f}%"


def gen_s2_size_lowest_target():
    shares = _s2_shares()
    return min(shares, key=shares.get)


GENERATED = {"TABLE_S1": gen_table_s1,
             "LIST_NOT_DECLINING_AB": gen_list_not_declining_ab,
             "FILTER_MIN_HEAVY": gen_setting("MIN_HEAVY_ATOMS"),
             "FILTER_MAX_HEAVY": gen_setting("MAX_HEAVY_ATOMS"),
             "FILTER_MIN_MW": gen_setting("MIN_MW"),
             "FILTER_MAX_MW": gen_setting("MAX_MW"),
             "LIST_PANEL_S": gen_list_panel_s,
             "LIST_PANEL_SWAP": gen_list_panel_swap,
             "LIST_S2_THRESHOLD_ONE": gen_list_s2_threshold_one,
             "S2_N_SHORT": gen_s2_n_short,
             "S2_SIZE_MEAN": gen_s2_size_mean,
             "S2_SIZE_LOWEST": gen_s2_size_lowest,
             "S2_SIZE_LOWEST_TARGET": gen_s2_size_lowest_target,
             # eligibility limits and caps, read from the lines that apply them
             "PANEL_MIN_RECORDS": gen_code("document_split_panel.py", r'"--min-ic50", type=int, default=(\d+)'),
             "PANEL_MAX_TRAIN": gen_code("document_split_panel.py", r"^MAX_TRAIN = (\d+)"),
             "PANEL_MIN_TRAIN": gen_code("document_split_panel.py", r"if n_match < (\d+):"),
             "PANEL_MIN_TEST": gen_code("document_split_panel.py", r"if len\(te\) < (\d+) or"),
             "PANEL_MIN_DOCS": gen_code("document_split_panel.py", r'te\["doc_id"\]\.nunique\(\) < (\d+)'),
             "S_MIN_TRAIN": gen_code("E3_cell_S_audit.py", r"if n_match < (\d+):"),
             "S_MIN_TEST": gen_code("E3_cell_S_audit.py", r"if len\(test\) < (\d+) or"),
             "S_MIN_DOCS": gen_code("E3_cell_S_audit.py", r'test\["doc_id"\]\.nunique\(\) < (\d+)'),
             "S_MIN_PER_CLASS": gen_code("E3_cell_S_audit.py", r"if y\.sum\(\) < (\d+) or \(~y\)\.sum\(\) < \d+:\n        return None"),
             "S_MAX_TRAIN": gen_code("E3_cell_S_audit.py", r"^TRAIN_CAP = (\d+)"),
             "S2_MIN_CAND": gen_code("E3_cell_S_audit.py", r"if len\(cand\) < (\d+):"),
             "S2_MIN_SURVIVORS": gen_code("E3_cell_S_audit.py", r"if len\(surv\) < (\d+):"),
             "S2_MIN_TRAIN": gen_code("E3_cell_S_audit.py", r"if len\(chosen\) < (\d+):"),
             "SWAP_MIN_OTHER": gen_code("E2b_similarity_swap_full.py", r"if len\(other_tr\) < (\d+) or"),
             "SWAP_MIN_SAME": gen_code("E2b_similarity_swap_full.py", r"len\(same_tr\) < (\d+):"),
             "SWAP_REPEATS": gen_code("E2b_similarity_swap_full.py", r"^N_REPS = (\d+)"),
             # model settings
             "LGB_LEARNING_RATE": gen_lgb("learning_rate"),
             "LGB_LEAVES": gen_lgb("num_leaves"),
             "LGB_MIN_LEAF": gen_lgb("min_child_samples"),
             "LGB_ROW_SHARE": gen_lgb("subsample", _percent),
             "LGB_COL_SHARE": gen_lgb("colsample_bytree", _percent),
             "LGB_L2": gen_lgb("reg_lambda"),
             "LGB_MAX_TREES": gen_code("document_split_panel.py", r"n_estimators=(\d+), \*\*params\)"),
             "LGB_PATIENCE": gen_code("document_split_panel.py", r"early_stopping\((\d+),"),
             "LGB_CARVE": gen_code("document_split_panel.py", r"int\((0\.\d+) \* len\(train\)\)", _percent),
             "RF_TREES": gen_code("document_split_panel.py", r"RandomForestRegressor\(\s*n_estimators=(\d+)"),
             "RF_MAX_FEATURES": gen_code("document_split_panel.py", r'max_features="(\w+)", min_samples_leaf', str),
             "RF_MIN_LEAF": gen_code("document_split_panel.py", r'max_features="\w+", min_samples_leaf=(\d+)'),
             "GNN_DEPTH": gen_code("document_split_gnn.py", r'"--depth", "(\d+)"'),
             "GNN_HIDDEN": gen_code("document_split_gnn.py", r'"--message-hidden-dim", "(\d+)"'),
             "GNN_EPOCHS": gen_code("document_split_gnn.py", r'"--epochs", type=int, default=(\d+)'),
             "GNN_CARVE": gen_code("document_split_gnn.py", r"int\((0\.\d+) \* len\(tr\)\)", _percent),
             "SPLIT_SEED": gen_code("document_split_panel.py", r"^SEED = (\d+)"),
             "CARVE_SEED": gen_code("document_split_panel.py", r"^VAL_SEED = (\d+)"),
             "GNN_CARVE_SEED": gen_code("document_split_gnn.py", r"^SEED = (\d+)"),
             "VER_RDKIT": lambda: _rdkit_style(gen_pin("requirements-core.txt", "rdkit")()),
             "VER_LIGHTGBM": gen_pin("requirements-core.txt", "lightgbm"),
             "VER_SKLEARN": gen_pin("requirements-core.txt", "scikit-learn"),
             "VER_CHEMPROP": gen_pin("requirements-admet.txt", "chemprop"),
             # bootstrap draw counts
             "DRAWS_USUAL": gen_default_draws,
             "DRAWS_FIG1": gen_saved("R12_model_rows.json", "n_boot"),
             "DRAWS_PUBLICATION": gen_saved("E7a_clustered_bootstrap.json", "n_boot"),
             "DRAWS_SCORES": gen_saved("R8_table7_uq_ci.json", "n_boot"),
             "DRAWS_TABLE1_TARGET": gen_code("manuscript_audit.py", r"^B = (\d+)"),
             "DRAWS_HIERARCHICAL": gen_code("panel_ad_pool.py", r"^B = (\d+)"),
             "DRAWS_CUTS": gen_code("cut_sensitivity.py", r"^B = (\d+)"),
             "DRAWS_FAMILY": gen_code("cluster_vs_doc.py", r"^B = (\d+)"),
             "DRAWS_SHARE": gen_code("manuscript_audit.py", r"for _ in range\((\d+)\):\n        _i = _rng"),
             "DRAWS_CHANNEL": gen_code("R11_between_publication_channel.py", r"^N_BOOT = ([\d_]+)"),
             # publication-bootstrap dropout
             "DROP_RULE_MOLECULES": lambda: str(_dropout_rules()[0]),
             "DROP_RULE_EACH_KIND": lambda: str(_dropout_rules()[1]),
             "DRAWS_DIAGNOSTIC": gen_code("R24_resampling_diagnostics.py", r"^N_BOOT = (\d+)"),
             "DROP_FLAG_SHARE": gen_code("R24_resampling_diagnostics.py", r"if rate\[t\] > (0\.\d+)\]", _percent),
             "DROP_N_FLAGGED_C": lambda: str(_dropout()["per_cell"]["unseen_future"]["n_targets_dropping_over_5pct"]),
             "AB_WITH_AND_WITHOUT_DROPOUT": gen_ab_with_and_without_dropout,
             # the two shuffling tests
             "SHUFFLES_WITHIN": gen_code("E7_permutation.py", r"^N_PERM = (\d+)"),
             "SHUFFLES_ACROSS": gen_code("R24_resampling_diagnostics.py", r"^N_PERM = (\d+)"),
             "SHUFFLE_SEED": gen_shuffle_seed,
             "BELOW_LINE": gen_below_line,
             "SHUFFLE_N_PAIRS": gen_saved("E7_permutation_null.json", "n_cells"),
             # error limits
             "LIMIT_MIN_PER_KIND": gen_min_per_kind,
             "LIMIT_LOW_N_TARGETS": gen_n_targets_low_limit,
             "LIMITS_A_ABOVE_C": gen_limits_where_a_exceeds_c,
             "NOISE_MISSING_2X": gen_noise_missing("2_sigma"),
             "NOISE_MISSING_1X": gen_noise_missing("1_sigma"),
             "NOISE_TARGET_COUNTS": gen_noise_target_counts,
             "NOISE_AB_FALLS": _claim(_noise_a_above_b, "falls", "AD AUC is higher in A than in B at both noise-scaled limits"),
             "NOISE_AB_HIGHER": _claim(_noise_a_above_b, "higher", "AD AUC is higher in A than in B at both noise-scaled limits"),
             "NOISE_C_NEAR": _claim(_noise_c_near_chance, "close to 0.5", "C is within 0.01 of 0.5 at both noise-scaled limits"),
             "FLAG_TARGET_COUNTS": gen_flag_target_counts,
             "NOISE_MIN_MOLECULES": gen_code("R41_noise_copies.py", r"^MIN_MOLECULES = (\d+)"),
             # time cutoffs
             "CUT_PRIMARY_YEAR": lambda: str(load("cut_sensitivity.json")["primary_cut"]),
             "CUT_FIRST_YEAR": lambda: str(_cuts()[1][0]),
             "CUT_LAST_YEAR": lambda: str(_cuts()[1][-1]),
             "CUT_LAST_N_TARGETS": lambda: str(len(_cuts()[0][_cuts()[1][-1]]["targets"])),
             "CUT_ALL_FIVE": gen_cut_claims,
             "CUT_TIME_STEP_YEARS": gen_cut_time_step_years,
             "CUT_FIRST_DROPPED": gen_cut_first_dropped,
             "CUT_LIST": gen_cut_list,
             "CUT_C_ABOVE_YEARS": gen_cut_c_above_years,
             "CUT_C_ABOVE_N": gen_cut_c_above_n,
             "CUT_C_OTHER_N": gen_cut_c_other_n,
             "CUT_C_ABOVE_LOWS": gen_cut_c_above_lows,
             "CUT_C_JUST_ABOVE": _claim(_cut_c_just_above, "just above",
                         "each interval above 0.5 starts within 0.01 of it"),
             "CUT_C_MANY_DRAWS_ABOVE": _claim(_cut_c_above_many_draws, "stay above 0.5",
                         "the lower ends stay above 0.5 with many more draws"),
             "CUT_CHECK_DRAWS": gen_code("R42_cut_c_intervals.py", r"^CHECK_DRAWS = ([\d_]+)"),
             "CUT_C_RISES": _claim(_cut_c_rises, "rises",
                         "C is higher at each cutoff than at the one before"),
             "CUT_SAME_MAIN_HIGHER": _claim(_cut_same_targets_main_higher, "higher",
                         "part of the rise in C goes with which targets remain"),
             "CUT_SAME_MAIN_CHANCE": _claim(_cut_same_targets_main_at_chance, "includes 0.5",
                         "the main design's C on each cutoff's targets includes 0.5"),
             "CUT_C_CHANGE_RANGE": gen_cut_c_change_range,
             "CUT_C_CHANGE_ZERO": _claim(_cut_c_change_at_zero, "includes zero",
                         "every interval for the change in C on the same targets includes zero"),
             "CUT_MIN_TRAIN": gen_code("cut_sensitivity.py", r"^MIN_TRAIN = (\d+)"),
             "CUT_MAX_TRAIN": gen_code("cut_sensitivity.py", r"^MAX_TRAIN = (\d+)"),
             "CUT_MIN_TEST": gen_code("cut_sensitivity.py", r"if len\(te\) < (\d+) or"),
             "CUT_MIN_DOCS": gen_code("cut_sensitivity.py", r'te\["doc_id"\]\.nunique\(\) < (\d+)'),
             "CUT_MIN_PER_KIND": gen_code("cut_sensitivity.py", r"if y\.sum\(\) < (\d+) or \(~y\)\.sum\(\) <"),
             # model families and model performance
             "TABLE_S3": gen_table_s3,
             "FAMILIES_ALL": _claim(_families_drop, "all three", "every model family drops from A to B"),
             "GNN_OVERLAP": _claim(_gnn_smaller_and_overlapping, "overlap", "the GNN drop is smallest and its A and B intervals overlap"),
             "MODELS_A_BEST": _claim(_models_better_in_a, "all four measures", "A beats B and C for every model and measure"),
             "MODELS_BC_VARIES": _claim(_b_c_order_varies, "depends on the model and the measure", "the B against C order is mixed"),
             "GNN_BEHIND": _claim(_gnn_behind_trees_in_a, "less accurate", "the trees are close and the GNN is behind in A"),
             "R2_NEGATIVE_ALL": _claim(_all_r2_negative_in_b_c, "negative for all three models", "mean R2 below zero in B and C"),
             "PUB_SOME_OUT": _claim(_publications_partly_kept, "takes some publications out of training entirely", "fewer test publications stay in training in S than in A, fewer still in S2, none in B"),
             "S2_ENDS_CLOSE": _claim(_s2_ends_close_to_b, "ends close", "S2 and B differ by under 0.02 and the interval includes zero"),
             "BINS_EVERY_GROUP": _claim(_bc_above_a_everywhere, "every similarity group", "B and C have a higher error share than A in every group"),
             "WITHIN_MIDDLE_BOTH": _claim(lambda: _within_middle_above_zero("unseen_same") and _within_middle_above_zero("unseen_future"), "lie above zero", "every B minus A and C minus A interval from 0.5 to 0.9 is above zero"),
             "CF_TOO_WIDE": _claim(_cf_inconclusive, "too wide", "both one-factor intervals are wide and the second includes zero"),
             "GC_BOTH_ZERO": _claim(_bc_signs_opposite, "include zero", "B and C pooled and per-target gaps differ in sign, per-target intervals include zero"),
             "GC_OPPOSITE_SIGN": _claim(_bc_signs_opposite, "have the opposite sign", "B and C pooled and per-target gaps differ in sign, per-target intervals include zero"),
             "GC_C06_ZERO": _claim(_c06_spans_zero_07_below, "includes zero", "the C gap interval at 0.6 includes zero and the one at 0.7 lies below zero"),
             "SC_B_NOT_SHOWN_MAIN": _claim(_strict_b_not_shown, "did not show that they do", "both B changes favour the stricter cutoff but include zero"),
             "WS_C_NONE_SHORT": _claim(_ws_c_none, "none did", "no cutoff meets the limit on the whole C set"),
             "DESC_WEAK_MAIN": _claim(_descriptor_weak_in_a, "weak even in A", "leverage in A is above 0.5 and its interval lies below the fingerprint AD's, with the anchor reproduced"),
             "LEV_NOT_SHOWN": _claim(lambda: _desc_drop("A_minus_B")["ci"][0] < 0 < _desc_drop("A_minus_B")["ci"][1], "could not show", "the leverage A minus B interval includes zero"),
             "NO_CELL_EXCESS_CAP": _claim(_no_cell_excess, "No condition", "the across-publication test expects at least the observed count in each condition and in total"),
             "CAL_S5_FAILED": _claim(_calibrated_cutoff_often_fails, "often failed", 'in B and C a cutoff is found less often than in A and under a quarter of found ones keep the limit'),
             "CUT_PART_OF_RISE": _claim(lambda: _cut_c_rises() and _cut_same_targets_main_higher(), "Part of the rise", "C rises with the cutoff and the main design is already higher on each smaller target set"),
             "LIFT_B_NOT_APART": _claim(lambda: _lift_interval("B")[0] < 0 < _lift_interval("B")[1], "cannot be told apart from zero", "the B rise interval includes zero"),
             "LIFT_C_APART": _claim(lambda: _lift_interval("C")[0] > 0, "it can", "the C rise interval is above zero"),
             "TWO_DIFFERENT": _claim(lambda: _two_extreme_targets() and _others_much_less(), "AURKA and CDK9", 'AURKA and CDK9 have over 80% of pairs inside one document and every other low target under 35%'),
             "EIGHT_OTHERS_LOSE_THOUGH": _claim(lambda: _nine_fall() and _nine_include_ad(), "Eight other similarity and model-based scores also lost skill", "every one of the nine scores, the AD among them, has a lower mean in B than in A"),
             "SEP07_B": _claim(_strict_b_below_zero, "separated errors there", "B gaps at 0.6 and 0.7 are below zero"),
             "MODELS_C_WEAK": _claim(_models_weakly_above_chance_c, "stayed weakly above chance", "all three model scores are above 0.5 in C with means below 0.6"),
             "R2_TAIL": _claim(_few_poor_targets_pull_the_mean, "below the median", "a few poor targets pull the LightGBM mean R2 below its median in B and C"),
             "R2_MEDIAN_NEAR_ZERO": _claim(_median_r2_near_zero_in_b_c, "near zero", "the LightGBM median R2 is within 0.05 of zero in B and C"),
             "R2_MEAN_LOWER": _claim(_mean_r2_below_median, "lower", "the LightGBM mean R2 is below its median in B and C"),
             "R2_FEW_POOR": _claim(_few_poor_targets_pull_the_mean, "some targets have very poor results", "a few poor targets pull the LightGBM mean R2 down in B and C"),
             "AD_DROPS_BETTER_MODELS": _claim(_subgroups_all_drop, "the AD also loses skill on targets where the model does better", "the AD drops in every R2 and rank-correlation subgroup"),
             "SUBGROUPS_DROP": _claim(_subgroups_all_drop, "Stricter groups give the same result", "the AD drops in every subgroup, and the two files agree"),
             "ORACLE_WITHIN_TYPICAL": _claim(_oracle_typical_about_same, "about the same", "the median target's corrected B model is close to the publication mean"),
             "ORACLE_R2_MEDIAN": gen_oracle_median,
             "ORACLE_N_ABOVE": gen_oracle_n_above,
             "ORACLE_TWO_PULL_SI": _claim(_oracle_two_pull_the_mean, "pull the average", "without the two lowest targets the mean is close to zero"),
             "ORACLE_TWO_PULL": _claim(_oracle_two_pull_the_mean, "mostly because of two targets", "without the two lowest targets the mean is close to zero"),
             "ORACLE_TWO_LOWEST": gen_oracle_two_lowest,
             "ORACLE_ONE_PUB": _claim(_oracle_second_lowest_one_publication, "For CDK9, only one publication remains", "CDK9 is second lowest and has one publication left"),
             "ORACLE_REST_ZERO": _claim(_oracle_rest_near_zero, "close to zero", "the mean without the two lowest targets is within 0.01 of zero"),
             "PUBS_TEST_SOURCE": _claim(_publications_counted_on_test_files, "supply test molecules", "the publication counts cover the A, B and C test sets"),
             "PUBS_TEST_ONE": _claim(_publications_counted_on_test_files, "supply test molecules", "the publication counts cover the A, B and C test sets"),
             "ORACLE_R2_RISES": _claim(_oracle_r2_rises_usual, "rises", "on the usual baseline the correction takes B R2 from below zero to above it"),
             "ORACLE_MEANS_HIGHER": _claim(_oracle_means_higher, "higher", "publication means alone score above the corrected model"),
             "RISK_CORR_FALLS": _claim(_risk_correlation_falls, "weakens from A to B to C", "the risk-error correlation falls A > B > C"),
             "NEAR_FEWER_ERRORS": _claim(_close_neighbours_fewer_errors, "fewer", "closer neighbours mean fewer errors in B and C"),
             # scaffold filtering
             "SPLIT_GROUP_SHARE": gen_code("document_split_matched.py", r"^FRAC = ([0-9.]+)$", _percent),
             "KEPT_MATCHED_GE07_B": gen_share("R20_prune_reinstatement.json", "equal_target", "B_pruned", "share_ge07"),
             "KEPT_MATCHED_GE07_C": gen_share("R20_prune_reinstatement.json", "equal_target", "C_pruned", "share_ge07"),
             "FILTERED_ERR_B": gen_share("R20b_reinstated_summary.json", "matched", "B", "reinstated", "err_rate", nd=1),
             "REMAINING_ERR_B": gen_share("R20b_reinstated_summary.json", "matched", "B", "survivors", "err_rate", nd=1),
             "FILTERED_MIN_N": gen_code("R20_prune_reinstatement.py", r"if len\(scored\) < (\d+):"),
             "FILTERED_MIN_ERR": gen_code("R20_prune_reinstatement.py", r"if y\.sum\(\) < (\d+) or \(1 - y\)\.sum\(\) < \d+:"),
             "FILTERED_MIN_OK": gen_code("R20_prune_reinstatement.py", r"if y\.sum\(\) < \d+ or \(1 - y\)\.sum\(\) < (\d+):"),
             "FILTERED_CLOSER": _claim(_filtered_much_closer, "several times more often", "filtered molecules have close neighbours at least three times as often"),
             "PUT_BACK_RAISES": _claim(_putting_back_raises_share, "raises", "putting molecules back raises the close-neighbour share"),
             "C_BACK_CHANCE": _claim(_c_full_at_chance, "cannot be told apart from chance", "the C interval with molecules put back includes 0.5"),
             "LIFT_B_ZERO": _claim(lambda: _lift_interval("B")[0] < 0 < _lift_interval("B")[1], "includes zero", "the B rise interval includes zero"),
             "LIFT_C_ZERO": _claim(lambda: _lift_interval("C")[0] > 0, "does not include zero", "the C rise interval is above zero"),
             "LIFT_SIZE": _claim(_lifts_about_a_tenth, "about a tenth", "both rises are about a tenth of their drop"),
             "FILTER_NOT_MOST": _claim(_filter_not_most_of_drop, "does not explain most of either drop", "both rise intervals stay below half the drop"),
             "FILTERED_LOWER": _claim(_filtered_lower_error, "lower", "the filtered molecules have a lower error share, interval above zero"),
             "FILTERED_GAP": _claim(_gap_about_seven, "about seven points", "the error gap rounds to seven points"),
             "FILTERED_ABOVE_A": _claim(_filtered_well_above_inside_a, "well above", "the filtered error share is at least 1.5 times the inside share in A"),
             # split seeds
             "SEED_FIRST": gen_code("R25_multiseed_B.py", r"^SEEDS = \((\d+), \d+, \d+\)", str),
             "SEED_SECOND": gen_code("R25_multiseed_B.py", r"^SEEDS = \(\d+, (\d+), \d+\)", str),
             "SEED_THIRD": gen_code("R25_multiseed_B.py", r"^SEEDS = \(\d+, \d+, (\d+)\)", str),
             "SEEDB_MIN_N": gen_code("R25_multiseed_B.py", r"if len\(test\) < (\d+) or"),
             "SEEDB_MIN_DOCS": gen_code("R25_multiseed_B.py", r'test\["doc_id"\]\.nunique\(\) < (\d+):'),
             "SEEDB_MIN_ERR": gen_code("R25_multiseed_B.py", r"if y\.sum\(\) < (\d+) or \(~y\)\.sum\(\) < \d+:"),
             "SEEDB_MIN_OK": gen_code("R25_multiseed_B.py", r"if y\.sum\(\) < \d+ or \(~y\)\.sum\(\) < (\d+):"),
             "SEED2_SCORED": gen_count("R25_multiseed_B.json", "equal_target", "43", "n_targets"),
             "SEED3_SCORED": gen_count("R25_multiseed_B.json", "equal_target", "44", "n_targets"),
             "SEED2_SHORT": gen_count("R30_seed_pool_sizes.json", "summary", "43", "n_short"),
             "SEED3_SHORT": gen_count("R30_seed_pool_sizes.json", "summary", "44", "n_short"),
             "SEED_SHORT_LOWEST": lambda: f"{100 * _seed_lowest()['lowest_share']:.0f}%",
             "SEED_SHORT_LOWEST_TARGET": lambda: _seed_lowest()["lowest_target"],
             "SEED_FIRST_FULL": _claim(_first_seed_full_size, "never", "no target is short at the first seed"),
             "SEED_UNSCORED": _claim(_unscored_by_publications, "IGF1R and ROCK1", "only these two are left out, by the publication rule"),
             "SEED_DOCS_IGF1R": gen_count("R30_seed_pool_sizes.json", "summary", "44", "unscored", "IGF1R", "n_docs"),
             "SEED_DOCS_ROCK1": gen_count("R30_seed_pool_sizes.json", "summary", "44", "unscored", "ROCK1", "n_docs"),
             "SEED_DROPS_ABOVE": _claim(_seed_drops_above_zero, "excludes zero", "every drop interval is above zero, with and without the large-publication targets"),
             "SEED_FIRST_SMALLEST": _claim(_first_seed_smallest_drop, "smallest", "the first seed has the smallest drop and the highest B, above chance"),
             "SEED2_B_EDGE": _claim(lambda: 0.5 < _seed_rows()["43"]["B_ci"][0] < 0.505, "barely above 0.5", "the second-seed B interval starts just above 0.5"),
             "SEED3_B_CHANCE": _claim(lambda: _seed_rows()["44"]["B_ci"][0] < 0.5 < _seed_rows()["44"]["B_ci"][1], "includes 0.5", "the third-seed B interval includes 0.5"),
             "SEED2_FULL_DROP": _seed_full_text("43"),
             "SEED3_FULL_DROP": _seed_full_text("44"),
             "SEED2_FULL_N": gen_count("R30_seed_pool_sizes.json", "summary", "43", "full_size_only", "n_targets"),
             "SEED3_FULL_N": gen_count("R30_seed_pool_sizes.json", "summary", "44", "full_size_only", "n_targets"),
             "SEED_FULL_HOLDS": _claim(_seed_full_holds, "Both intervals stay above zero", "both full-size drops are above zero and above the first-seed drop"),
             # activity values shared across the condition B split
             "OVERLAP_TRAIN_TOP": _overlap_top("training", "pct_train", 0, "SRC"),
             "OVERLAP_TEST_TOP": _overlap_top("test", "pct_test", 0, "TYK2"),
             "OVERLAP_TEST_SECOND": _overlap_top("test", "pct_test", 1, "BTK"),
             "OVERLAP_TRAIN_LIMIT": gen_code("R9_conditionB_overlap_audit.py", r'int\(\(df\.pct_train > (\d+)\)\.sum\(\)\)', lambda x: f"{int(x)}%"),
             "OVERLAP_TEST_LIMIT": gen_code("R9_conditionB_overlap_audit.py", r'int\(\(df\.pct_test > (\d+)\)\.sum\(\)\)', lambda x: f"{int(x)}%"),
             "CLEAN_SHORT": lambda: str(sum(v < 1 for v in _clean_sizes().values())),
             "CLEAN_SIZE_MEAN": lambda: f"{100 * sum(min(1, v) for v in _clean_sizes().values()) / len(_clean_sizes()):.0f}%",
             "CLEAN_SIZE_LOWEST": lambda: f"{100 * _clean_sizes()[_clean_lowest()]:.0f}%",
             "CLEAN_SIZE_LOWEST_TARGET": _clean_lowest,
             "CLEAN_DROP_HOLDS": _claim(_clean_drop_holds, "stays above zero", "the rerun drop is above zero and within 0.005 of the main drop"),
             # document types and journals only
             "NONJOURNAL_LARGE": _claim(_nonjournal_documents_are_large, "tend to be large", "pooled, non-journal documents are a smaller share of documents than of molecules"),
             "NONJOURNAL_POOLED_HIGHER": _claim(_pooled_above_target_mean, "lower", "target means of the molecule shares are below the pooled shares"),
             "TWO_EXTREME": _claim(_two_extreme_targets, "AURKA and CDK9", "these two lead both shares, with a non-journal document above 90% of the B test set"),
             "TWO_BELOW": _claim(_two_extreme_below_chance, "below 0.5", "both have a condition B AUC below 0.5"),
             "TWO_POOL_SETS_SIZE": _claim(_two_extreme_pool_sets_size, "sets the matched size", "for both targets the B pool is the matched size"),
             "LOW_B_N": gen_low_b_n, "LOW_B_OTHER_N": gen_low_b_other_n,
             "LOW_B_LOWEST": gen_low_b_lowest, "LOW_B_LOWEST_AUC": gen_low_b_lowest_auc,
             "LOW_B_LOWEST_DOC_SHARE": gen_low_b_lowest_doc_share, "LOW_B_LOWEST_PAIRS": gen_low_b_lowest_pairs,
             "LOW_B_LOWEST_DOC_TYPE": _claim(_low_b_lowest_non_journal, "non-journal",
                         "the lowest target is not AURKA or CDK9 and its largest B document is non-journal"),
             "LOW_B_NONE_BELOW": _claim(_low_b_none_wholly_below, "None",
                         "no condition B interval of a target below 0.5 lies wholly below 0.5"),
             "B_ABOVE_N": gen_b_above_n, "B_ABOVE_CLEAR_N": gen_b_above_clear_n,
             "PAIRS_AURKA": gen_pairs_inside("AURKA"), "PAIRS_CDK9": gen_pairs_inside("CDK9"),
             "PAIRS_OTHERS_UNDER": gen_pairs_others_under,
             "LOW_B_OTHERS_LESS": _claim(_others_much_less, "much less",
                         "AURKA and CDK9 have over 80% of pairs inside one document and every other low target under 35%"),
             "TWO_DIFFERENT_DOCS": _claim(_two_different_documents, "different documents",
                         "AURKA and CDK9 have different largest B documents"),
             "JO_MIN_TRAIN": gen_code("R26_journal_only.py", r"if n_train < (\d+):"),
             "JO_SAME_AS_MAIN": _claim(_journal_train_rule_as_main, "As in the main analysis", "the journal-only run uses the main analysis's training-size limit"),
             "JO_MIN_PRE": gen_code("R26_journal_only.py", r"if len\(prej\) < (\d+) or len\(futj\) < \d+:"),
             "JO_MIN_FUT": gen_code("R26_journal_only.py", r"if len\(prej\) < \d+ or len\(futj\) < (\d+):"),
             "JO_SIZE_SMALLER": _journal_sizes("smaller"),
             "JO_SIZE_EQUAL": _journal_sizes("equal"),
             "JO_SIZE_LARGER": _journal_sizes("larger"),
             "JO_ALL_THREE": _claim(_journal_all_three, "all three conditions", "every journal-only target has all three conditions and R28 uses the same targets"),
             "JO_A_CI": lambda: "[{:.3f}, {:.3f}]".format(*_jo("A")["ci"]),
             "JO_B_CI": lambda: "[{:.3f}, {:.3f}]".format(*_jo("B")["ci"]),
             "JO_DROP_CI": lambda: "[{:.3f}, {:.3f}]".format(*_r47()["journals"]["journals_A_to_B_drop"]["ci"]),
             "JO_DROP_CLEAR": _claim(lambda: _r47()["journals"]["journals_A_to_B_drop"]["ci"][0] > 0, "lies above zero", "the paired journals-only A to B drop is above zero"),
             "JO_C_ABOVE": _claim(_journal_c_above_not_all_documents, "above 0.5", "journal-only C is above 0.5 while all-document C is not"),
             "JO_B_CHANCE": _claim(lambda: _jo("B")["ci"][0] < 0.5 < _jo("B")["ci"][1], "includes 0.5", "the journal-only B interval includes 0.5"),
             "NB_JO_CHANGE_B": gen_nb_paired("journals", "change_B"),
             "NB_JO_CHANGE_C": gen_nb_paired("journals", "change_C", side=1),
             "NB_JO_CHANGE_DROP": gen_nb_paired("journals", "change_A_to_B_drop"),
             "NB_JO_CB": gen_nb_paired("journals", "journals_C_minus_B"),
             "NB_JO_CB_ALL": gen_nb_paired("journals", "all_documents_C_minus_B"),
             "NB_JO_DROP_INCLUDES": _claim(lambda: _includes_zero(_r47()["journals"]["change_A_to_B_drop"]["ci"]), "includes zero", "the change in the A to B drop with journals only includes zero"),
             "NB_JO_ORDER_NOT_SHOWN": _claim(lambda: _includes_zero(_r47()["journals"]["journals_C_minus_B"]["ci"]), "not show", "the journals-only C minus B interval includes zero"),
             "NB_SAME_FULL": gen_nb_same_full, "NB_OTHER_CI": gen_nb_other_ci,
             "NB_BAND_CI": gen_nb_band_ci,
             "NB_BAND_BELOW": _claim(lambda: _bands()["ci"][1] < 0.5, "below 0.5", "the within-band interval lies below 0.5"),
             "NB_SWAP_DIFF": gen_nb_swap_diff, "NB_SWAP_MAE_CI": gen_nb_swap_mae_ci,
             "NB_CF_RANGE_CI": gen_nb_share_ci("lower_similarity_ci"),
             "NB_CF_FLOOR_CI": gen_nb_share_ci("more_errors_ci"),
             "NB_CF_DROP": lambda: f"{_r47()['one_factor']['drop']:.3f} [{_r47()['one_factor']['drop_ci'][0]:.3f}, {_r47()['one_factor']['drop_ci'][1]:.3f}]",
             "NB_CF_INCLUDES": _claim(_cf_inconclusive, "includes zero", "both one-factor intervals are wide and the second includes zero"),
             "NB_CF_BOTH_HALF": lambda: f"{100 * _r47()['one_factor']['share_of_draws_each_over_half']:.0f}%",
             "DRAWN_ONCE": _claim(_drawn_once, "drawn once", "only the condition B split is redrawn"),
             # kinases against other targets
             "GROUPS_FALL": _claim(_groups_fall, "falls", "in both groups the AD AUC falls from A to B to C"),
             "GROUPS_CLOSE": _claim(_groups_close, "within 0.02 of each other", "the group means and drops differ by less than 0.02"),
             # measured biases together
             "BIAS_OPPOSITE": _claim(_two_biases_opposite, "in opposite directions", "the two reruns move the drop in opposite directions"),
             "SHARED_CHANGE_SMALL": _claim(_clean_drop_holds, "very small", "the shared-molecule rerun moves the drop by less than 0.005"),
             # neighbours from the same and other publications
             "STANDIN_TOL": gen_code("R4d_swap_percompound.py", r"^TOL = ([0-9.]+)", str),
             "BAND_BIN_WIDTH": gen_code("R4b_e5b_percompound.py", r"edges = np\.arange\(0\.0, 1\.0001, ([0-9.]+)\)", str),
             "BAND_BIN_MIN": gen_code("R4b_e5b_percompound.py", r"^MIN_BIN_N = (\d+)"),
             "BAND_MIN_CLASS": gen_code("R4b_e5b_percompound.py", r"if y\[m_same\]\.sum\(\) >= (\d+) and"),
             "WITHIN_WIDTH": gen_code("R4b_e5b_percompound.py", r"for lo in np\.arange\(0\.0, 1\.0, ([0-9.]+)\):", str),
             "WITHIN_MIN_N": gen_code("R4b_e5b_percompound.py", r"if m\.sum\(\) >= (\d+) and y\[m\]\.sum\(\) >= \d+"),
             "WITHIN_MIN_CLASS": gen_code("R4b_e5b_percompound.py", r"if m\.sum\(\) >= \d+ and y\[m\]\.sum\(\) >= (\d+)"),
             "WITHIN_MIN_VALUES": gen_code("R4b_e5b_percompound.py", r"if len\(np\.unique\(s_other\[m\]\)\) >= (\d+):"),
             "GROUP_MIN_SIDE": gen_code("R4b_e5b_percompound.py", r"if sub\.sum\(\) >= (\d+) and"),
             "RATIO_LITTLE": _claim(_random_split_ratio, "changes little", "both shares rise under a random split and the ratio moves by less than 0.5"),
             "SAME_CLOSE": _claim(_same_close_to_full, "close to", "the same-publication score is within 0.01 of the full AD"),
             "OTHER_LITTLE": _claim(_other_a_little_above, "only a little above 0.5", "the other-publication score is between 0.5 and 0.57 and well below the same-publication score"),
             "COVERAGE_BEATEN": _claim(lambda: _r4("auc_own") > _val("E5_coverage_conditioning_full.json", "pooled", "coverage_alone") > 0.5, "does better than coverage alone", "coverage alone is above chance and below the same-publication score"),
             "RESTRICTED_KEEPS": _claim(_restricted_keeps_more, "keeps more", "in shared ranges the same-publication score ranks better and the other score stays near 0.5"),
             "WITHIN_BELOW": _claim(lambda: _r4b("pooled", "within_band") < 0.5, "below 0.5", "the within-band mean is below 0.5"),
             "GROUP_FEWER": _claim(_group_fewer_errors, "less often", "the group has fewer large errors under both ways of combining"),
             "CAP_LITTLE": _claim(lambda: _provenance_cap("own") and _provenance_cap("other"), "do not depend much", "capped and full-pool shares differ by under two points"),
             # removal tests
             "PUB_KEPT_A": gen_share("R31_removal_test_counts.json", "summary", "publications_kept", "A"),
             "PUB_KEPT_S": gen_share("R31_removal_test_counts.json", "summary", "publications_kept", "S"),
             "PUB_KEPT_S2": gen_share("R31_removal_test_counts.json", "summary", "publications_kept", "S2"),
             "PUB_PARTLY": _claim(_publications_partly_kept, "also remove part of the publication information", "fewer test publications stay in training in S than in A, fewer still in S2, none in B"),
             "S_BELOW_A": _claim(lambda: _excludes_zero_below(_e3_delta("S-A")), "excludes zero", "the S minus A interval is below zero"),
             "S2_BELOW_A": _claim(lambda: _excludes_zero_below(_e3_delta("S2-A")), "excludes zero", "the S2 minus A interval is below zero"),
             "S2_B_ZERO": _claim(lambda: _spans_zero(_e3_delta("S2-B")), "includes zero", "the S2 minus B interval includes zero"),
             "B_S_ZERO": _claim(lambda: _spans_zero(load("cluster_vs_doc.json")["deltas"]["B_minus_S"]["ci"]), "includes zero", "the standalone B minus S interval includes zero"),
             "S2_FOUR": _claim(_s2_residual_mostly_four, "mostly", "four targets with a threshold of one hold over 80% of the summed shares"),
             "DISTANCE_FALLS": _claim(_distance_means_fall, "falls", "the mean falls from distance 0.3 to 0.4 to 0.5 on the same targets"),
             "SWAP_LESS_SIMILAR": _claim(_swap_also_less_similar, "also falls", "similarity to training is lower after the swap"),
             "SWAP_ALL_OTHER": _claim(_swap_all_other_pool, "In all of them", "every excluded target had too small an other-publication pool"),
             "STANDIN_MIN_N": gen_code("R4d_swap_percompound.py", r"if m\.sum\(\) >= (\d+) and y\[m\]\.sum\(\) >= \d+"),
             "STANDIN_MIN_CLASS": gen_code("R4d_swap_percompound.py", r"if m\.sum\(\) >= \d+ and y\[m\]\.sum\(\) >= (\d+)"),
             "R29_N_CUT": gen_count("R29_S2_equal_size.json", "n_affected"),
             "R29_N_CONTROL": lambda: str(len({k.split()[0] for k in load("R29_S2_equal_size.json")["control"]})),
             "R29_CONTROL_EXACT": _claim(lambda: all(abs(v["saved"] - v["refit"]) <= 1e-6 for v in load("R29_S2_equal_size.json")["control"].values()) and not load("R29_S2_equal_size.json")["not_scorable"], "reproduced the saved values", "the control refits match the saved values and every target was scorable"),
             "R29_A": r29_mean("all", "A_equal"), "R29_S": r29_mean("all", "S_equal"),
             "R29_B": r29_mean("all", "B_equal"), "R29_S2": r29_mean("all", "S2"),
             "R29_S2_A": r29_diff("all", "S2 - A_equal"), "R29_S2_B": r29_diff("all", "S2 - B_equal"),
             "R29_S2_S": r29_diff("all", "S2 - S_equal"), "R29_S2_S_FULL": r29_diff("all", "S2 - S_full"),
             "R29_A_CHANGE": r29_diff("all", "A_equal - A_full"),
             "R29_S2_BELOW_A": _claim(lambda: _excludes_zero_below(_r29_interval("all", "S2 - A_equal"), _r29_interval("affected", "S2 - A_equal")), "excludes zero", "S2 minus equal-size A is below zero, on all and on the cut targets"),
             "R29_S2_S_ZERO": _claim(lambda: _spans_zero(_r29_interval("all", "S2 - S_equal"), _r29_interval("all", "S2 - S_full")), "include zero", "S2 minus S includes zero at both sizes"),
             "R29_OTHER_ZERO": _claim(lambda: _spans_zero(_r29_interval("all", "S2 - B_equal"), _r29_interval("all", "A_equal - A_full")), "include zero", "S2 minus equal B and the change in A both include zero"),
             "R29_RET_EQUAL": r29_retained("all", "S2 of A_equal"), "R29_RET_FULL": r29_retained("all", "S2 of A_full"),
             "R29_B_RET_EQUAL": r29_retained("all", "B_equal of A_equal"), "R29_B_RET_FULL": r29_retained("all", "B_full of A_full"),
             "R29_CUT_S2_A": r29_diff("affected", "S2 - A_equal"), "R29_CUT_RET": r29_retained("affected", "S2 of A_equal"),
             # group-level signal
             "TABLE_S4": gen_table_s4,
             "KNN_K": gen_count("E4_group_means.json", "k_match"),
             "RANDOM_DRAWS": gen_code("E4_group_means.py", r"^N_RANDOM_DRAWS = (\d+)"),
             "GROUP_MIN_SIZE": gen_code("R32_group_level_checks.py", r"^MIN_GROUP = (\d+)"),
             "GROUP_MIN_CLASS": gen_code("R32_group_level_checks.py", r"^MIN_CLASS = (\d+)"),
             "RANDOM_FAR_BELOW": _claim(_random_far_below, "far above", "publication retention exceeds random-group retention by more than 0.3"),
             "CHEM_AT_LEAST": _claim(_cluster_at_least_publication, "at least as much", "scaffold and distance 0.4 cluster retention are at least the publication retention, in all groups and in groups of at least 5"),
             "BROAD_ABOUT_SAME": _claim(_broad_about_publications, "about the same", "distance 0.6 retention is within 0.02 of publications in all groups"),
             "BROAD_BELOW_PUB": _claim(_broad_below_publications_ge5, "less", "distance 0.6 clusters retain less than publications in groups of at least 5"),
             "PUB_ABOVE_BROAD": _claim(_broad_below_publications_ge5, "more", "distance 0.6 clusters retain less than publications in groups of at least 5"),
             "BROAD_CLOSEST_COUNT": _claim(_broad_closest_in_group_count, "closest", "distance 0.6 clusters are the chemical grouping closest to publications in number of groups"),
             "KEPT_CLUSTER_LO": gen_kept("butina_06"), "SAME_RET_CLUSTER_LO": gen_same_retention("butina_06"),
             "CHEM_MOSTLY_SINGLE": _claim(_chem_groups_mostly_single, "most of them hold a single molecule", "cluster and scaffold groups are more numerous than publications and mostly single"),
             "KEPT_DOC": gen_kept("document"), "KEPT_CLUSTER": gen_kept("butina_04"), "KEPT_SCAFFOLD": gen_kept("scaffold"),
             "SAME_RET_CLUSTER": gen_same_retention("butina_04"), "SAME_RET_SCAFFOLD": gen_same_retention("scaffold"),
             "GROUP_ORDER_SAME": _claim(_same_order_both_ways, "stays the same", "0.4 clusters, then scaffolds, then publications, then 0.6 clusters under both denominators, and all four rise"),
             "WITHIN_CI_A": gen_residual_ci("seen_same"), "WITHIN_CI_B": gen_residual_ci("unseen_same"),
             "WITHIN_CI_C": gen_residual_ci("unseen_future"),
             "WITHIN_ONLY_A": _claim(_residual_only_a_clear, "include 0.5", "only the condition A interval lies above 0.5"),
             "CHANNEL_FALLS": _claim(_channel_falls, "exclude zero", "both paired falls of the shuffled mean are above zero"),
             # error at matched similarity
             "BINS_A_FALLS": _claim(_a_falls_every_step, "at every step", "the condition A error share falls at every step"),
             "BINS_BC_PATTERN": _claim(_bc_fall_overall_not_every_step, "not at every step", "in B and C the share ends lower than it starts but rises at some step"),
             "BINS_BC_HIGHER": _claim(_bc_above_a_everywhere, "every group", "B and C have a higher error share than A in every group"),
             "BINS_MAX_GROUP": _claim(_largest_b_ratio_group, "0.8 to 0.9", "the largest B to A ratio is in the 0.8 to 0.9 group"),
             "BINS_MOVE_DOWN": _claim(_mass_moves_down, "more than half", "more than half of B and C molecules lie below 0.5, and few of A"),
             # the same comparison within targets
             "WITHIN_BIN_MIN": gen_code("R33_bins_within_target.py", r"^MIN_MOLECULES = (\d+)"),
             "WITHIN_BIN_MIN_TARGETS": gen_code("R33_bins_within_target.py", r"^MIN_TARGETS = (\d+)"),
             "WITHIN_BIN_LOW": gen_within(0, "diff"),
             "WITHIN_BIN_LOW_N": gen_within(0, "n"),
             "WITHIN_BIN_05": gen_within(1, "diff"),
             "WITHIN_BIN_05_N": gen_within(1, "n"),
             "WITHIN_BIN_06": gen_within(2, "diff"),
             "WITHIN_BIN_06_N": gen_within(2, "n"),
             "WITHIN_BIN_07": gen_within(3, "diff"),
             "WITHIN_BIN_07_N": gen_within(3, "n"),
             "WITHIN_BIN_08": gen_within(4, "diff"),
             "WITHIN_BIN_08_N": gen_within(4, "n"),
             "WITHIN_BIN_TOP_N": gen_within(5, "n"),
             "WITHIN_MIDDLE_B": _claim(lambda: _within_middle_above_zero("unseen_same"), "lies above zero", "every B minus A interval from 0.5 to 0.9 is above zero"),
             "WITHIN_MIDDLE_C": _claim(lambda: _within_middle_above_zero("unseen_future"), "also lie above zero", "every C minus A interval from 0.5 to 0.9 is above zero"),
             "WITHIN_LOW_ZERO": _claim(lambda: all(_within(c)[0]["ci"][0] < 0 < _within(c)[0]["ci"][1] for c in ("unseen_same", "unseen_future")), "include zero", "below 0.5 both intervals include zero"),
             "WITHIN_TOP_NONE": _claim(lambda: all(_within(c)[5]["ci"] is None for c in ("unseen_same", "unseen_future")), "too few targets", "the top group has no result"),
             # measurement noise and publication offsets
             "SIM_REPS": gen_code("E6_noise_floor.py", r"^N_REPS = (\d+)"),
             "CENTER_MIN_TRAIN": gen_code("R6_centering_restricted.py", r"^MIN_TRAIN = (\d+)"),
             "CENTER_MIN_N": gen_code("R6_centering_restricted.py", r"if m\.sum\(\) >= (\d+) and y_raw\[m\]"),
             "CENTER_MIN_CLASS": gen_code("R6_centering_restricted.py", r"if m\.sum\(\) >= \d+ and y_raw\[m\]\.sum\(\) >= (\d+)"),
             "XPUB_MIN_N": gen_code("E6_noise_floor.py", r'if len\(sub\) >= (\d+) and sub\["pred"\]'),
             "XPUB_MIN_CLASS": gen_code("E6_noise_floor.py", r"if yx\.sum\(\) >= (\d+) and"),
             "XPUB_HIGH_1": _xpub_named(True, "EGFR"), "XPUB_HIGH_2": _xpub_named(True, "JAK3"),
             "XPUB_LOW_1": _xpub_named(False, "JAK2"), "XPUB_LOW_2": _xpub_named(False, "PIK3CA"),
             "ORACLE_MIN_PUB": gen_code("R15_oracle_centering.py", r"^MIN_PER_DOC = (\d+)"),
             "ORACLE_MIN_TARGET": gen_code("R15_oracle_centering.py", r"if len\(d\) < (\d+):"),
             "ORACLE_NO_DIRECTION": _claim(_oracle_schemes_disagree, "disagree", "the two ways of combining move in opposite directions in B and C"),
             "OA_AUC_A_BEFORE": gen_oa_auc("auc_raw"), "OA_AUC_A_AFTER": gen_oa_auc("auc_centered"),
             "OA_POOL_A_BEFORE": gen_oa_auc("auc_raw", pooled=True), "OA_POOL_A_AFTER": gen_oa_auc("auc_centered", pooled=True),
             "OA_AB_KEPT": gen_oa_drop("A_to_B", "offsets_kept", False), "OA_AB_REMOVED": gen_oa_drop("A_to_B", "offsets_removed", True),
             "OA_AC_KEPT": gen_oa_drop("A_to_C", "offsets_kept", False), "OA_AC_REMOVED": gen_oa_drop("A_to_C", "offsets_removed", True),
             "OA_STAY_BELOW": _claim(_oa_stay_below, "stay below", "after the same removal B and C are below A and both paired drops lie above zero"),
             "OA_STAYS_BELOW": _claim(_oa_stay_below, "stays below", "after the same removal B and C are below A and both paired drops lie above zero"),
             "OA_AC_SMALLER": _claim(_oa_ac_smaller, "smaller", "the removal lowers the A to C drop by more than 0.03"),
             "OA_AB_LITTLE": _claim(_oa_ab_little, "changes little", "the removal changes the A to B drop by under 0.02"),
             "RV_AUC_AURKA": gen_rv_auc("AURKA"), "RV_AUC_CDK9": gen_rv_auc("CDK9"),
             "RV_REVERSE": _claim(_rv_reverse, "in reverse", "inside each dominant document the AUC is below 0.45"),
             "RV_BELOW_RANGE": _claim(_rv_two_below, "below its central 95% range", "both pairs lie below shuffled ranges centred near 0.5"),
             "RV_TWO_SIDE": _claim(_rv_two_below, "lie below", "both pairs lie below shuffled ranges centred near 0.5"),
             "RV_N_PAIRS": lambda: str(_r48()["shuffle_within_publications"]["n_pairs"]),
             "RV_N_BELOW_LINE": lambda: str(_r48()["shuffle_within_publications"]["n_below_line"]),
             "RV_N_MARKED": _claim(_rv_four, "four", "exactly these four pairs below the line differ after correction"),
             "RV_ALPHA": lambda: f"{_r48()['shuffle_within_publications']['alpha']:.2f}",
             "RV_OBS_AURKA": gen_rv_obs("AURKA_unseen_same"), "RV_RANGE_AURKA": gen_rv_range("AURKA_unseen_same"),
             "RV_OBS_CDK9": gen_rv_obs("CDK9_unseen_same"), "RV_RANGE_CDK9": gen_rv_range("CDK9_unseen_same"),
             "RV_OBS_THROMBIN": gen_rv_obs("THROMBIN_unseen_future"), "RV_RANGE_THROMBIN": gen_rv_range("THROMBIN_unseen_future"),
             "RV_OBS_CDK4": gen_rv_obs("CDK4_unseen_future"), "RV_RANGE_CDK4": gen_rv_range("CDK4_unseen_future"),
             "RV_THROMBIN_SIDE": _claim(_rv_thrombin, "lies just below a range that is itself below 0.5", "THROMBIN is just below a range wholly under 0.5"),
             "RV_CDK4_SIDE": _claim(_rv_cdk4, "lies above its range", "CDK4 is above its shuffled range"),
             "WB_SAME_WEIGHT": _claim(lambda: len(_wb()["same_weight_in_both"]) == 3, "the same weight in both conditions", "three shared weightings are saved"),
             "WB_MEAN": gen_wb("mean_of_B_and_C_sizes"), "WB_B": gen_wb("B_sizes"), "WB_C": gen_wb("C_sizes"), "WB_OWN": gen_wb("own"),
             "WB_ABOUT": gen_wb_about,
             "WB_DEPENDS": _claim(_wb_depends, "depends on the weights chosen", "some shared-weight intervals lie above zero and some include it"),
             # matching the test sets and changing one factor at a time
             "MATCH_SIM_GROUPS": gen_code("E1_matched_composition.py", r"^def subsample_equalize_sim\(data, n_bins=(\d+), min_per_bin=\d+\):"),
             "MATCH_SIM_CAP": gen_code("E1_matched_composition.py", r"^def subsample_equalize_sim\(data, n_bins=\d+, min_per_bin=(\d+)\):"),
             "MATCH_ERR_GROUPS": gen_code("E1_matched_composition.py", r"^def subsample_equalize_sim_err\(data, n_bins=(\d+), min_per_bin=\d+\):"),
             "MATCH_ERR_CAP": gen_code("E1_matched_composition.py", r"^def subsample_equalize_sim_err\(data, n_bins=\d+, min_per_bin=(\d+)\):"),
             "IPW_GROUPS": gen_code("E1_matched_composition.py", r"^    n_bins = (\d+)$"),
             "MATCH_RANGE": _claim(_matching_range_lines, "2nd to the 98th percentile", "all three matching methods use the 2nd to 98th percentile range"),
             "MATCH_SAME_COUNTS": _claim(_matching_equalises_error_counts, "the same number", "the joint subsample keeps equal error and non-error counts across conditions"),
             "MD_REPEATS": gen_md_repeats, "MD_SEEDS": gen_md_seeds,
             "MD_MIN_KIND": gen_code("R45_matching_draws.py", r"^MIN_CLASS = (\d+)"),
             "MD_N_EVERY": gen_md_n("every"), "MD_N_HALF": gen_md_n("half"), "MD_N_EVER": gen_md_n("ever"),
             "MD_CI_EVERY": gen_md_ci("every"), "MD_CI_HALF": gen_md_ci("half"), "MD_CI_EVER": gen_md_ci("ever"),
             "MD_RAW_EVERY": gen_md_raw("every"), "MD_RAW_HALF": gen_md_raw("half"), "MD_RAW_EVER": gen_md_raw("ever"),
             "MD_SHARE_EVERY": gen_md_share("every"), "MD_SHARE_HALF": gen_md_share("half"),
             "MD_SHARE_EVER": gen_md_share("ever"), "MD_SHARE_RANGE": gen_md_share_range,
             "MD_HALF_LEFT_N": gen_md_half_left_n, "MD_HALF_LEFT": gen_md_half_left,
             "MD_TWO_ABOVE": _claim(_md_two_above, "lie above zero", "the averaged intervals of the every-repeat and half sets lie above zero"),
             "MD_EVER_INCLUDES": _claim(_md_ever_includes, "includes zero", "the averaged interval of the ever-scored set includes zero"),
             "MD_STABLE": _claim(_md_stable, "stays the same", "each averaged interval keeps its side with further seeds and more draws"),
             "MD_EXTRA_BLOCKS": gen_md_extra_blocks,
             "MD_CHECK_DRAWS": gen_saved("R45_matching_draws.json", "check_draws"),
             "MD_SINGLE_MEDIAN": gen_md_single("median_drop", lambda x: f"{x:.3f}"),
             "MD_SINGLE_LO": gen_md_single("drop_p2_5", lambda x: f"{x:.3f}"),
             "MD_SINGLE_HI": gen_md_single("drop_p97_5", lambda x: f"{x:.3f}"),
             "MD_SINGLE_NMIN": gen_md_single("n_scored_min", str), "MD_SINGLE_NMAX": gen_md_single("n_scored_max", str),
             "MD_SINGLE_ABOVE": gen_md_single("share_of_repeats_interval_above_zero", lambda x: f"{100 * x:.0f}%"),
             "MD_WEAK": _claim(_md_weak, "weak", "the intervals sit at or near zero and most single repeats include it"),
             "MD_PART": _claim(_md_part, "part of the drop", "each averaged drop is above zero and below the unmatched drop"),
             "MD_ERR_SHARE": lambda: f"{100 * _md_err()['share_like_for_like']:.0f}%",
             "MD_ERR_N": lambda: str(_md_err()["n_targets"]),
             "MD_ERR_RAW": lambda: f"{_md_err()['raw_drop_same_targets']:.3f}",
             "MD_ERR_INCLUDES": _claim(_md_err_includes, "includes zero", "every averaged interval of the match with errors includes zero"),
             "MODEL_DROPS_EXCLUDE": _claim(_model_drops_exclude_zero, "both exclude zero",
                         "the paired A to B intervals of the random forest and the GNN lie above zero"),
             "GNN_SMALLER": _claim(_gnn_smaller, "smaller", "the GNN drop is the smallest of the three"),
             "BC_SHIFT_LARGEST": _claim(_bc_shift_largest, "lies furthest",
                         "B to C with equal weight has the largest publication-level shift of six"),
             "AC_SHIFT_LESS": _claim(_ac_shift_smaller, "less",
                         "A to C shifts less than B to C and keeps the publication-level interval in Table 1"),
             "T1_AC_EQUAL_TARGET": gen_ac_target,
             "AC_TARGET_EXCLUDES": _claim(lambda: _ac_target()["ci"][0] > 0, "also excludes zero",
                         "the target-level A to C interval lies above zero"),
             "CF_EACH_HALF": _claim(lambda: _cf("range_restriction") > 0.5 and _cf("error_floor_elevation") > 0.5, "more than half", "each single-factor change reproduces more than half the binned drop"),
             "CF_OVER_ALL": _claim(lambda: _cf("range_restriction") + _cf("error_floor_elevation") > 1, "more than the whole drop", "the two shares add to more than one"),
             "BINNED_B_HIGHER": _claim(_binned_b_above_unbinned, "higher", "the binned B AUC is above the unbinned pooled B AUC"),
             "TOP_GROUP_RATIOS": _claim(_largest_ratios_are_top_groups, "largest in the three groups from 0.7 up", "the three largest B to A ratios are the three top groups"),
             # how the nine reliability scores are calculated
             "NEIGHBOUR_COUNT_CUT": gen_code("ad_metric_breadth_producer.py", r'out\["n_neighbors_gt04"\] = -\(sims > ([0-9.]+)\)', str),
             "SCORE_INPUTS_SAME": _claim(_score_models_same_inputs, "the same inputs", "the score models build the same inputs as the main model"),
             "SCORE_RF_TREES": gen_code("E8b_model_scores_full.py", r"rf = RandomForestRegressor\(n_estimators=(\d+),"),
             "SCORE_RF_MAXF": gen_code("E8b_model_scores_full.py", r"n_estimators=\d+, max_features=([0-9.]+),", str),
             "BAG_COUNT": gen_code("E8b_model_scores_full.py", r"^N_BAGS = (\d+)"),
             "BAG_TREES": gen_code("E8b_model_scores_full.py", r"m = lgb\.LGBMRegressor\(n_estimators=(\d+), \*\*params\)"),
             "CONF_CAL_SHARE": gen_code("E8b_conformal_oof.py", r"n_cal = max\(\d+, int\(([0-9.]+) \* len\(train\)\)\)", _percent),
             "CONF_CAL_MIN": gen_code("E8b_conformal_oof.py", r"n_cal = max\((\d+), int\("),
             "CONF_FOLDS": gen_code("E8b_conformal_oof.py", r"^N_FOLDS = (\d+)"),
             "CONF_MAIN_TREES": gen_code("E8b_conformal_oof.py", r"main = lgb\.LGBMRegressor\(n_estimators=(\d+),"),
             "CONF_DIFF_TREES": gen_code("E8b_conformal_oof.py", r"diff = lgb\.LGBMRegressor\(n_estimators=(\d+),"),
             "CONF_FLOOR": gen_code("E8b_conformal_oof.py", r"sig_te = np\.maximum\(diff\.predict\(Xte\), ([0-9.]+)\)", str),
             "CONF_QUANTILE": gen_code("E8b_conformal_oof.py", r"np\.quantile\(s_cal, ([0-9.]+)\)", str),
             "CONF_FOLD_SEED": gen_code("E8b_conformal_oof.py", r"^FOLD_SEED = (\d+)", str),
             "CONF_COUNTS_AGREE": _claim(_conformal_tree_counts_agree, "the same number of trees", "the fold models and the final model use the same tree count"),
             # results for the nine reliability scores
             "SCORE_TABLE": gen_score_table,
             "NINE_FALL": _claim(_nine_fall, "all nine scores", "every score has a lower mean in B than in A"),
             "SCORES_INCLUDE_AD": _claim(_nine_include_ad, "the AD among them", "the nine scores include the primary AD"),
             "FIRST_YEAR_RECORDS": _claim(_first_year_from_target_ic50, "IC50 records",
                         "the first year comes from all IC50 records of that target"),
             "COV_POOLED": _claim(_cutoff_coverage_pooled, "all pooled", "the 0.35 coverage values pool all molecules"),
             "SIM_C_LO": _sim_c(min), "SIM_C_HI": _sim_c(max),
             "MODEL_A_ABOVE": _claim(lambda: _model_above_chance("A"), "above 0.5", "all three model-score intervals are above 0.5 in A"),
             "MODEL_C_ABOVE": _claim(lambda: _model_above_chance("C"), "above 0.5", "all three model-score intervals are above 0.5 in C"),
             "MODEL_DROPS_CLEAR": _claim(_model_drops_clear, "excludes zero", "all three model-score drop intervals are above zero"),
             "SCORES_B_TO_C": _claim(_b_to_c_pattern, "change much less", "similarity scores fall by over 0.05 from B to C and model scores move by under 0.025"),
             "FOREST_HIGHER": _claim(_forest_above_ad_means, "smallest in B and largest in C", "the forest mean is above the AD in all three, gap smallest in B and largest in C"),
             "FOREST_CI_A": gen_forest_ci("A"), "FOREST_CI_B": gen_forest_ci("B"), "FOREST_CI_C": gen_forest_ci("C"),
             "FOREST_WHERE": _claim(_forest_pattern, "In A and C", "the paired forest minus AD interval is above zero in A and C and includes zero in B"),
             # descriptor-space scores
             "DESC_COUNT": lambda: str(len(load("R22_descriptor_ad.json")["descriptors"])),
             "DESC_SAME_INPUTS": _claim(_descriptors_are_model_inputs, "the same descriptors", "R22 uses the model's descriptor list"),
             "DESC_RIDGE": gen_code("R22_descriptor_ad.py", r"^RIDGE = ([0-9e.-]+)", str),
             "DESC_AGREE": _claim(_two_descriptor_scores_agree, "agree to three decimals", "leverage and Mahalanobis mean AUCs agree"),
             "DESC_WEAK_A": _claim(_descriptor_weak_in_a, "far below", "leverage in A is above 0.5 and its interval lies below the fingerprint AD's, with the anchor reproduced"),
             "DESC_BC_CHANCE": _claim(lambda: all(_lev(c)["ci"][0] < 0.5 < _lev(c)["ci"][1] for c in "BC"), "include 0.5", "the leverage intervals in B and C include 0.5"),
             "DESC_OVERLAP": _claim(_descriptor_means_fall_intervals_overlap, "overlaps", "leverage means fall while its A interval overlaps those of B and C"),
             "FINGERPRINT_BITS": gen_fingerprint_bits,
             # descriptor drops, and worded claims checked by R36
             "LEV_DROP_AB": gen_desc_drop("A_minus_B"), "LEV_DROP_AC": gen_desc_drop("A_minus_C"),
             "LEV_DROP_AB_ZERO": _claim(lambda: _desc_drop("A_minus_B")["ci"][0] < 0 < _desc_drop("A_minus_B")["ci"][1], "includes zero", "the leverage A minus B interval includes zero"),
             "LEV_DROP_AC_EDGE": _claim(lambda: 0 < _desc_drop("A_minus_C")["ci"][0] < 0.01, "just above zero", "the leverage A minus C interval starts just above zero"),
             "MAHA_DROPS_SAME": _claim(_mahalanobis_drops_same, "the same values", "the Mahalanobis drops print the same as the leverage drops"),
             "TWO_MOSTLY_WITHIN": _claim(_mostly_within_one_publication, "mostly reflects", "over 80% of AUC pairs lie inside the largest publication for AURKA and CDK9"),
             "CAP_ABOUT_HALF": _claim(lambda: 0.45 <= _claims()["matching"]["kept_share"] <= 0.55, "about half", "the cap keeps 45 to 55 percent of the molecules"),
             "LOW_GROUP_WRONG_WAY": _claim(lambda: _claims()["b_below_0.5"]["ad_auc_inside_group"] < 0.48, "the wrong way", "the AD AUC inside the below-0.5 group of B is under 0.48"),
             # results below chance
             "FIRST_LARGELY": _claim(_expected_mostly_from_observed_low, "largely", "pairs already below the line supply over 70% of the first test's expected count"),
             "FIRST_MOST_OF_IT": _claim(_expected_mostly_from_observed_low, "most", "pairs already below the line supply over 70% of the first test's expected count"),
             "SECOND_FEWER": _claim(_second_fewer_in_a_and_b, "fewer", "A and B have fewer low pairs than the across-publication test expects"),
             "SECOND_C_CLOSE": _claim(_second_c_close, "close to", "the C count is within one of the across-publication expectation"),
             "NO_CELL_EXCESS": _claim(_no_cell_excess, "no condition", "the across-publication test expects at least the observed count in each condition and in total"),
             "SAME_EQUAL": _claim(_same_score_equal_for_most, "equal", "same training sets, and the own-publication neighbour is clearly closest for most molecules"),
             "WB_LOW_SHARE_B": gen_share("fig_similarity_bins.json", "cells", "unseen_same", "bins", 0, "share_of_compounds"),
             "WB_LOW_SHARE_C": gen_share("fig_similarity_bins.json", "cells", "unseen_future", "bins", 0, "share_of_compounds"),
             "WS_C_NONE": _claim(_ws_c_none, "no tested cutoff met the limit", "no cutoff meets the limit on the whole C set"),
             "WS_B_TOP_ONLY": _claim(_ws_b_top_only, "only the highest cutoff", "only the top cutoff meets the limit on the whole B set"),
             "WS_A_ALL_ABOVE": _claim(_ws_a_all_above_first, "every tested cutoff", "every A cutoff from the lowest passing one up passes"),
             "WS_SAME_CUTOFFS": _claim(_ws_same_cutoffs, "the same cutoffs", "the sweep on the split targets gives the same passing cutoffs"),
             "WS_N_CUTS": lambda: str(_ws("A")["n_cutoffs_scored"]),
             "WS_A_N_MEET": lambda: str(len(_ws("A")["meeting_limit"])),
             "WS_A_FIRST": gen_ws("A", "first", "cutoff", lambda x: f"{x:g}"),
             "WS_A_SHARE": gen_ws("A", "first", "share_large_inside", lambda x: f"{100 * x:.1f}%"),
             "WS_A_COV": gen_ws("A", "first", "coverage", lambda x: f"{100 * x:.0f}%"),
             "WS_B_CUT": gen_ws("B", "first", "cutoff", lambda x: f"{x:g}"),
             "WS_B_SHARE": gen_ws("B", "first", "share_large_inside", lambda x: f"{100 * x:.1f}%"),
             "WS_B_N": gen_ws("B", "first", "n_inside", lambda x: f"{x:,}"),
             "WS_B_COV": gen_ws("B", "first", "coverage", lambda x: f"{100 * x:.2f}%"),
             "WS_C_LOW": gen_ws("C", "lowest", "share_large_inside", lambda x: f"{100 * x:.1f}%"),
             "WS_C_LOW_CUT": gen_ws("C", "lowest", "cutoff", lambda x: f"{x:g}"),
             "WS_C_LOW_N": gen_ws("C", "lowest", "n_inside", lambda x: f"{x:,}"),
             "WS_C_LOW_COV": gen_ws("C", "lowest", "coverage", lambda x: f"{100 * x:.2f}%"),
             "CF_A": lambda: str(_seeds_together("A")["n_cutoff_fails_on_whole_set"]),
             "CF_B": lambda: str(_seeds_together("B")["n_cutoff_fails_on_whole_set"]),
             "CF_C": lambda: str(_seeds_together("C")["n_cutoff_fails_on_whole_set"]),
             "CF_MISS_A": lambda: str(_seeds_together("A")["n_missed"]),
             "CF_MISS_B": lambda: str(_seeds_together("B")["n_missed"]),
             "CF_MISS_C": lambda: str(_seeds_together("C")["n_missed"]),
             "CF_MOSTLY": _claim(_misses_mostly_certain, "mostly", "most B misses and every C miss were at cutoffs that fail on the whole set"),
             "WS_B_BOTH_TOP": _claim(_b_passes_only_at_top, "used that highest cutoff", "every B pass on both halves is at the top cutoff and C has none"),
             "TWO_BELOW_LINE": _claim(_two_below_line, "are two of the", "AURKA and CDK9 in B are below 0.45"),
             "LINE_RANGE_A": gen_line_range("seen_same"), "LINE_RANGE_B": gen_line_range("unseen_same"),
             "LINE_RANGE_C": gen_line_range("unseen_future"), "LINE_RANGE_ALL": gen_line_range("total"),
             "LINE_RANGE_B_EDGE": _claim(_ranges_pattern, "only just below", "A and the total are under their ranges, B is one under, C is inside"),
             "GC_BOTH_SIDES": _claim(_both_sides_everywhere, "every target has molecules on both sides of the cutoff", "all targets have both sides at 0.35"),
             "GC_OPPOSITE": _claim(_bc_signs_opposite, "point in opposite directions", "B and C pooled and per-target gaps differ in sign, per-target intervals include zero"),
             "GC_RMSE_ORDER": _claim(_b_rmse_order, "Without them", "B above C pooled, below C equal-target, and below C pooled without the three"),
             "GC_B_WEIGHT": _claim(_b_sign_not_from_size_weight, "keeps the negative sign", "size-weighted B gap stays negative while pooled is positive"),
             "GC_C_WEIGHT": _claim(_c_sign_with_size_weight, "the same sign as the pooled gap", "size-weighted C gap has the pooled sign"),
             "GC_STRICT_B": _claim(_strict_b_below_zero, "Both intervals lie below zero", "B gaps at 0.6 and 0.7 are below zero"),
             "GC_STRICT_C": _claim(_strict_c_only_07, "includes zero at 0.6 and lies below zero at 0.7", "C gap interval at 0.6 and 0.7"),
             "GC_A_ALWAYS": _claim(_a_always_feasible, "in every split with every seed", "A feasible in all splits for all seeds"),
             "GC_B_TOP": _claim(_b_table_is_top, "at the top of this range", "the seed-42 B optimism is the largest of the five"),
             "GC_B_POSITIVE": _claim(_b_optimism_positive_every_seed, "positive with every seed", "B mean optimism above zero for all seeds"),
             "GC_B_SKIP": _claim(_one_target_skipped_b, "This skips one target, MTOR, in B and none in A or C", "only MTOR in B has too few publications"),
             "GC_FEW_OUT_A": gen_count("R38_gate_checks.json", "per_target_gap", "0.35", "A", "targets_few_out"),
             "GC_KEPT42_A": gen_count("R38_gate_checks.json", "calibration_splits", "42", "A", "n_delivered_within_limit"),
             "GC_FEW_OUT_B": gen_count("R38_gate_checks.json", "per_target_gap", "0.35", "B", "targets_few_out"),
             "GC_KEPT_B": gen_calib_sum("B", "n_delivered_within_limit"),
             "GC_FEAS_B": gen_calib_sum("B", "n_feasible"),
             "GC_KEPT_C": gen_calib_sum("C", "n_delivered_within_limit"),
             "GC_FEAS_C": gen_calib_sum("C", "n_feasible"),
             "GC_EVN_LO_B": gen_calib_n("B", 0),
             "GC_EVN_HI_B": gen_calib_n("B", 1),
             "GC_EVN_MED_B": gen_calib_median42("B"),
             "GC_MED_MIN_B": gen_calib_median("B", min),
             "GC_MED_MAX_B": gen_calib_median("B", max),
             "GC_GAP06_B": gen_gap_at("0.6", "B"),
             "GC_N06_B": gen_count("R38_gate_checks.json", "per_target_gap", "0.6", "B", "n_targets"),
             "GC_SMALL06_B": gen_count("R38_gate_checks.json", "per_target_gap", "0.6", "B", "targets_few_in"),
             "GC_GAP07_B": gen_gap_at("0.7", "B"),
             "GC_N07_B": gen_count("R38_gate_checks.json", "per_target_gap", "0.7", "B", "n_targets"),
             "GC_SMALL07_B": gen_count("R38_gate_checks.json", "per_target_gap", "0.7", "B", "targets_few_in"),
             "GC_EVN_LO_C": gen_calib_n("C", 0),
             "GC_EVN_HI_C": gen_calib_n("C", 1),
             "GC_EVN_MED_C": gen_calib_median42("C"),
             "GC_MED_MIN_C": gen_calib_median("C", min),
             "GC_MED_MAX_C": gen_calib_median("C", max),
             "GC_GAP06_C": gen_gap_at("0.6", "C"),
             "GC_N06_C": gen_count("R38_gate_checks.json", "per_target_gap", "0.6", "C", "n_targets"),
             "GC_SMALL06_C": gen_count("R38_gate_checks.json", "per_target_gap", "0.6", "C", "targets_few_in"),
             "GC_GAP07_C": gen_gap_at("0.7", "C"),
             "GC_N07_C": gen_count("R38_gate_checks.json", "per_target_gap", "0.7", "C", "n_targets"),
             "GC_SMALL07_C": gen_count("R38_gate_checks.json", "per_target_gap", "0.7", "C", "targets_few_in"),
             "GC_FEW_IN_C": gen_count("R38_gate_checks.json", "per_target_gap", "0.35", "C", "targets_few_in"),
             "GC_MIN_OUT_A": gen_count("R38_gate_checks.json", "per_target_gap", "0.35", "A", "min_n_out"),
             "GC_FEW": gen_count("R38_gate_checks.json", "few_below"),
             "GC_TOP_SHARE": gen_share("R38_gate_checks.json", "top_share_squared_error_B"),
             "GC_TOP_NAMES": lambda: "{}, {} and {}".format(*_gc()["top_squared_error_targets_B"]),
             "GC_RMSE_POOLED_B": gen_gc("pooling", "B", "rmse", "pooled"),
             "GC_RMSE_EQ_B": gen_gc("pooling", "B", "rmse", "equal_target"),
             "GC_RMSE_REST_B": gen_gc("pooling", "B", "rmse_without_top", "pooled"),
             "GC_WEIGHTED_B": gen_gc("per_target_gap", "0.35", "B", "weighted_by_target_size", fmt="{:+.3f}"),
             "GC_RMSE_POOLED_C": gen_gc("pooling", "C", "rmse", "pooled"),
             "GC_RMSE_EQ_C": gen_gc("pooling", "C", "rmse", "equal_target"),
             "GC_RMSE_REST_C": gen_gc("pooling", "C", "rmse_without_top", "pooled"),
             "GC_WEIGHTED_C": gen_gc("per_target_gap", "0.35", "C", "weighted_by_target_size", fmt="{:+.3f}"),
             "GC_POOLED_REST_B": gen_gc("pooling", "B", "pooled_gap_without_top", fmt="{:+.3f}"),
             "GC_EQ_REST_B": gen_gc("pooling", "B", "per_target_gap_without_top", fmt="{:+.3f}"),
             "GC_POOLED_REST_C": gen_gc("pooling", "C", "pooled_gap_without_top", fmt="{:+.3f}"),
             "GC_MIN_SIDE": gen_code("fig_gate_tradeoff.py", r"^MIN_SIDE = (\d+)"),
             "GC_MIN_INSIDE": gen_code("R10_calibrated_gate.py", r"^MIN_INSIDE = (\d+)"),
             "GC_MIN_DOCS": gen_code("R10_calibrated_gate.py", r"^MIN_DOCS = (\d+)"),
             "GC_N_SPLIT": gen_code("R10_calibrated_gate.py", r"^N_SPLIT = (\d+)"),
             "GC_SEEDS": gen_code("R10_calibrated_gate.py", r"^ROBUSTNESS_SEEDS = \[([\d, ]+)\]", str),
             "GC_B_WIDE": _claim(_b_gap_reaches_low, "reaches well below zero", "the B gap interval reaches below -0.1"),
             "GC_PART": _claim(_three_explain_part, "only part", "more than half of the B gap difference remains without the three"),
             "GC_A_KEEPS": _claim(_a_keeps_limit, "keeps the 15% limit", "the A mean delivered error is within 15%"),
             "GC_A_WORKS": _claim(_a_gate_works, "works as intended", "in A the inside group has fewer large errors and lower RMSE"),
             "GC_MANY_SMALL": _claim(_many_targets_small, "Many of these targets", "at least one in six targets has few molecules inside at 0.6 and 0.7"),
             "GC_MOST_LOST": _claim(_strict_loses_most, "most molecules", "B and C keep under half at 0.6 and 0.7"),
             "GC_NOT_CARRY": _claim(_strict_error_not_carried, "does not carry over", "B and C error shares at 0.7 are well above A"),
             "GC_SAME_PATTERN": _claim(_same_pattern_every_seed, "This contrast in how often a cutoff is found, and in the optimism, appears", "A honest, B and C infeasible at times and optimistic, for every seed"),
             "GC_SMALL_SHARE": _claim(_bc_small_share, "a very small share of the molecules", "B and C keep under 5% for every seed"),
             "GC_A_BOTH_SIDES": _claim(_a_both_sides, "fall on both sides", "some but not all A splits stay within the limit"),
             "GC_COV_LO_B": gen_cov_range("B", 0),
             "GC_COV_HI_B": gen_cov_range("B", 1),
             "GC_COV_LO_C": gen_cov_range("C", 0),
             "GC_COV_HI_C": gen_cov_range("C", 1),
             "AD_AB_ABOVE": _claim(_ab_above_chance, "better than chance",
                         "both intervals of A and of B lie above 0.5"),
             "AD_C_AT_CHANCE": _claim(_c_includes_chance, "includes 0.5",
                         "both intervals of C include 0.5"),
             "PUB_STEP_EXCLUDES": _claim(_pub_step_excludes_zero, "excludes zero under all three ways of combining targets",
                         "every A to B interval in Table 1 is above zero"),
             "TIME_STEP_SMALLER": _claim(_time_step_smaller, "smaller than the drop from A to B under all three ways",
                         "every B to C estimate is positive and below its A to B estimate"),
             "TIME_STEP_ZERO": _claim(_time_step_zero, "includes zero when targets are weighted by size and when all molecules are pooled",
                         "only the size-weighted and pooled B to C intervals include zero"),
             "DROP_IN_EVERY_CHECK": _claim(_publication_drop_in_every_check, "every row",
                         "the AD AUC is lower in B than in A in every check of main Table 2"),
             "S2_ABOUT_HALF": _claim(_s2_keeps_about_half, "about half",
                         "S2 keeps 45% to 55% of the margin of A, at the original and at equal sizes"),
             "CM_KEPT_A": gen_cm("A", "n_within_limit", str), "CM_FEAS_A": gen_cm("A", "n_feasible", str),
             "CM_MED_PTS_A": gen_cm("A", "miss_excess_median", lambda x: f"{100 * x:.0f}"),
             "CM_MED_PTS_B": gen_cm("B", "miss_excess_median", lambda x: f"{100 * x:.0f}"),
             "CM_MED_PTS_C": gen_cm("C", "miss_excess_median", lambda x: f"{100 * x:.0f}"),
             **{f"CM_MEAN_PCT_{c}": gen_cm(c, "mean_eval_err_in", lambda x: f"{100 * x:.1f}%") for c in "ABC"},
             **{f"CM_NOCUT_PCT_{c}": gen_cm(c, "large_error_share_without_cutoff", lambda x: f"{100 * x:.1f}%") for c in "ABC"},
             **{f"CM_NOCUT_{c}": gen_cm(c, "large_error_share_without_cutoff", lambda x: f"{x:.3f}") for c in "ABC"},
             **{f"CM_MED_{c}": gen_cm(c, "miss_excess_median", lambda x: f"{x:.3f}") for c in "ABC"},
             **{f"CM_MAX_{c}": gen_cm(c, "miss_excess_max", lambda x: f"{x:.3f}") for c in "ABC"},
             **{f"CM_MEAN_{c}": gen_cm(c, "mean_eval_err_in", lambda x: f"{x:.3f}") for c in "ABC"},
             "CM_SEED_LO_A": gen_cm_seed("A", 0), "CM_SEED_HI_A": gen_cm_seed("A", 1),
             "CAL_A_OFTEN_MISSED": _claim(_cm_a_often_missed, "also misses it in more than half of its splits", "A misses the limit in most of its splits"),
             "CAL_BY_LITTLE": _claim(_cm_by_much_less, "by much less", "the typical miss in A is far smaller than in B and C"),
             "CAL_CLOSE": _claim(_cm_a_close_to_limit, "close to", "without a cutoff A is within a point of the limit and B and C are far above"),
             "CM_ONE_SEED_ABOVE": _claim(_cm_one_seed_above, "above the limit with one seed", "exactly one seed has a mean A error share above 15%"),
             **{f"SC_{c}0{cut[2]}": gen_strict_change(cut, c) for c in "ABC" for cut in ("0.6", "0.7")},
             "SC_C_BETTER": _claim(_strict_c_better, "separate better", "both C changes from 0.35 lie below zero"),
             "SC_C_BELOW": _claim(_strict_c_better, "lie below zero", "both C changes from 0.35 lie below zero"),
             "SC_B_NOT_SHOWN": _claim(_strict_b_not_shown, "include zero", "both B changes favour the stricter cutoff but include zero"),
             "SC_A_ABOVE": _claim(_strict_a_less, "lie above zero", "both A changes from 0.35 lie above zero"),
             "AR_NO_RESPONSE": _claim(_ar_no_response, "our target lookup received no response", "AR alone was not downloaded, and its lookup got no response"),
             "ONE_FEW_RECORDS": _claim(lambda: len(_r46()["too_few_records"]) == 1, "one candidate", "exactly one downloaded candidate had too few records"),
             "N_FAILED_RULES": lambda: str(len(_r46()["failed_split_rules"])),
             "N_FAILED_TRAIN": lambda: str(len(_failed()[0])),
             "FAILED_TEST_NAME": lambda: _failed()[1],
             "TIE_FIRST": _claim(_ties_take_first_in_file, "comes first in the downloaded file", "every tied molecule takes the tied publication that comes first in the file"),
             "TIE_N": lambda: f"{_tie('tied'):,}", "TIE_TOTAL": lambda: f"{_tie('molecules'):,}",
             "TIE_SHARE": lambda: f"{100 * _tie('tied') / _tie('molecules'):.1f}%",
             "CS_N_SAME": lambda: str(_cs()["n_same"]), "CS_N_OTHER": lambda: str(_cs()["n_other"]),
             "CS_N_BOTH": lambda: str(_cs()["n_both"]),
             "CS_SAME_BOTH": lambda: f"{_cs()['same_on_both']:.3f}", "CS_OTHER_BOTH": lambda: f"{_cs()['other_on_both']:.3f}",
             "CS_DIFF_CI": lambda: f"{_cs()['difference_on_both']:.3f} [{_cs()['difference_ci'][0]:.3f}, {_cs()['difference_ci'][1]:.3f}]",
             "CS_SETS_DIFFER": _claim(_cs_sets_differ, "differ", "the two range-matched means cover different targets"),
             "DROP_RF_CI": gen_r8_drop_ci("rf_tree_variance"), "DROP_BAG_CI": gen_r8_drop_ci("lgb_bag_variance"),
             "CAL_OFTEN_FAILS": _claim(_calibrated_cutoff_often_fails, "usually",
                         "in B and C a cutoff is found less often than in A and under a quarter of found ones keep the limit"),
             "OLD_RULE_SHARE": gen_share("R39_old_molecule_exclusion.json", "share", "old_rule", nd=1),
             "LARGE_REST_FIRST": gen_count("R25_multiseed_B.json", "exclude_large_doc", "42", "n_targets"),
             "LARGE_REST_THIRD": gen_count("R25_multiseed_B.json", "exclude_large_doc", "44", "n_targets")}

def _node(obj, path):
    """walk() without the numeric requirement: return whatever node path names.

    Supports dotted keys, [n] list indices, and [field==value] to pick one
    record out of a list of records.
    """
    path = path.strip().strip("`")
    while path:
        m = re.match(r"^\[(\d+)\]\.?", path)
        if m:
            obj = obj[int(m.group(1))]; path = path[m.end():]; continue
        m = re.match(r"^\[\s*(\w+)\s*==\s*([^\]]+?)\s*\]\.?", path)
        if m:
            key, want = m.group(1), m.group(2).strip().strip("'\"")
            obj = next(r for r in obj if str(r.get(key)) == want)
            path = path[m.end():]; continue
        if not isinstance(obj, dict): raise KeyError(path)
        c = sorted([k for k in obj if path == k or path.startswith(k + ".") or path.startswith(k + "[")],
                   key=len, reverse=True)
        if not c: raise KeyError(path)
        k = c[0]; obj = obj[k]; path = path[len(k):].lstrip(".")
    return obj

def walk(obj, path):
    path = path.strip().strip("`")
    neg = path.startswith("-")
    if neg: path = path[1:].strip()
    obj = _node(obj, path)
    if isinstance(obj, bool) or not isinstance(obj, (int, float)):
        raise TypeError("not numeric")
    return -obj if neg else obj

# ---------------------------------------------------------------------------
# Expression resolution.
#
# Many manifest paths are derivations, not plain JSON pointers:
#
#   a ; b                      a point estimate followed by its interval
#   a - b,  a / b              differences and ratios
#   (a - 0.5) / (b - 0.5)      margin-over-chance fractions
#   SUM|COUNT|MIN|MAX|MEDIAN|LEN(x.<target>.y)    aggregations over targets
#   list[field==value].leaf    one record picked out of a list
#
# walk() cannot evaluate any of these. Before this layer existed they raised,
# were swallowed by a bare `except`, and fell through to the manifest's
# remembered value -- which the report then labelled "audit-verified" even
# though nothing had re-derived it. Resolving them here turns those remembered
# numbers into live bindings that fail loudly when an artifact changes.
#
# Binary operators must be surrounded by spaces, because key names themselves
# contain hyphens (e.g. `deltas.S-A.mean`). A plain pointer is always tried
# first, so hyphenated keys keep working.
# ---------------------------------------------------------------------------
AGG = {"SUM": lambda xs: float(sum(xs)), "COUNT": lambda xs: float(len(xs)),
       "MIN": lambda xs: float(min(xs)), "MAX": lambda xs: float(max(xs)),
       "MEDIAN": lambda xs: float(statistics.median(xs)),
       "LEN": lambda xs: float(len(xs))}

def _unescape(path):
    """Manifest cells are markdown table cells, so a literal | arrives as \\|."""
    return path.replace("\\|", "|")

def _expand(f, path):
    """Resolve a path containing the <target> wildcard to its list of leaves."""
    pre, rest = path.split("<target>", 1)
    m = re.match(r"([^.]*)\.?(.*)$", rest)
    suffix, tail = m.group(1), m.group(2)
    node = _node(load(f), pre.rstrip("."))
    out = []
    for k, sub in node.items():
        if suffix and not k.endswith(suffix):
            continue
        out.append(_node(sub, tail) if tail else sub)
    if not out:
        raise KeyError(f"<target> matched nothing: {path}")
    return out

def _agg(f, expr):
    """Evaluate SUM/COUNT/MIN/MAX/MEDIAN/LEN, optionally with a predicate."""
    m = re.fullmatch(r"(SUM|COUNT|MIN|MAX|MEDIAN|LEN)\((.+)\)", expr.strip())
    if not m:
        return None
    kind, inner = m.group(1), m.group(2).strip()
    cond = None
    # Spaces around the operator are required: the <target> wildcard contains a
    # bare "<", which must not be mistaken for a comparison.
    cm = re.fullmatch(r"(.+?)\s+(<|>|==|!=)\s+(.+)", inner)
    if cm:
        inner, op, rhs = cm.group(1).strip(), cm.group(2), cm.group(3).strip()
        try:
            cond = (op, float(rhs))
        except ValueError:
            cond = (op, rhs.strip("'\""))     # a string class label, e.g. kinase
    if cond and isinstance(cond[1], str):
        op, want = cond
        vals = [str(x) for x in _expand(f, inner)]
        hit = sum(1 for v in vals if (v == want if op == "==" else v != want))
        return float(hit)
    if "<target>" not in inner:
        node = _node(load(f), inner)
        if kind in ("LEN", "COUNT"):
            return float(len(node))
        vals = [float(x) for x in (node.values() if isinstance(node, dict) else node)]
    else:
        vals = [float(x) for x in _expand(f, inner)]
    if cond:
        op, thr = cond
        test = {"<": lambda v: v < thr, ">": lambda v: v > thr,
                "==": lambda v: v == thr, "!=": lambda v: v != thr}[op]
        return float(sum(1 for v in vals if test(v)))
    return AGG[kind](vals)

def _scalar(f, path):
    """Resolve one path or arithmetic expression to a single float."""
    path = path.strip()
    a = _agg(f, path)
    if a is not None:
        return a
    try:
        return walk(load(f), path)          # plain pointer wins; keeps hyphens working
    except Exception:
        pass
    parts = re.split(r" ([-+*/]) ", path)   # spaces required around operators
    if len(parts) < 3:
        raise KeyError(path)
    expr = []
    for p in parts:
        if p in ("+", "-", "*", "/"):
            expr.append(p); continue
        s, lead, trail = p.strip(), "", ""
        # Strip only parentheses that are unbalanced within this atom, so that a
        # function call such as LEN(targets) keeps its own closing bracket.
        while s.startswith("(") and s.count(")") < s.count("("):
            lead += "("; s = s[1:].strip()
        while s.endswith(")") and s.count("(") < s.count(")"):
            trail += ")"; s = s[:-1].strip()
        try:
            v = float(s)                    # a bare literal such as the 0.5 of a margin
        except ValueError:
            v = _scalar(f, s)
        expr.append(f"{lead}{v!r}{trail}")
    joined = " ".join(expr)
    if not re.fullmatch(r"[-+*/()\d.eE\s]+", joined):
        raise ValueError(f"unsafe expression: {joined}")
    return float(eval(joined, {"__builtins__": {}}, {}))  # numerals/operators only

def md_quote(f, path, recorded):
    """Verify a number that an artifact documents in prose rather than in JSON.

    Not every verified number reaches a JSON file. Some live in the markdown
    companion of an artifact -- a construction note, a reconciliation, a
    one-off check. Those were previously indistinguishable from numbers with no
    source at all, because the manifest could only bind JSON paths, so the
    report labelled them UNTRACED and a reader could reasonably conclude the
    number was invented.

    A row may instead cite `contains: <literal text>` against a .md artifact.
    The check is real: the text must appear verbatim in that file, and the
    recorded value must appear inside the cited text. That proves the number is
    written down in a frozen artifact, which is what UNTRACED should have meant.
    """
    m = re.fullmatch(r"contains:\s*(.+)", path.strip(), re.S)
    if not m:
        return None
    phrase = m.group(1).strip()
    body = (REPORTS / Path(f).name).read_text()
    if phrase not in body:
        raise KeyError(f"cited text absent from {f}: {phrase[:60]!r}")
    bare = recorded.strip().lstrip("+").rstrip("%")
    if bare and bare not in phrase:
        raise ValueError(f"recorded {recorded!r} not inside cited text")
    return recorded

def resolve(f, path):
    """Resolve a manifest path to a float, or to a list for a composite."""
    path = _unescape(path).strip().strip("`")
    if ";" not in path:
        return _scalar(f, path)
    vals = []
    for part in path.split(";"):
        part = part.strip()
        if part.startswith("[") and part.endswith("]") and "==" not in part:
            for sub in part[1:-1].split(","):
                vals.append(_scalar(f, sub.strip()))
            continue
        try:
            vals.append(_scalar(f, part))
        except Exception:
            node = _node(load(f), part.lstrip("-").strip())
            if not isinstance(node, (list, tuple)):
                raise
            sign = -1.0 if part.strip().startswith("-") else 1.0
            vals.extend(sign * float(x) for x in node)
    return vals

# A comma counts as a thousands separator only between digit groups, so that a
# list such as "37, 37, 34" keeps its separators instead of parsing as one number.
_NUM = re.compile(r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")

def fmt_multi(vals, template):
    """Render several values into the shape of a composite recorded value.

    "+0.096 [+0.063, +0.138]" has three numeric slots; each resolved value is
    formatted with fmt_like against the slot it replaces, so signs, decimal
    places and percent signs all follow the manuscript's own print format.
    """
    slots = _NUM.findall(template)
    if len(slots) != len(vals):
        raise ValueError(f"{len(vals)} values for {len(slots)} slots")
    parts = _NUM.split(template)
    out = []
    for i, slot in enumerate(slots):
        out.append(parts[i]); out.append(fmt_like(vals[i], slot))
    out.append(parts[-1])
    return "".join(out)

def fmt_like(val, template):
    """Render val in the same shape as the template string.

    Percent scaling is the subtle part. Some artifacts store a percentage as
    0.82 meaning 82%, others store it as 0.8157 already meaning 0.8%. Choosing
    by magnitude alone silently turns 0.8% into 81.6%, so the scaling is picked
    as whichever one agrees with the value the manifest records.
    """
    t = template.strip()
    pct = "%" in t
    core = t.replace(",", "").replace("%", "").replace("+", "").replace("−", "-").strip()
    if not re.fullmatch(r"-?\d+(\.\d+)?", core):
        raise ValueError("template not a plain number")
    nd = len(core.split(".")[1]) if "." in core else 0
    if pct:
        want = float(core)
        val = val if abs(val - want) <= abs(val * 100 - want) else val * 100
    s = f"{val:,.{nd}f}" if abs(val) >= 1000 else f"{val:.{nd}f}"
    if t.startswith("+") and val > 0: s = "+" + s
    return s + ("%" if pct else "")

def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hand_edited(rendered):
    """Outputs that would lose work if overwritten with `rendered`.

    An existing output is safe to replace when it already equals the new text, or
    when it is exactly what the previous run wrote. Anything else was changed by
    something other than this script. With no record of a previous run, only the
    first case counts as safe.
    """
    state_path = DOCS / STATE
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    bad = []
    for name, new in rendered.items():
        path = DOCS / name
        if not path.exists():
            continue
        old = path.read_text()
        if old != new and _sha(old) != state.get(name):
            bad.append(name)
    return bad


def main():
    missing = [d for d, _ in PAIRS if not (DOCS / d).exists()]
    if missing:
        print("FAILED: missing draft(s): " + ", ".join(missing) + ". Nothing written.")
        return 1
    texts = {out_name: (DOCS / draft).read_text() for draft, out_name in PAIRS}
    rows = {}
    for line in (DOCS / "manuscript_v6_placeholders.md").read_text().splitlines():
        m = re.match(r"\|\s*`([A-Z0-9_]+)`\s*\|(.*?)\|(.*?)\|(.*?)\|(.*?)\|\s*$", line)
        if m:
            tok, what, v5, f, path = [x.strip() for x in m.groups()]
            rows[tok] = (what, v5, f, path)

    used = sorted({tok for t in texts.values()
                   for tok in re.findall(r"\{\{([A-Z0-9_]+)\}\}", t)})
    filled, by_src, gaps, unresolved = {}, {}, [], []
    for tok in used:
        if tok in GENERATED:
            if tok in rows:
                gaps.append((tok, "is a generated token and also has a manifest row"))
                continue
            try:
                filled[tok] = GENERATED[tok]()
                by_src[tok] = "generated from artifacts"
            except Exception as e:
                gaps.append((tok, f"generator failed: {type(e).__name__}: {e}"))
            continue
        if tok in OVERRIDE:
            filled[tok] = OVERRIDE[tok]; by_src[tok] = "audit override"; continue
        if tok not in rows:
            gaps.append((tok, "no manifest row")); continue
        what, v5, f, path = rows[tok]
        if ("UNTRACED" not in f and "UNTRACED" not in path and v5 not in ("", "n/a", "-")
                and not v5.lower().startswith("n/a") and "\\" not in v5):
            try:
                quoted = md_quote(f, path, v5) if f.endswith(".md") else None
                if quoted is not None:
                    filled[tok] = quoted
                    by_src[tok] = f"markdown-verified: {Path(f).name}"
                    continue
                got = resolve(f, path)
                filled[tok] = (fmt_multi(got, v5) if isinstance(got, list)
                               else fmt_like(got, v5))
                by_src[tok] = f"artifact: {Path(f).name}"
                continue
            except Exception as e:
                # record why, so a silent fallback can never pass unnoticed
                unresolved.append((tok, f, path, v5, f"{type(e).__name__}: {e}"))
        if v5 and v5 not in ("", "n/a", "-") and not v5.lower().startswith("n/a") \
                and re.search(r"\d", v5) and "\\" not in v5:
            filled[tok] = v5
            by_src[tok] = "manifest value (audit-verified)" if "UNTRACED" not in f else "manifest value (UNTRACED)"
        else:
            gaps.append((tok, f"no resolvable value ({f})"))

    # cross-check: an artifact value that disagrees with the recorded value by
    # more than rounding is a scaling or path bug, not a correction.
    #
    # Composites ("+0.096 [+0.063, +0.138]") are compared SLOT BY SLOT. A plain
    # float() on the whole string raises, and an earlier version of this check
    # swallowed that exception and skipped the token, so 32 composite tokens --
    # every interval in Table 1, every S-condition delta -- were never
    # drift-checked at all. Three of them carried recorded values whose SIGN
    # disagreed with the artifact. Nothing rendered wrong, because `fmt_multi`
    # raises on a slot-count mismatch and the values come from the artifact,
    # but `fmt_like` picks percent scaling by agreeing with the recorded slot,
    # so a stale slot can silently rescale its own value. That is the bug that
    # once printed 0.019 as "0%".
    def _slots(s):
        out = []
        for m in _NUM.findall(s):
            try:
                out.append(float(m.replace("\u2212", "-").replace(",", "").rstrip("%")))
            except ValueError:
                return None
        return out

    drift = []
    for tok, val in filled.items():
        if not by_src.get(tok, "").startswith("artifact"): continue
        rec = rows[tok][1]
        a, b = _slots(val), _slots(rec)
        if a is None or b is None or not b or len(a) != len(b):
            continue
        if any(abs(x) > 1e-9 and abs(x - y) > max(0.02 * abs(x), 0.0011)
               for x, y in zip(a, b)):
            drift.append((tok, rec, val, by_src[tok]))

    rendered = {name: re.sub(r"\{\{([A-Z0-9_]+)\}\}",
                             lambda m: filled.get(m.group(1), m.group(0)), t)
                for name, t in texts.items()}
    edited = hand_edited(rendered)
    if edited:
        for name in edited:
            print(f"FAILED: {name} was changed by hand since the last fill.")
        print("Nothing written. Move those edits into the matching draft, then delete "
              "or rename the output and run the fill again.")
        return 1
    for name, new in rendered.items():
        (DOCS / name).write_text(new)
    (DOCS / STATE).write_text(json.dumps(
        {name: _sha(new) for name, new in rendered.items()}, indent=1) + "\n")

    rep = ["# Placeholder fill report", "",
           f"- tokens used in the drafts: **{len(used)}**",
           f"- filled: **{len(filled)}**",
           f"- left unfilled: **{len(gaps)}**", "", "## Source of each filled value", "",
           "| source | count |", "|---|---|"]
    from collections import Counter
    for k, v in Counter(by_src.values()).most_common():
        rep.append(f"| {k} | {v} |")
    if unresolved:
        rep += ["", "## Named an artifact but could not be resolved", "",
                "These fell back to the manifest's recorded value. The number is NOT",
                "re-derived from the artifact, so a change in the artifact would not",
                "propagate here. Each row needs either a fixable path or a producer.", "",
                "| token | recorded | artifact | path | why |", "|---|---|---|---|---|"]
        for tok, f, path, v5, why in sorted(unresolved):
            rep.append(f"| `{tok}` | {v5} | {f} | `{path}` | {why} |")
    if drift:
        rep += ["", "## Artifact value disagrees with the recorded value", "",
                "Each row is either a correction the artifact supplies or a bug in the",
                "path or the scaling. Check every one.", "",
                "| token | recorded | filled from artifact | source |", "|---|---|---|---|"]
        rep += [f"| `{t}` | {r} | {v} | {s_} |" for t, r, v, s_ in drift]
    if gaps:
        rep += ["", "## Unfilled (still visible as {{TOKEN}} in the text)", "",
                "| token | reason |", "|---|---|"]
        rep += [f"| `{t}` | {r} |" for t, r in gaps]
    untr = [t for t in filled if by_src[t] == "manifest value (UNTRACED)"]
    if untr:
        rep += ["", "## Filled from the manifest but with no producing artifact", "",
                "These carry the value the manuscript has always quoted, with no artifact",
                "to re-derive them from. Numbers quoted from cited papers belong here;",
                "anything else is unsourced and fails the build.", ""]
        rep += [f"- `{t}` = {filled[t]}" for t in sorted(untr)]
    (DOCS / "fill_report.md").write_text("\n".join(rep) + "\n")

    print(f"tokens used {len(used)} | filled {len(filled)} | unfilled {len(gaps)} | drift {len(drift)}")
    for t_, r_, v_, _s in drift:
        print(f"   DRIFT {t_:<28} recorded {r_:<22} filled {v_}")
    for k, v in Counter(by_src.values()).most_common():
        print(f"   {k:<38}{v}")
    # Count any {{...}} left behind, including a mistyped token such as
    # {{ name }} that the fill pattern would not recognise.
    leftover = sum(len(re.findall(r"\{\{[^{}]*\}\}", t)) for t in rendered.values())
    print(f"\nremaining placeholders in outputs: {leftover}")
    for draft, out_name in PAIRS:
        n = len(re.findall(r"\{\{[A-Z0-9_]+\}\}", (DOCS / draft).read_text()))
        print(f"wrote {out_name} ({n} placeholder uses in {draft})")
    print(f"wrote fill_report.md and {STATE} in {DOCS}")

    # The gate. A number with no artifact behind it used to be reported and then
    # tolerated, so a "needs a producer" note could sit in the report across
    # review rounds without ever blocking anything. Anything unsourced now fails
    # the build, with two deliberate exemptions.
    # An override must not silently contradict its own artifact.
    override_conflicts = []
    for tok in OVERRIDE:
        if tok not in rows:
            continue
        _, v5, af, path = rows[tok]
        if "UNTRACED" in af or "UNTRACED" in path:
            continue
        try:
            got = resolve(af, path)
            shown = fmt_multi(got, OVERRIDE[tok]) if isinstance(got, list) else fmt_like(got, OVERRIDE[tok])
        except Exception:
            continue
        if shown != OVERRIDE[tok]:
            override_conflicts.append((tok, OVERRIDE[tok], shown, af, path))
    for tok, ov, shown, af, path in override_conflicts:
        print(f"\nOVERRIDE   {tok} is pinned to {ov} but {af}:{path} now gives {shown}")

    by_hand = {t for t in filled if by_src[t].startswith(("audit override", "manifest value"))
               and not ALLOW_UNSOURCED.match(t)}
    if by_hand != HAND_SET:
        print(f"\nHAND-SET   S2.7 and the README name three hand-set values. Expected {sorted(HAND_SET)}, "
              f"found {sorted(by_hand)}")
    bad = [t for t in untr if not ALLOW_UNSOURCED.match(t)]
    stuck = [t for t, *_ in unresolved if t not in ALLOW_UNRESOLVED]
    if bad or stuck or gaps or leftover or override_conflicts or drift or by_hand != HAND_SET:
        if drift:
            print(f"\n{len(drift)} DRIFT row(s) above: the artifact and the recorded "
                  "value disagree. Check the path, then update the recorded value.")
        for t, r in gaps:
            print(f"\nUNFILLED   {t} ({r}) -- left as a literal placeholder in the output")
        if leftover:
            print(f"\n{leftover} placeholder(s) remain in the manuscript text")
        for t in sorted(bad):
            print(f"\nUNSOURCED  {t} = {filled[t]}  (no artifact, not a cited-paper number)")
        for t in sorted(stuck):
            print(f"\nUNRESOLVED {t}  names an artifact but the path does not evaluate")
        print("\nFAILED: every number must resolve from an artifact, cite one in prose "
              "(`contains: ...` against a .md), or be an exempt value above.")
        return 1
    print(f"all {len(filled)} numbers resolve from artifacts, cited prose, or an "
          f"explicit exemption")
    return 0


if __name__ == "__main__":
    sys.exit(main())
