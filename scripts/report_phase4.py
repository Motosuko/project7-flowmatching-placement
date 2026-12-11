"""Export Phase 4 attempts, paired stage diagnostics, and the tier comparison."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, geometric_mean, median, stdev

from numpy.random import SeedSequence
from scipy.stats import spearmanr

from scripts.run_experiments import save_json
from scripts.run_phase4 import METHODS, STAGES, TIERS
from scripts.train_phase4 import HOLDOUT_SEED, SEEDS


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.with_suffix(".partial").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".partial").replace(path)


def ratios(values):
    return geometric_mean(values) if values else None


def med(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return median(values) if values else None


def load_records(root, experiment):
    groups = {}
    designs = {}
    audit = []
    for info_path in sorted((root / "records").glob("*/*/design.json")):
        info = json.loads(info_path.read_text())
        tier, name = info["tier"], info["design"]
        designs[tier, name] = info
        slot = info_path.parent
        for path in sorted(slot.glob("*/*/metrics.json")):
            run = json.loads(path.read_text())
            assert run["gp_calls"] == 0
            by_method = groups.setdefault((tier, name, run["seed"]), {})
            by_method[run["method"]] = run
            for stage in ("lg", "lg_dp"):
                audit_path = path.parent / stage / "audit.json"
                if audit_path.exists():
                    result = json.loads(audit_path.read_text())
                    audit.append(dict(tier=tier, design=name, method=run["method"], seed=run["seed"],
                                      stage=stage, **result))
                    run[stage]["official_seconds"] = result["official_seconds"]
                    run[stage]["official_match"] = result["match"]
        path = slot / "reference-perl" / "audit.json"
        if path.exists():
            audit.append(dict(tier=tier, design=name, method="reference", stage="reference",
                              **json.loads(path.read_text())))
    holdout = {info["layout_seed"] for info in designs.values() if "layout_seed" in info}
    assert set(holdout) <= {int(seq.generate_state(1)[0]) for seq in SeedSequence(HOLDOUT_SEED).spawn(64)}
    for method in METHODS[1:]:
        corpus = json.loads((experiment / f"corpus-{method}.json").read_text())
        for split in corpus.values():
            assert not (holdout & set(split["layout_seeds"]))
    return groups, designs, audit


def expand_records(groups, designs):
    attempts, choices, pairs = [], [], []
    for (tier, design, seed), methods in groups.items():
        info = designs[tier, design]
        baseline = methods["random"]
        lower = baseline["candidates"][baseline["best_slot"]]
        for method, run in methods.items():
            selected = run["candidates"][run["best_slot"]]
            identity = dict(tier=tier, design=design, seed=seed, method=method, gp_calls=0,
                            nominal_long_fraction=info.get("nominal_long_fraction"),
                            actual_long_fraction=info.get("actual_long_fraction"))
            for choice in run["candidates"]:
                row = dict(identity, slot=choice["slot"], selected=choice["slot"] == selected["slot"],
                           coarse_energy=choice["energy"], coarse_wire=choice["wire_energy"],
                           coarse_overlap=choice["weighted_overlap_energy"],
                           expansion_seconds=choice["expansion_seconds"])
                for stage in ("projected", "expanded"):
                    row.update({f"{stage}_{key}": value for key, value in choice[stage].items()})
                choices.append(row)
            for stage in STAGES:
                quality = selected[stage] if stage in ("projected", "expanded") else run[stage]
                row = dict(identity, stage=stage, coarse_energy=selected["energy"],
                           chosen_slot=run["best_slot"],
                           setup_seconds=run.get("setup_seconds", info["setup_seconds"]),
                           sampling_seconds=run["sampling_seconds"], expansion_seconds=selected["expansion_seconds"])
                attempts.append(dict(row, **quality))
            if method == "random":
                continue
            energies = [candidate["energy"] for candidate in run["candidates"]]
            expanded = [candidate["expanded"]["hpwl"] for candidate in run["candidates"]]
            rank = spearmanr(energies, expanded).statistic if len(set(energies)) > 1 and len(set(expanded)) > 1 else None
            pair = dict(identity, coarse_ratio=selected["energy"] / lower["energy"],
                        coarse_wire_ratio=selected["wire_energy"] / lower["wire_energy"],
                        selected_slot=run["best_slot"], random_slot=baseline["best_slot"],
                        expanded_oracle_slot=run["expanded_oracle_slot"], candidate_spearman=rank,
                        final_selection_regret=selected["expanded"]["hpwl"] / min(expanded) - 1,
                        same_slot_expanded_ratio=expanded[baseline["best_slot"]] / lower["expanded"]["hpwl"],
                        oracle_expanded_ratio=min(expanded) / lower["expanded"]["hpwl"])
            for stage in STAGES:
                left = selected[stage] if stage in ("projected", "expanded") else run[stage]
                right = lower[stage] if stage in ("projected", "expanded") else baseline[stage]
                if left.get("hpwl") is None or right.get("hpwl") is None:
                    continue
                pair[f"{stage}_ratio"] = left["hpwl"] / right["hpwl"]
                pair[f"{stage}_adjusted_ratio"] = left["density_adjusted_hpwl"] / right["density_adjusted_hpwl"]
                pair[f"{stage}_overflow_pp"] = left["density_overflow"] - right["density_overflow"]
                pair[f"{stage}_overflow_area_pp"] = 100 * (left["overflow_fraction"] - right["overflow_fraction"])
                for name in ("hpwl_internal", "hpwl_external", "hpwl_high_fanout"):
                    pair[f"{stage}_{name}_relative"] = (left[name] - right[name]) / right["hpwl"]
            pairs.append(pair)
    return attempts, choices, pairs


def scopes(designs):
    for tier in TIERS:
        yield tier, {key for key in designs if key[0] == tier}
    for fraction in (0.15, 0.30, 0.50):
        yield f"synth_peku_long{int(fraction*100)}", {
            key for key, design in designs.items() if design.get("nominal_long_fraction") == fraction}
    for tier, name in designs:
        if tier in ("ispd", "peko_ms"):
            yield f"{tier}/{name}", {(tier, name)}


def summarize(attempts, pairs, designs):
    rows, diagnoses = [], []
    for scope, keys in scopes(designs):
        methods = dict.fromkeys(row["method"] for row in attempts if (row["tier"], row["design"]) in keys)
        for method in methods:
            paired = [p for p in pairs if (p["tier"], p["design"]) in keys and p["method"] == method]
            if paired:
                reversals = [p for p in paired if p["coarse_ratio"] < 1 and p.get("lg_dp_ratio", 0) > 1]
                diag = dict(scope=scope, method=method, paired=len(paired),
                            coarse_better=sum(p["coarse_ratio"] < 1 for p in paired),
                            coarse_better_final_worse=len(reversals),
                            reversals_already_projected=sum(p["projected_ratio"] > 1 for p in reversals),
                            reversals_already_expanded=sum(p["expanded_ratio"] > 1 for p in reversals),
                            still_worse_with_expanded_oracle=sum(p["oracle_expanded_ratio"] > 1 for p in reversals),
                            candidate_spearman_median=med(paired, "candidate_spearman"),
                            expanded_rank_regret_median=med(paired, "final_selection_regret"))
                for stage in ("coarse", *STAGES):
                    key = f"{stage}_ratio"
                    diag[key] = ratios([p[key] for p in paired if key in p])
                    if stage != "coarse":
                        for name in ("hpwl_internal", "hpwl_external", "hpwl_high_fanout"):
                            part = f"{stage}_{name}_relative"
                            values = [p[part] for p in paired if part in p]
                            diag[part] = fmean(values) if values else None
                diagnoses.append(diag)
            for stage in ("lg", "lg_dp"):
                stage_rows = [r for r in attempts if (r["tier"], r["design"]) in keys and
                              r["method"] == method and r["stage"] == stage]
                legal = [r for r in stage_rows if r["legal"]]
                ref = [r["reference_ratio"] for r in legal if "reference_ratio" in r]
                key = f"{stage}_ratio"
                usable = [p for p in paired if key in p]
                seed_ratios = [ratios([p[key] for p in usable if p["seed"] == seed]) for seed in SEEDS]
                seed_ratios = [value for value in seed_ratios if value is not None]
                row = dict(scope=scope, method=method, stage=stage, attempts=len(stage_rows), legal=len(legal),
                           legal_rate=len(legal) / len(stage_rows), paired_legal=len(usable),
                           hpwl_ratio_random=ratios([p[key] for p in usable]),
                           per_seed_hpwl_ratio_mean=fmean(seed_ratios) if seed_ratios else None,
                           per_seed_hpwl_ratio_sd=stdev(seed_ratios) if len(seed_ratios) > 1 else None,
                           hpwl_median=med(legal, "hpwl"), hpwl_ratio_reference=ratios(ref),
                           hpwl_ratio_reference_median=median(ref) if ref else None,
                           density_adjusted_ratio_random=ratios([p[f"{stage}_adjusted_ratio"] for p in usable]),
                           paired_overflow_delta_pp=med(usable, f"{stage}_overflow_pp"))
                for field in ("overflow_fraction", "density_overflow", "setup_seconds", "sampling_seconds",
                              "expansion_seconds", "lg_seconds", "dp_seconds", "geometry_seconds",
                              "metric_seconds", "placement_seconds", "official_seconds"):
                    row[f"median_{field}"] = med(legal, field)
                rows.append(row)
    return rows, diagnoses


def figure(path, diagnoses):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"synth_peko": "Synthetic PEKO", "synth_peku": "Synthetic PEKU",
             "peko_ms": "PEKO-MS", "ispd": "ISPD 2005"}
    stages = ("coarse", *STAGES)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), layout="constrained")
    colors = dict(peko="#116a8a", peku="#ae5413", hybrid="#6453a3")
    for ax, (tier, label) in zip(axes.flat, names.items()):
        ax.axhline(0, color="#666666", linewidth=1)
        ax.grid(axis="y", color="#e1e5eb")
        ax.set_title(label, loc="left")
        for row in diagnoses:
            if row["scope"] != tier or row["method"] not in colors:
                continue
            values = [row[f"{stage}_ratio"] for stage in stages]
            ax.plot(range(len(stages)), [100*(v-1) if v is not None else math.nan for v in values],
                    marker="o", linewidth=2, markersize=4, color=colors[row["method"]],
                    label=row["method"].upper())
        ax.set_xticks(range(len(stages)), ("Coarse proxy", "Pin projection", "Expanded", "LG", "LG+DP"),
                      fontsize=8)
        ax.set_ylabel("Paired change vs Random (%)", fontsize=8)
    axes[0, 0].legend(frameon=False, ncols=3, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def export(root):
    groups, designs, audit = load_records(root, root.parent)
    attempts, choices, pairs = expand_records(groups, designs)
    summary, diagnoses = summarize(attempts, pairs, designs)
    write_rows(root / "stage_results.csv", attempts)
    write_rows(root / "candidates.csv", choices)
    write_rows(root / "by_stage_pairs.csv", pairs)
    write_rows(root / "summary.csv", summary)
    write_rows(root / "localization.csv", diagnoses)
    write_rows(root / "perl_audit.csv", audit)
    figure(root / "phase4_stage_comparison.png", diagnoses)
    main = [row for row in attempts if row["method"] in METHODS and row["stage"] in ("lg", "lg_dp")]
    save_json(root / "counts.json", dict(designs=len(designs), main_attempts=len(main),
                                       main_legal=sum(row["legal"] for row in main),
                                       perl_audits=len(audit), perl_matches=sum(row["match"] for row in audit),
                                       gp_calls=sum(row["gp_calls"] for row in attempts)))
    print("PHASE4 REPORT READY", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root)
