"""Cross-check the prespecified Phase 4 layouts with the original ISPD Perl tools."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
import time

from scripts.prepare_ispd import prepare_evaluators
from scripts.run_experiments import save_json
from src.bookshelf.parser import read_bookshelf
from src.eval.official_eval import evaluate, measure_hpwl


@lru_cache(maxsize=1)
def design_at(aux):
    return read_bookshelf(aux)


def invoke(job):
    tools, aux, placement, log, expected, target, mode = job
    path = log / "audit.json"
    if path.exists():
        return json.loads(path.read_text())
    log.mkdir(parents=True, exist_ok=True)
    design = design_at(aux)
    start = time.perf_counter()
    score = {}
    try:
        if mode == "all_perl":
            width = design.upper[0] - design.lower[0] + 1
            window = min(260, max(100, int(5_000_000 / width)))
            score = evaluate(design, placement, tools, log, target, window)
        else:
            score["hpwl"] = measure_hpwl(design, placement, tools, log)
    except (OSError, RuntimeError, ValueError) as error:
        score["error"] = str(error)
    hpwl = score.get("hpwl")
    score["hpwl_error"] = hpwl - expected["hpwl"] if hpwl is not None else None
    score["match"] = hpwl is not None and math.isclose(hpwl, expected["hpwl"], rel_tol=1e-8, abs_tol=0.01)
    if mode == "all_perl":
        density = score.get("density_overflow")
        score["density_error"] = density - expected["density_overflow"] if density is not None else None
        score["match"] = bool(score["match"] and score.get("legal") and density is not None and
                              abs(score["density_error"]) <= 0.000001)
    score.update(audit_mode=mode, official_seconds=time.perf_counter() - start)
    save_json(path, score)
    print(f"{path} match={score['match']}", flush=True)
    return score


def jobs(root, tools):
    for design_path in sorted((root / "records").glob("*/*/design.json")):
        folder = design_path.parent
        info = json.loads(design_path.read_text())
        aux = Path(info["aux"])
        if info["tier"] == "peko_ms" and info["reference_hpwl"] is not None:
            yield (tools, aux, Path(info["reference_path"]), folder / "reference-perl",
                   {"hpwl": info["reference_hpwl"]}, info["target"], "perl_reference_hpwl")
        for record in sorted(folder.glob("*/*/metrics.json")):
            row = json.loads(record.read_text())
            for stage in ("lg", "lg_dp"):
                data = row[stage]
                if "audit" in data:
                    report = record.parent / stage
                    yield (tools, aux, report / "placed.pl", report, data, info["target"], data["audit"])


def audit(work, run_name, workers, wait_for):
    root = work / "experiments" / run_name / "phase4-benchmark"
    tools = prepare_evaluators(work)
    queued = set()
    futures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while True:
            for job in jobs(root, tools):
                path = job[3]
                if path not in queued:
                    queued.add(path)
                    futures.append(pool.submit(invoke, job))
            if wait_for is None or wait_for.is_file():
                break
            time.sleep(12)
        results = [future.result() for future in futures]
    print(f"PHASE4 AUDIT COMPLETE {sum(row['match'] for row in results)}/{len(results)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--run-name", default="v2_l4")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wait-for", type=Path)
    args = parser.parse_args()
    audit(args.work_dir, args.run_name, args.workers, args.wait_for)
