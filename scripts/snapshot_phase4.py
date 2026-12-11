"""Atomically stage recovery archives while a Colab Phase 4 run is in progress."""

import argparse
import hashlib
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.run_experiments import save_json


def inputs(experiment, runtime_logs):
    bench = experiment / "phase4-benchmark"
    metrics = [path for path in bench.rglob("*") if path.is_file() and
               path.suffix in {".json", ".csv", ".log", ".error", ".png"}]
    metrics += sorted(experiment.glob("corpus-*.json"))
    metrics += sorted(experiment.glob("checkpoints/*/timing.json"))
    metrics += [path for path in runtime_logs.glob("*.log") if path.is_file()]
    checkpoints = sorted(experiment.glob("checkpoints/*/*.pt"))
    checkpoints += sorted(experiment.glob("cache/*-k512-*.pt"))
    return {"metrics": sorted(metrics), "checkpoints": checkpoints}


def stage(experiment, runtime_logs, destination, previous):
    manifest = {}
    for category, files in inputs(experiment, runtime_logs).items():
        basename = f"snapshot-{category}.zip"
        stamp = hashlib.sha256()
        for path in files:
            stat = path.stat()
            stamp.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        signature = stamp.hexdigest()
        if previous.get(basename, {}).get("signature") == signature:
            manifest[basename] = previous[basename]
            continue
        target = destination / basename
        partial = target.with_suffix(".partial")
        with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=2) as archive:
            for path in files:
                member = (path.relative_to(experiment) if path.is_relative_to(experiment)
                          else Path("runtime", path.name))
                archive.write(path, member)
        with partial.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        partial.replace(target)
        manifest[basename] = dict(signature=signature, sha256=digest, bytes=target.stat().st_size,
                                  files=len(files))
    if manifest != previous:
        save_json(destination / "snapshot.json", manifest)
        print({key: row["files"] for key, row in manifest.items()}, flush=True)
    return manifest


def watch(experiment, runtime_logs, destination, interval):
    destination.mkdir(parents=True, exist_ok=True)
    previous = {}
    while True:
        export_log = runtime_logs / "export.log"
        finished = export_log.exists() and "PHASE4 EXPORT READY" in export_log.read_text()
        previous = stage(experiment, runtime_logs, destination, previous)
        if interval <= 0 or finished:
            break
        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--runtime-logs", type=Path, default=Path.cwd())
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    watch(args.experiment.resolve(), args.runtime_logs.resolve(), args.destination, args.interval)
