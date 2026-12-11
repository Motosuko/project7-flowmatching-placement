"""Install the archived Phase 4 model and corpus metadata into a replay workspace."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from scripts.train_phase4 import COUNTS, SEEDS
from scripts.train_v2 import checkpoint_folder


DEFAULT_ARCHIVE = Path("results/v2_l4/phase4")


def restore(archive, experiment):
    pending = {}
    with ZipFile(archive / "phase4-checkpoints.zip") as bundle:
        for family in COUNTS:
            for seed in SEEDS:
                folder = checkpoint_folder(experiment, family, seed, "cuda")
                for name in ("best.pt", "latest.pt"):
                    target = folder / name
                    pending[target] = bundle.read(target.relative_to(experiment).as_posix())
            metadata = f"corpus-{family}.json"
            pending[experiment / metadata] = (archive / "training" / metadata).read_bytes()

    for target, payload in pending.items():
        if target.exists() and target.read_bytes() != payload:
            raise FileExistsError(f"{target} differs from the archive. Select a separate work directory.")

    for target, payload in pending.items():
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, prefix=".restore-", delete=False) as stream:
            partial = Path(stream.name)
            stream.write(payload)
        try:
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Verified {len(pending)} checkpoint and metadata files under {experiment}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--run-name", default="v2_l4")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("Use one directory component for --run-name")
    restore(args.archive, args.work_dir / "experiments" / args.run_name)
