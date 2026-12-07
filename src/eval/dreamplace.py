"""Use an optional DREAMPlace installation for pure LG or LG+DP."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from src.bookshelf.parser import records


def dreamplace_legalize(design, candidate_path, placer, report, detailed=False):
    base = Path(__file__).resolve().parents[2]
    config = json.loads((base / "configs" / "dreamplace_lg_only_template.json").read_text())
    report.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="project7-lg-") as name:
        scratch = Path(name)
        for key in ("nodes", "nets", "scl", "wts"):
            try:
                (scratch / f"candidate.{key}").symlink_to(design.files[key].resolve())
            except OSError:
                shutil.copyfile(design.files[key], scratch / f"candidate.{key}")
        shutil.copyfile(candidate_path, scratch / "candidate.pl")
        aux = scratch / "candidate.aux"
        aux.write_text("RowBasedPlacement : candidate.nodes candidate.nets candidate.wts candidate.pl candidate.scl\n")
        out = scratch / "results"
        (out / "candidate").mkdir(parents=True)
        config.update(aux_input=str(aux), result_dir=str(out), detailed_place_flag=int(detailed))
        cfg = scratch / "config.json"
        cfg.write_text(json.dumps(config), encoding="utf-8")
        (report / "dreamplace.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        log = report / "dreamplace.log"
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable, str(placer.resolve()), str(cfg)], cwd=placer.resolve().parent.parent,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        contents = log.read_text(encoding="utf-8", errors="replace")
        if "legalization takes" not in contents or (detailed and "detailed placement takes" not in contents):
            raise RuntimeError(f"Unexpected DREAMPlace stages, see {log}")
        raw = out / "candidate" / "candidate.gp.pl"
        ll = np.full_like(design.xy_ll, np.nan)
        ll[design.is_fixed] = design.xy_ll[design.is_fixed]
        for fields in records(raw):
            index = design.names[fields[0]]
            if not design.is_fixed[index]:
                ll[index] = (float(fields[1]), float(fields[2]))
        return ll
