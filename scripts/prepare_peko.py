"""Prepare the eight original PEKO-MS benchmarks and their reference layouts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen


REVISION = "cc3b2290fec8f1a7c665f0a75abc2e04239c9cec"
URL = f"https://raw.githubusercontent.com/jshinnerl/pekoMS_2006_book/{REVISION}"
DENSITIES = dict(zip(("adaptec5", *(f"newblue{i}" for i in range(1, 8))),
                     (0.5, 0.8, 0.9, 0.8, 0.5, 0.5, 0.8, 0.8)))
DESIGN_FILES = {"Peko.aux", "Peko.nodes", "Peko.nets", "Peko.pl",
                "Peko.wts", "Peko.scl", "Peko-opt.pl"}
REFERENCE_FILES = {"optimalHPWL.txt", "densityTargets.txt"}


def download_part(destination, letter):
    path = destination / f"xa{letter}"
    size = 9_717_760 if letter == "m" else 26_214_400
    if not path.is_file() or path.stat().st_size != size:
        with TemporaryDirectory(dir=destination) as stage:
            partial = Path(stage) / path.name
            with urlopen(f"{URL}/{path.name}", timeout=90) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
            if partial.stat().st_size != size:
                raise ValueError(f"Incomplete upstream archive part {path.name}")
            partial.replace(path)
    return path


def member_destination(name):
    parts = PurePosixPath(name).parts
    if len(parts) == 2 and parts[0] == "peko06" and parts[1] in REFERENCE_FILES:
        return Path(parts[1])
    if len(parts) == 4 and parts[0] == "peko06" and parts[1] in DENSITIES:
        filename = parts[-1].removesuffix(".gz")
        if filename in DESIGN_FILES:
            return Path(parts[1], filename)
    return None


def prepare(root):
    destination = root / "data" / "peko_ms"
    expected = {Path(design, file) for design in DENSITIES for file in DESIGN_FILES}
    expected.update(Path(file) for file in REFERENCE_FILES)
    if all((destination / file).is_file() and (destination / file).stat().st_size for file in expected):
        return destination
    source = root / "peko-source"
    source.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(lambda letter: download_part(source, letter), "abcdefghijklm"))
    with TemporaryDirectory(dir=source) as stage:
        staged = Path(stage)
        archive_path = staged / "peko.tar"
        with archive_path.open("wb") as output:
            for part in parts:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, output)
        found = set()
        with tarfile.open(archive_path) as archive:
            for member in archive:
                relative = member_destination(member.name)
                if relative is None or not member.isfile():
                    continue
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as stream, target.open("xb") as output:
                    if member.name.endswith(".gz"):
                        with gzip.GzipFile(fileobj=stream) as uncompressed:
                            shutil.copyfileobj(uncompressed, output)
                    else:
                        shutil.copyfileobj(stream, output)
                found.add(relative)
        if found != expected:
            raise ValueError(f"PEKO-MS archive has missing inputs: {expected - found}")
        for relative in expected:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            (staged / relative).replace(target)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", required=True, type=Path)
    print(prepare(parser.parse_args().work_dir))
