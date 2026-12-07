"""Fetch official ISPD 2005 Bookshelf inputs and ISPD 2006 Perl checks."""

import argparse
import gzip
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ISPD = "https://www.ispd.cc/contests"
DESIGNS = tuple(f"{family}{i}" for family in ("adaptec", "bigblue") for i in range(1, 5))
EXTENSIONS = ("aux", "nodes", "nets", "pl", "scl", "wts")
EVALUATORS = {
    "check_legality": "c0cc58a3d5571fd28d8d06df11b187b49c91c36ae0026bae2b6f73fb2ed941be",
    "hpwl": "195ffd4576404d15a3293069f38e3d28d59088e0d2cc5f6fa62022d4264386fb",
    "check_density_target": "9ca030606629aa01f216692c93b76640096dd945f8c262c224e321f1cb989e8e",
}


def validate_aux(directory: Path, design: str) -> Path:
    aux = directory / f"{design}.aux"
    header, _, entries = aux.read_text(encoding="ascii").partition(":")
    required = {f"{design}.{extension}" for extension in EXTENSIONS if extension != "aux"}
    names = entries.split()
    if header.strip() != "RowBasedPlacement" or set(names) != required or len(names) != len(required):
        raise ValueError(f"Unexpected Bookshelf manifest: {aux}")
    for name in names:
        if (directory / name).stat().st_size == 0:
            raise ValueError(f"Empty Bookshelf input: {directory / name}")
    return aux


def prepare_benchmark(root: Path, design: str) -> Path:
    target = root / "data" / "ispd2005" / design
    try:
        return validate_aux(target, design)
    except (FileNotFoundError, ValueError):
        pass

    folder = "" if design in {"adaptec1", "adaptec3"} else "benchmarks/"
    url = f"{ISPD}/05/ispd05-contest/{folder}{design}.tar.gz"
    expected = {f"{design}.{extension}" for extension in EXTENSIONS}
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as staging:
        stage = Path(staging)
        print(f"Downloading {design}: {url}", flush=True)
        with urlopen(url, timeout=60) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                filename = PurePosixPath(member.name).name
                name = filename.removesuffix(".gz")
                if not member.isfile() or name not in expected:
                    continue
                with archive.extractfile(member) as source, (stage / name).open("xb") as output:
                    if filename.endswith(".gz"):
                        with gzip.GzipFile(fileobj=source) as uncompressed:
                            shutil.copyfileobj(uncompressed, output)
                    else:
                        shutil.copyfileobj(source, output)
        validate_aux(stage, design)
        # Publish the manifest last so readers only see a complete first download.
        for extension in (*EXTENSIONS[1:], "aux"):
            name = f"{design}.{extension}"
            (stage / name).replace(target / name)
    return validate_aux(target, design)


def prepare_evaluators(root: Path) -> Path:
    target = root / "tools" / "ispd2006"
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in EVALUATORS.items():
        script = target / f"{name}.pl"
        if not script.is_file() or hashlib.sha256(script.read_bytes()).hexdigest() != digest:
            url = f"{ISPD}/06/contest/{name}.gz"
            with urlopen(url, timeout=30) as response:
                content = gzip.decompress(response.read())
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Official script checksum changed: {url}")
            with TemporaryDirectory(dir=target) as staging:
                staged_script = Path(staging) / script.name
                staged_script.write_bytes(content)
                staged_script.replace(script)
        subprocess.run(["perl", "-c", str(script)], check=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--benchmark", choices=(*DESIGNS, "all"))
    args = parser.parse_args()
    if args.benchmark:
        for design in DESIGNS if args.benchmark == "all" else (args.benchmark,):
            print(f"Bookshelf input: {prepare_benchmark(args.work_dir, design)}")
    print(f"Official checks: {prepare_evaluators(args.work_dir)}")


if __name__ == "__main__":
    main()
