"""Run the original ISPD 2006 Perl checks and require legal HPWL inputs."""

import re
import subprocess


def run_perl(tool, report, filename, *inputs):
    result = subprocess.run(["perl", str(tool.resolve()), *(str(x) for x in inputs)], cwd=report,
                            capture_output=True, encoding="utf-8", errors="replace")
    (report / filename).write_text(result.stdout + result.stderr, encoding="utf-8")
    return result


def measure_hpwl(design, placement, tools, report):
    inp = {key: value.resolve() for key, value in design.files.items()}
    measured = run_perl(tools / "hpwl.pl", report, "hpwl.log", inp["nodes"],
                        inp["pl"], placement.resolve(), inp["nets"])
    match = re.search(r"Total HPWL:\s+([\d.eE+\-]+)", measured.stdout)
    if measured.returncode or not match:
        raise RuntimeError(f"Could not read official HPWL. See {report / 'hpwl.log'}")
    return float(match[1])


def evaluate(design, placement, tools, report, density=None, window_rows=100):
    report.mkdir(parents=True, exist_ok=True)
    errors = report / "legality.error"
    errors.unlink(missing_ok=True)
    inp = {key: value.resolve() for key, value in design.files.items()}
    placed = placement.resolve()
    checked = run_perl(tools / "check_legality.pl", report, "legality.log",
                       inp["nodes"], inp["pl"], placed, inp["scl"], window_rows)
    counts = re.findall(r"^([0-3])\s+(\d+)\s*$", checked.stdout, flags=re.MULTILINE)
    legal = (checked.returncode == 0 and len(counts) == 4 and all(int(value) == 0 for _, value in counts)
             and errors.is_file() and b"ERROR" not in errors.read_bytes())
    metrics = {"legal": legal, "hpwl": None, "density_overflow": None, "density_status": "not-run"}
    if not legal:
        return metrics
    metrics["hpwl"] = measure_hpwl(design, placement, tools, report)
    if density is not None:
        measured = run_perl(tools / "check_density_target.pl", report, "density.log",
                            inp["nodes"], placed, inp["scl"], density)
        match = re.search(r"Scaled Overflow per bin:\s+([\d.eE+\-]+)", measured.stdout)
        if match and measured.returncode == 0:
            metrics["density_overflow"] = float(match[1])
            metrics["density_status"] = "official"
        else:
            # The original script divides by nviolation before printing its
            # summary. Check the exact statement that triggered the exception.
            error_line = re.search(r"Illegal division by zero at .* line (\d+)\.", measured.stderr)
            source = (tools / "check_density_target.pl").read_text(encoding="ascii").splitlines()
            if error_line and "$summed_overflow / $nviolation" in source[int(error_line[1]) - 1]:
                metrics["density_overflow"] = 0.0
                metrics["density_status"] = "official-zero-overflow-case"
            else:
                metrics["density_status"] = "tool-error"
    return metrics
