"""Run a single preset or the synthetic test suites from the checkout."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    "lp": "01_LP_HGB",
    "kg": "02_KG_Encoder",
    "primary": "03_Hetionet_SRS_A",
    "resampled": "04_Hetionet_SRS_B",
}


def preset(job, folder, args):
    is_lp = job == "lp"
    config = folder / ("manifest.json" if is_lp else "experiment.json")
    spec = json.loads(config.read_text(encoding="utf-8"))
    settings = spec["config"] if is_lp else spec
    data = args.data_root or (ROOT / "input" / ("lp" if is_lp else "kg"))
    out = (args.runs / job).resolve()
    options = ["paper" if is_lp else "all", "--data-root", str(data.resolve()),
               "--output", str(out), "--device", args.device or settings["device"],
               "--threads", str(settings["threads"]), "--split-seed", str(settings["split_seed"]),
               "--seeds", "42", "43", "44", "45", "46"]
    if is_lp:
        options.extend(["--protocol", settings["protocol"], "--lr", str(settings["lr"]),
                        "--datasets"] + settings["datasets"] + ["--conditions"] + settings["conditions"])
    else:
        options.extend(["--cache", str(out / "_cache")])
    return ["run.py"] + options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=list(STAGES) + ["test"])
    parser.add_argument("--device", help="Override the recorded device, e.g. cpu or cuda:0")
    parser.add_argument("--data-root", type=Path, help="Directory of LP or KG datasets")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs",
                        help="Parent directory for all four output folders")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    args = parser.parse_args()
    test = args.job == "test"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    if test:
        env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    for job, name in STAGES.items():
        if not test and job != args.job:
            continue
        folder = ROOT / "training" / name
        if test:
            if not any(folder.glob("test_*.py")):
                continue
            options = ["-m", "unittest", "discover", "-p", "test_*.py"]
        else:
            options = preset(job, folder, args)
        command = [sys.executable, "-B", "-u"] + options
        print("[{}] {}".format(name, subprocess.list2cmdline(command)), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=str(folder), env=env, check=True)


if __name__ == "__main__":
    main()
