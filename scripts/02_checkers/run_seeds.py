# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "tokenizers==0.23.3",
#   "numpy==2.5.5",
#   "peft==0.22.0",
#   "accelerate==1.16.0",
# ]
# ///
"""
run_seeds.py -- Paper 30, main study (run on the DGX Spark after release 0.3.0)

Fine-tunes the three checkers with seeds 43 to 47 and scores the 4,078 notes.
Every run is done by run_pilot.py, the unchanged file of release 0.2.0; this
script only starts the 15 runs one after another. It stops if the code, the
settings or the data differ from those of the pilot.

Only totals are printed. Per-note results go to pilot/SEALED_per_note.
Run the same command again after a stop: finished runs are skipped, and an
interrupted run continues from its last checkpoint.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS, FIRST = [43, 44, 45, 46, 47], 42
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def log(m: str) -> None:
    print(f"[{dt.datetime.now():%d %b %H:%M:%S}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doi", required=True, help="Zenodo version DOI of release 0.3.0")
    ap.add_argument("--dir", type=Path, default=Path.home() / "paper30")
    ap.add_argument("--extra", default="", help="testing only")
    a = ap.parse_args()
    out = a.dir / "pilot"
    man = json.loads((out / "manifest.json").read_text())
    if not re.fullmatch(r"10\.5281/zenodo\.\d+", a.doi) or a.doi in (man["doi"], "10.5281/zenodo.25526663"):
        sys.exit("[fatal] --doi must be the DOI of release 0.3.0")
    now = {"settings_sha256": sha(HERE / "settings_v0.2.0.json"),
           "script_sha256": sha(HERE / "run_pilot.py"),
           "cohort_sha256": sha(a.dir / "paper30_cohort.jsonl.gz"),
           "training_sha256": sha(a.dir / "paper30_training.jsonl.gz")}
    bad = [k for k, v in now.items() if man[k] != v]
    core = json.loads((HERE / "settings_v0.2.0.json").read_text())["checker_core_sha256"]
    if sha(HERE / "checker_core.py") != core:
        bad.append("checker_core.py")
    if bad:
        sys.exit(f"[fatal] changed since the pilot: {', '.join(bad)}")
    fams = list(json.loads((HERE / "settings_v0.2.0.json").read_text())["models"])
    res = lambda f, s: out / f"result_{f}_tuned_s{s}.json"
    if not all(res(f, FIRST).exists() for f in fams):
        sys.exit("[fatal] the pilot (seed 42) is not complete")
    (out / "manifest_seeds.json").write_text(json.dumps({"doi_0.3.0": a.doi, **now}, indent=2) + "\n")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    todo = [(s, f) for s in SEEDS for f in fams]
    log(f"registration {a.doi}; same code, settings and data as the pilot; {len(todo)} runs")
    failed = []
    for i, (s, f) in enumerate(todo, 1):
        name = f"{f}_tuned_s{s}"
        if res(f, s).exists():
            log(f"run {i}/15 {name}: finished earlier, skipped")
            continue
        log(f"run {i}/15 {name}: start")
        cmd = [sys.executable, "-u", str(HERE / "run_pilot.py"), "--doi", man["doi"],
               "--cohort", str(a.dir / "paper30_cohort.jsonl.gz"),
               "--data", str(a.dir / "paper30_training.jsonl.gz"), "--out", str(out),
               "--seed", str(s), *(json.loads(a.extra) if a.extra else []), "--one", "tuned", f]
        with (out / f"{name}.log").open("a") as fh:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            for ln in p.stdout:
                fh.write(ln)
                fh.flush()
                if ln.startswith("["):
                    print(ln, end="", flush=True)
            if p.wait():
                failed.append(name)
                log(f"run {i}/15 {name}: FAILED, see {out / (name + '.log')}; continuing")
    lines = ["", "=" * 88, "PAPER 30 MAIN STUDY, FINE-TUNED CHECKERS, TOTALS", ""]
    for f in fams:
        c = {s: json.loads(res(f, s).read_text())["cohort"] for s in [FIRST, *SEEDS] if res(f, s).exists()}
        d = [100 * x["caught"] / x["misses"] for x in c.values()]
        g = [100 * x["flagged"] / x["correct"] for x in c.values()]
        for s, x, y in zip(c, d, g):
            lines.append(f"{f:<8} seed {s}   caught {x:5.1f}%   false flags {y:5.1f}%")
        if len(d) > 1:
            lines += [f"{f:<8} mean (SD), {len(d)} seeds   caught {st.mean(d):.1f}% ({st.stdev(d):.1f})   "
                      f"false flags {st.mean(g):.1f}% ({st.stdev(g):.1f})", ""]
    lines += [f"NOT COMPLETE, failed: {', '.join(failed)}. Run the command again." if failed else "ALL 15 RUNS COMPLETE",
              "=" * 88]
    (out / "seeds_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
