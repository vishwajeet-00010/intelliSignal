"""
IntelliSignal
training/train_fleet.py

Training every seed of both candidate families in one reproducible command.

    python training/train_fleet.py --out output/holdout_20261207/runs \\
        --episodes 320 --holdout

Why this exists
---------------
The twenty runs under `output/standard_20261125/runs` were launched by an
ad-hoc shell loop that was never written down. That is fine until someone
asks how the fleet was trained, and the honest answer is "roughly like
this, probably". A benchmark whose training step cannot be re-run is a
benchmark nobody can check.

So: one command, recorded in the selection output, that trains the whole
fleet and writes a manifest of what it did.

Each run is its own process with a single torch thread, which is the
fastest arrangement on a many-core machine - the per-episode work is a
SUMO simulation, not a matrix multiply, so twenty single-threaded
processes beat two twelve-threaded ones by a wide margin. Oversubscribing
the cores slightly is deliberate: a run spends much of its time waiting on
SUMO rather than computing.

Nothing here decides anything about the model. Selection happens in
`evaluation/select_profile_model.py`, afterwards and separately.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Sequence

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

#: The seeds every family is trained on. Ten each, so the declared
#: selection rule can try ensembles of three and of five.
SEEDS = (42, 43, 44, 45, 46, 47, 48, 49, 50, 51)

#: A: the duration menu. B: lock-and-extend. Both are selected against
#: each other on validation, and the rule does not favour either.
CANDIDATES = ("A", "B")


# ---------------------------------------------------------------------------
def plan(out_dir: str, candidates: Sequence[str] = CANDIDATES,
         seeds: Sequence[int] = SEEDS, **options) -> List[Dict[str, Any]]:
    """Every run the fleet will train, with its command line."""
    jobs = []
    for candidate in candidates:
        for seed in seeds:
            name = "{}_s{}".format(candidate, seed)
            run_dir = os.path.join(out_dir, name)
            command = [
                sys.executable,
                os.path.join(PROJECT_ROOT, "training",
                             "train_profile_dqn.py"),
                "--profile", str(options.get("profile", "standard")),
                "--candidate", candidate,
                "--seed", str(seed),
                "--episodes", str(options.get("episodes", 320)),
                "--duration", "{:g}".format(options.get("duration", 900.0)),
                "--threads", "1",
                "--quiet",
                "--out", run_dir,
            ]
            if options.get("holdout"):
                command.append("--holdout")
            jobs.append({"name": name, "candidate": candidate, "seed": seed,
                         "out": run_dir, "command": command})
    return jobs


def _finished(run_dir: str) -> bool:
    """A run that already has a summary and a checkpoint is done."""
    return (os.path.isfile(os.path.join(run_dir, "summary.json"))
            and os.path.isfile(os.path.join(run_dir, "models", "best.pt")))


def train_fleet(out_dir: str, candidates: Sequence[str] = CANDIDATES,
                seeds: Sequence[int] = SEEDS, resume: bool = True,
                quiet: bool = False, **options) -> Dict[str, Any]:
    """Train every run, all at once, and report what happened."""
    os.makedirs(out_dir, exist_ok=True)
    jobs = plan(out_dir, candidates, seeds, **options)

    def say(text=""):
        if not quiet:
            print(text, flush=True)

    started = time.time()
    environment = dict(os.environ)
    # One thread each. Without this every process grabs every core and
    # they spend their time fighting rather than training.
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"

    running = []
    for job in jobs:
        if resume and _finished(job["out"]):
            say("  {:<8} already finished, kept".format(job["name"]))
            job["skipped"] = True
            continue
        os.makedirs(job["out"], exist_ok=True)
        log_path = os.path.join(out_dir, job["name"] + ".log")
        handle = open(log_path, "w", encoding="utf-8")
        process = subprocess.Popen(job["command"], stdout=handle,
                                   stderr=subprocess.STDOUT,
                                   env=environment, cwd=PROJECT_ROOT)
        job["pid"] = process.pid
        job["log"] = log_path
        running.append((job, process, handle))

    say("launched {} runs ({} already finished)".format(
        len(running), len(jobs) - len(running)))

    failures = []
    for job, process, handle in running:
        code = process.wait()
        handle.close()
        job["returncode"] = code
        if code != 0 or not _finished(job["out"]):
            failures.append(job["name"])
            say("  {:<8} FAILED (exit {}), see {}".format(
                job["name"], code, job["log"]))
        else:
            say("  {:<8} done".format(job["name"]))

    elapsed = time.time() - started
    manifest = {
        "out_dir": out_dir.replace("\\", "/"),
        "candidates": list(candidates),
        "seeds": list(seeds),
        "options": {k: v for k, v in options.items()},
        "runs": [{"name": j["name"], "candidate": j["candidate"],
                  "seed": j["seed"],
                  "command": " ".join(
                      os.path.basename(c) if c == sys.executable else c
                      for c in j["command"]),
                  "skipped": bool(j.get("skipped")),
                  "returncode": j.get("returncode")}
                 for j in jobs],
        "failures": failures,
        "wall_clock_s": round(elapsed, 1),
    }
    with open(os.path.join(out_dir, "fleet.json"), "w",
              encoding="utf-8") as out:
        json.dump(manifest, out, indent=2)
    say("\n{} runs in {:.0f} s ({:.0f} min), {} failure(s)".format(
        len(jobs), elapsed, elapsed / 60.0, len(failures)))
    return manifest


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="output/fleet/runs")
    parser.add_argument("--profile", default="standard")
    parser.add_argument("--episodes", type=int, default=320)
    parser.add_argument("--duration", type=float, default=900.0)
    parser.add_argument("--candidates", default="A,B")
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--holdout", action="store_true",
                        help="Train on the holdout benchmark. Pass it to "
                             "evaluation/select_profile_model.py too.")
    parser.add_argument("--no-resume", action="store_true",
                        help="Re-train runs that already finished.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    result = train_fleet(
        out_dir=args.out,
        candidates=[c for c in args.candidates.split(",") if c],
        seeds=[int(s) for s in args.seeds.split(",") if s],
        resume=not args.no_resume, quiet=args.quiet,
        profile=args.profile, episodes=args.episodes,
        duration=args.duration, holdout=args.holdout)
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
