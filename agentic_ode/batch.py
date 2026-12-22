"""Run the pipeline on many problems, several times each, for the evaluation.

Usage (from the project root):
    python -m agentic_ode.batch                         # all problems, 5 repetitions
    python -m agentic_ode.batch -k 3 rlc_circuit hires  # selected problems (name or path)
    python -m agentic_ode.batch --single-agent --name ablation   # ablation: one agent, one script
    python -m agentic_ode.batch --resume runs/_batches/<batch>   # continue a stopped batch
    python -m agentic_ode.batch --resume runs/_batches/<batch> --retry-errors   # also redo failed runs

Every run is a separate `python -m agentic_ode <problem>` process, so it behaves exactly
like a single run and writes its usual folder runs/<problem_name>/<timestamp>/.
The batch folder runs/_batches/<name>/ holds
    manifest.json   configuration snapshot and one entry per finished run (updated after
                    every run, so an interrupted batch keeps everything finished so far)
    logs/           the console output of every run
Runs are interleaved by repetition (repetition 1 of every problem, then repetition 2, ...),
so a partial batch still covers all problems and consecutive requests to one provider
are spread over different problems.
The batch stops after MAX_CONSECUTIVE_PROVIDER_ERRORS provider errors in a row (e.g. an
exhausted quota). A run redone with --retry-errors gets a new manifest entry; the old
one is kept and marked "superseded": true, so evaluations must skip superseded entries.
"""
import argparse
import dataclasses
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import PROJECT_ROOT, AppConfig, config, single_agent_config

PROBLEMS_DIR = PROJECT_ROOT / "problems"
BATCHES_DIR = config.runs_dir / "_batches"
EXCLUDED_PROBLEMS = {"template.json"}
MAX_CONSECUTIVE_PROVIDER_ERRORS = 3
# Runs --retry-errors repeats. "unusable_llm_response" and "no_reward" are not among them:
# they can be failures of the agents, and repeating them would distort the results.
RETRY_STATUSES = {"provider_error", "batch_timeout", "crashed"}

_RUN_FOLDER_RE = re.compile(r"^Run folder: (.+)$", re.MULTILINE)


def resolve_problems(selection: list[str]) -> list[Path]:
    """Problem files for the given names or paths; all problems if the selection is empty."""
    if not selection:
        return sorted(p for p in PROBLEMS_DIR.glob("*.json") if p.name not in EXCLUDED_PROBLEMS)
    by_name = {json.loads(p.read_text())["problem_name"]: p
               for p in PROBLEMS_DIR.glob("*.json") if p.name not in EXCLUDED_PROBLEMS}
    paths = []
    for item in selection:
        path = Path(item)
        for candidate in (path, PROBLEMS_DIR / path, PROBLEMS_DIR / f"{item}.json"):
            if candidate.is_file():
                paths.append(candidate.resolve())
                break
        else:
            if item not in by_name:
                sys.exit(f"Unknown problem {item!r} (neither a file nor a problem_name).")
            paths.append(by_name[item].resolve())
    return paths


def config_snapshot(cfg: AppConfig) -> dict:
    """The configuration every run of the batch uses (runs read the same config.py)."""
    return json.loads(json.dumps(dataclasses.asdict(cfg), default=str))


def classify(summary: dict | None, exit_code: int | None, timed_out: bool) -> str:
    """Why a run ended, so provider failures can be told apart from agent failures."""
    if timed_out:
        return "batch_timeout"
    if summary is None:
        return "crashed"                        # no summary.json: the loop itself failed
    reason = summary["stop_reason"]
    if reason == "running" or exit_code != 0:
        return "crashed"
    if "request failed" in reason:
        return "provider_error"                 # API errors (5xx, 429, timeouts)
    if "no usable response" in reason:
        return "unusable_llm_response"          # the model never followed the output format
    if "no reward" in reason:
        return "no_reward"                      # the critic was unavailable or unparseable
    return "completed"                          # maximum reward or maximum iterations


def find_run_dir(log_text: str, problem_name: str, started: float) -> Path | None:
    """The run folder, from the "Run folder:" line or, for a killed run, the newest
    folder of this problem created after the run started."""
    m = _RUN_FOLDER_RE.search(log_text)
    if m:
        return Path(m.group(1).strip())
    problem_dir = config.runs_dir / problem_name
    candidates = [d for d in problem_dir.glob("*") if d.is_dir() and d.stat().st_mtime >= started]
    return max(candidates, key=lambda d: d.stat().st_mtime) if candidates else None


def run_one(problem: Path, problem_name: str, log_path: Path, timeout: float | None,
            single_agent: bool) -> dict:
    """Run the pipeline once on `problem` in its own process and describe the outcome."""
    started = time.time()
    with open(log_path, "w") as log:
        # Own process group, so a timeout or Ctrl-C also stops the generated script.
        flags = ["--single-agent"] if single_agent else []
        proc = subprocess.Popen([sys.executable, "-m", "agentic_ode", *flags, str(problem)],
                                cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                start_new_session=True)
        timed_out = False
        try:
            exit_code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            exit_code = proc.wait()
        except KeyboardInterrupt:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
    duration = time.time() - started

    run_dir = find_run_dir(log_path.read_text(), problem_name, started)
    summary = None
    if run_dir is not None and (run_dir / "summary.json").is_file():
        summary = json.loads((run_dir / "summary.json").read_text())
    iterations = (summary or {}).get("iterations", [])
    return {
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT)) if run_dir else None,
        "status": classify(summary, exit_code, timed_out),
        "exit_code": exit_code,
        "duration_s": round(duration, 3),
        "stop_reason": (summary or {}).get("stop_reason"),
        "n_iterations": len(iterations),
        "best_reward": (summary or {}).get("best_reward"),
        "passed": any(it.get("evaluation_passed") for it in iterations),
        "passed_iteration": next((it["iteration"] for it in iterations
                                  if it.get("evaluation_passed")), None),
    }


def active_runs(manifest: dict) -> list[dict]:
    """The manifest entries that count, i.e. without runs replaced by a retry."""
    return [r for r in manifest["runs"] if not r.get("superseded")]


def write_manifest(batch_dir: Path, manifest: dict) -> None:
    tmp = batch_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(batch_dir / "manifest.json")        # never leave a half-written manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("problems", nargs="*",
                        help="problem names or JSON paths (default: all in problems/)")
    parser.add_argument("-k", "--repeats", type=int, default=5,
                        help="runs per problem (default: 5)")
    parser.add_argument("--name", help="batch folder name (default: timestamp)")
    parser.add_argument("--timeout", type=float, default=None,
                        help="seconds after which a single run is killed (default: none)")
    parser.add_argument("--resume", type=Path,
                        help="batch folder to continue; skips runs already in its manifest")
    parser.add_argument("--retry-errors", action="store_true",
                        help="with --resume: also redo runs that ended with "
                             + ", ".join(sorted(RETRY_STATUSES)))
    parser.add_argument("--single-agent", action="store_true",
                        help="ablation: one agent, one script, no debugging and no refinement")
    args = parser.parse_args()
    if args.retry_errors and not args.resume:
        parser.error("--retry-errors needs --resume")

    if args.resume:
        batch_dir = args.resume.resolve()
        manifest = json.loads((batch_dir / "manifest.json").read_text())
        problems = [PROJECT_ROOT / p for p in manifest["problems"]]
        repeats = manifest["repeats"]
        # The mode belongs to the batch, so a resumed batch never mixes both modes.
        single_agent = manifest["config"].get("single_agent", False)
        if args.single_agent and not single_agent:
            parser.error("this batch was not started with --single-agent")
        cfg = single_agent_config(config) if single_agent else config
        if manifest["config"] != config_snapshot(cfg):
            print("WARNING: config.py differs from the configuration this batch started with.")
    else:
        problems = resolve_problems(args.problems)
        repeats = args.repeats
        single_agent = args.single_agent
        cfg = single_agent_config(config) if single_agent else config
        name = args.name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        batch_dir = BATCHES_DIR / name
        batch_dir.mkdir(parents=True, exist_ok=False)
        manifest = {"started": datetime.now().isoformat(timespec="seconds"),
                    "repeats": repeats,
                    "problems": [str(p.relative_to(PROJECT_ROOT)) for p in problems],
                    "config": config_snapshot(cfg),
                    "runs": []}
        write_manifest(batch_dir, manifest)
    (batch_dir / "logs").mkdir(exist_ok=True)

    done = {(r["problem_file"], r["repetition"]) for r in active_runs(manifest)
            if not (args.retry_errors and r["status"] in RETRY_STATUSES)}
    todo = [(rep, p) for rep in range(1, repeats + 1) for p in problems
            if (str(p.relative_to(PROJECT_ROOT)), rep) not in done]
    print(f"Batch {batch_dir}: {len(problems)} problems x {repeats} repetitions, "
          f"{len(todo)} runs to do")
    if todo:
        manifest.pop("finished", None)
    provider_errors = 0             # in a row

    for i, (rep, problem) in enumerate(todo, 1):
        problem_file = str(problem.relative_to(PROJECT_ROOT))
        problem_name = json.loads(problem.read_text())["problem_name"]
        replaced = [r for r in manifest["runs"]
                    if (r["problem_file"], r["repetition"]) == (problem_file, rep)]
        suffix = f"_retry{len(replaced)}" if replaced else ""       # keep the earlier logs
        log_path = batch_dir / "logs" / f"{problem.stem}_rep{rep}{suffix}.log"
        print(f"[{i}/{len(todo)}] {problem_name} (repetition {rep}) ...", flush=True)

        result = run_one(problem, problem_name, log_path, args.timeout, single_agent)
        for r in replaced:          # only now, so an interrupted retry keeps the old entry
            r["superseded"] = True
        manifest["runs"].append({"problem_name": problem_name, "problem_file": problem_file,
                                 "repetition": rep,
                                 "log": str(log_path.relative_to(PROJECT_ROOT)), **result})
        write_manifest(batch_dir, manifest)
        print(f"    {result['status']}, passed={result['passed']}, "
              f"best reward={result['best_reward']}, {result['duration_s']:.0f}s "
              f"-> {result['run_dir']}", flush=True)

        provider_errors = provider_errors + 1 if result["status"] == "provider_error" else 0
        if provider_errors >= MAX_CONSECUTIVE_PROVIDER_ERRORS:
            print(f"\nStopping: {provider_errors} provider errors in a row. Last one:\n"
                  f"    {(result['stop_reason'] or '')[:400]}\n"
                  f"Continue later with: python -m agentic_ode.batch --resume {batch_dir} --retry-errors")
            break
    else:
        if todo:
            manifest["finished"] = datetime.now().isoformat(timespec="seconds")
            write_manifest(batch_dir, manifest)
    statuses = [r["status"] for r in active_runs(manifest)]
    print(f"\nRuns in this batch: {len(statuses)} of {len(problems) * repeats}, "
          + ", ".join(f"{s}: {statuses.count(s)}" for s in sorted(set(statuses))))
    print(f"Manifest: {batch_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
