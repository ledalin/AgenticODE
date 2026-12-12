"""
Usage (from the project root):  python -m athena_ode problems/testproblem.json
"""
import json
import logging
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from .agents import create_plan, critique, fix_code, write_code
from .config import config
from .executor import failure_reason, read_plots, run_script
from .llm import LLMError, summarize_usage, take_usage
from .prompts import generate_coder_prompt
from .evaluator import evaluate_run


def create_run_dir(problem_name: str) -> Path:
    """Create a new folder runs/<problem_name>/<timestamp>/ for this run."""
    problem_dir = config.runs_dir / problem_name
    problem_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir, n = problem_dir / stamp, 2
    while True:
        try:
            run_dir.mkdir()        # fails if it exists, so a run never reuses a folder
            return run_dir
        except FileExistsError:    # two runs started in the same second
            run_dir, n = problem_dir / f"{stamp}_{n}", n + 1


REWARD_THRESHOLD = 95

# The "## Summary" section of a critic report, up to the next heading.
_SUMMARY_RE = re.compile(r"^##\s*Summary\s*\n(.*?)(?=^##\s|\Z)", re.MULTILINE | re.DOTALL)


def critic_summary(report_md: str) -> str:
    """The critic's summary section as a single line (for the strategist's history)."""
    m = _SUMMARY_RE.search(report_md)
    return " ".join(m.group(1).split()) if m else ""


def outcome_of(report: dict | None, success: bool) -> str:
    """The outcome class of an iteration, as the critic's scoring defines it."""
    if not success:
        return "no valid solution (the script did not run successfully)"
    if report is None:
        return "not evaluated (no evaluator for this problem)"
    return "evaluation passed" if report["passed"] else "evaluation failed"


def run_iteration(task: dict, it_dir: Path, plan: str) -> dict:
    coder_prompt = generate_coder_prompt(plan)

    # Self-debug loop: write a script, run it, and let the coder fix it if it crashes.
    print("Writing Code now")
    code = write_code(coder_prompt, config)
    attempts = []
    for n in range(1, config.max_debug_attempts + 2):      # first attempt + the fixes
        attempt_dir = it_dir / f"attempt_{n}"
        attempt_dir.mkdir()
        solver_path = attempt_dir / "solver.py"
        solver_path.write_text(code)

        print(f"Attempt {n}: running {solver_path}")
        result = run_script(solver_path, config)
        failure = failure_reason(result, config)
        attempts.append({"attempt": n, "success": failure is None, "failure": failure,
                         "duration_s": round(result.duration, 3)})
        print(f"Attempt {n}: {failure or 'ran successfully'} ({result.duration:.1f}s)")

        if failure is None or n > config.max_debug_attempts:
            break
        print("Trying to fix code...")
        fixed = fix_code(coder_prompt, code, result, config)
        if fixed == code:
            print("The coder returned the same script again, giving up")
            break
        code = fixed

    report = evaluate_run(attempt_dir, task["problem_name"])
    if report is None:
        print(f"No evaluator for {task['problem_name']!r}, skipping evaluation")
    else:
        verdict = "PASSED" if report["passed"] else "FAILED"
        print(f"Evaluation {verdict}: {'; '.join(report['problems']) or 'max relative error %.2e' % report['max_rel_err']}")

    # Critic: problem, plan, evaluation and plots -> diagnostic report and reward.
    plots = read_plots(attempt_dir / "output")
    critic_report, reward = None, None
    try:
        critic_report, reward = critique(task["problem"], plan, report, plots, config)
        (it_dir / "critic_report.md").write_text(f"# Critic report\n\n{critic_report}")
        print(f"Critic: reward {reward:g}/{100}, report saved to {it_dir / 'critic_report.md'}")
    except LLMError as e:          # keep the iteration's results even if the critic is unavailable
        print(f"Critic failed: {e}")

    success = attempts[-1]["success"]
    return {"success": success, "attempts": attempts, "report": report or {},
            "plots": [name for name, _ in plots], "critic_report": critic_report,
            "reward": reward, "outcome": outcome_of(report, success)}


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    with open(sys.argv[1]) as f:
        task = json.load(f)

    run_dir = create_run_dir(task["problem_name"])
    history: list[dict] = []        # the bandit's context: one entry per earlier iteration
    iterations: list[dict] = []     # everything, for summary.json
    plan = critic_report = None
    stop_reason = f"maximum number of iterations ({config.max_iters}) reached"
    all_calls: list[dict] = []      # usage records of every LLM request in this run
    run_start = time.perf_counter()
    take_usage()                    # start from an empty usage log

    for k in range(1, config.max_iters + 1):
        it_dir = run_dir / f"iteration_{k}"
        it_dir.mkdir()
        print(f"\n=== Iteration {k}/{config.max_iters} ===")
        it_start = time.perf_counter()
        try:
            # Strategist: problem (+ history, last plan and critic report) -> implementation plan.
            print("Planning...")
            plan = create_plan(task["problem"], config, history, plan, critic_report)
            (it_dir / "plan.md").write_text(plan)
            print(f"Plan saved to {it_dir / 'plan.md'}")
            it = run_iteration(task, it_dir, plan)
        except LLMError as e:
            stop_reason = f"iteration {k}: {e}"
            print(f"Stopping: {e}")
            # The aborted iteration's requests still count towards the run's usage.
            all_calls += save_usage(it_dir)
            break
        calls = save_usage(it_dir)
        all_calls += calls

        report = it["report"]
        entry = {"iteration": k,
                 "approach": report.get("approach"), "method": report.get("method"),
                 "outcome": it["outcome"], "max_rel_err": report.get("max_rel_err"),
                 "problems": report.get("problems") if it["success"] else [],
                 "reward": it["reward"],
                 "critic_summary": critic_summary(it["critic_report"] or "")}
        history.append(entry)
        iterations.append({**entry, "folder": it_dir.name, "success": it["success"],
                           "n_attempts": len(it["attempts"]), "attempts": it["attempts"],
                           "evaluation_passed": report.get("passed"), "plots": it["plots"],
                           "duration_s": round(time.perf_counter() - it_start, 3),
                           "usage": summarize_usage(calls)})
        write_summary(run_dir, task, iterations, "running", all_calls,
                      time.perf_counter() - run_start)

        if it["reward"] is None:
            stop_reason = f"iteration {k}: the critic assigned no reward"
            break
        if it["reward"] >= REWARD_THRESHOLD:
            stop_reason = f"iteration {k}: high enough reward reached"
            break
        critic_report = it["critic_report"]

    write_summary(run_dir, task, iterations, stop_reason, all_calls,
                  time.perf_counter() - run_start)
    print(f"\nStopped: {stop_reason}")
    print(f"Run folder: {run_dir}")


def save_usage(it_dir: Path) -> list[dict]:
    """Collect the usage records of the iteration's LLM requests and save them per call."""
    calls = take_usage()
    (it_dir / "usage.json").write_text(json.dumps(calls, indent=2))
    return calls


def write_summary(run_dir: Path, task: dict, iterations: list[dict], stop_reason: str,
                  all_calls: list[dict], duration: float) -> None:
    rewarded = [it for it in iterations if it["reward"] is not None]
    best = max(rewarded, key=lambda it: it["reward"]) if rewarded else None
    summary = {"problem_name": task["problem_name"], "stop_reason": stop_reason,
               "n_iterations": len(iterations),
               "best_iteration": best["iteration"] if best else None,
               "best_reward": best["reward"] if best else None,
               "rewards": [it["reward"] for it in iterations],
               "duration_s": round(duration, 3),
               "usage": summarize_usage(all_calls),
               "iterations": iterations}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
