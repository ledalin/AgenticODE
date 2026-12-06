"""
Usage (from the project root):  python -m athena_ode problems/testproblem.json
"""
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from .agents import create_plan, critique, fix_code, write_code
from .config import config
from .executor import failure_reason, read_plots, run_script
from .llm import LLMError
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


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    with open(sys.argv[1]) as f:
        task = json.load(f)

    run_dir = create_run_dir(task["problem_name"])

    # Strategist: problem description -> natural-language implementation plan.
    print("Creating Strategist now...")
    plan = create_plan(task["problem"], config)
    (run_dir / "plan.md").write_text(plan)
    print(f"Plan saved to {run_dir / 'plan.md'}")
    coder_prompt = generate_coder_prompt(plan)

    # Self-debug loop: write a script, run it, and let the coder fix it while it crashes.
    print("Writing Code now")
    code = write_code(coder_prompt, config)
    attempts = []
    for n in range(1, config.max_debug_attempts + 2):      # first attempt + the fixes
        attempt_dir = run_dir / f"attempt_{n}"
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
    reward = None
    try:
        critic_report, reward = critique(task["problem"], plan, report, plots, config)
        (run_dir / "critic_report.md").write_text(f"# Critic report\n\n{critic_report}")
        print(f"Critic: reward {reward:g}/100, report saved to {run_dir / 'critic_report.md'}")
    except LLMError as e:          # keep the run's results even if the critic is unavailable
        print(f"Critic failed: {e}")

    summary = {"problem_name": task["problem_name"], "plan": "plan.md",
               "success": attempts[-1]["success"],
               "n_attempts": len(attempts), "attempts": attempts,
               "evaluation_passed": report["passed"] if report else None,
               "reward": reward, "plots": [name for name, _ in plots]}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Run folder: {run_dir}")


if __name__ == "__main__":
    main()
