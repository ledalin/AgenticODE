"""
Usage (from the project root):  python -m athena_ode problems/testproblem.json
"""
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from .agents import write_code
from .config import config, PROJECT_ROOT
from .executor import run_script
from .prompts import generate_problem_prompt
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

    problem_prompt = generate_problem_prompt(task["problem"], str(PROJECT_ROOT / "solver_template.py"))
    code = write_code(problem_prompt, config)

    print("Script has been generated")
    out_dir = create_run_dir(task["problem_name"])
    solver_path = out_dir / "solver.py"
    solver_path.write_text(code)
    print(f"Solver saved to {solver_path}")

    print("running script now")
    result = run_script(solver_path, config)
    status = "timed out" if result.timed_out else f"exit code {result.returncode}"
    print(f"Solver finished ({status}) in {result.duration:.1f}s")
    print(f"Result: {result.result_path}\nFiles:  {result.output_dir}")

    report = evaluate_run(out_dir, task["problem_name"])
    if report is None:
        print(f"No evaluator for {task['problem_name']!r}, skipping evaluation")
    else:
        verdict = "PASSED" if report["passed"] else "FAILED"
        print(f"Evaluation {verdict}: {'; '.join(report['problems']) or 'max relative error %.2e' % report['max_rel_err']}")
    
        


if __name__ == "__main__":
    main()
