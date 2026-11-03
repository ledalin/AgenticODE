"""
Usage (from the project root):  python -m athena_ode problems/testproblem.json
"""
import json
import logging
import sys

from .agents import write_code
from .config import config, PROJECT_ROOT
from .executor import run_script
from .prompts import generate_problem_prompt


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    with open(sys.argv[1]) as f:
        task = json.load(f)

    #input prompt is just the problem from the json right now
    #code = write_code(task["problem"], config)

    problem_prompt = generate_problem_prompt(task["problem"], str(PROJECT_ROOT / "solver_template.py"))
    code = write_code(problem_prompt, config)

    print("Script has been generated")
    out_dir = config.runs_dir / task["problem_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    solver_path = out_dir / "solver.py"
    solver_path.write_text(code)
    print(f"Solver saved to {solver_path}")

    print("running script now")
    result = run_script(solver_path, config)
    status = "timed out" if result.timed_out else f"exit code {result.returncode}"
    print(f"Solver finished ({status}) in {result.duration:.1f}s")
    print(f"Output: {result.stdout_path}\nErrors: {result.stderr_path}\nFiles:  {result.output_dir}")


if __name__ == "__main__":
    main()
