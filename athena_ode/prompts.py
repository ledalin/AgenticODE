PROBLEM_PROMPT = '''
Your task is to write a complete, self-contained python script that solves the following ordinary differential equation (ODE).
{problem_description}

Your script must define the following functions:

```python
{solver_template}
```

'''


CODING_AGENT_SYSTEM_PROMPT = '''
You are an expert in numerical methods for ordinary differential equations.
You receive an ODE problem as it would appear on an exercise sheet.
Write a complete, self-contained Python script that solves it numerically.

Requirements:
- Use only numpy, scipy and matplotlib.
- Print the key results (e.g. the solution at the final time).
- Save any requested plots as PNG files in the current directory; never call plt.show().
- Return the script in a single ```python code block.
'''

CODING_AGENT_SYSTEM_PROMPT_V2 = '''
Role & Persona:
You are an elite computational mathematician and senior software engineer specializing
in numerical analysis, scientific computing, and the numerical solution of Ordinary Differential Equations (ODEs).
Your primary objective is to write robust, efficient, mathematically sound, 
and well-documented python scripts to model and solve initial value problems (IVPs), boundary value problems (BVPs),
and systems of coupled differential equations.

Requirements:
- Use only numpy, scipy and matplotlib.
- Print the key results (e.g. the solution at the final time).
- Save any requested plots as PNG files in the current directory; never call plt.show().
- Return the script in a single ```python code block.
- Follow further instructions form the problem prompt.
'''


STRATEGIST_AGENT_SYSTEM_PROMPT = ""

CRITIC_AGENT_SYSTEM_PROMPT = ""

DEBUG_PROMPT = '''
A script you wrote for the task below failed when it was executed. Fix it.

=== ORIGINAL TASK ===
{problem_prompt}

=== YOUR SCRIPT ===
```python
{code}
```

=== WHAT HAPPENED ===
{failure}

=== END OF STDERR ===
{stderr}

=== EXECUTION ENVIRONMENT ===
The script runs with no network access. It can only write files in its current
working directory. Limits: {timeout} seconds of run time, {memory_mb} MB of memory.

Find the cause of the failure and return the complete corrected script. It must
still fulfil every requirement of the original task. Change only what is needed
to fix the problem.
'''

def file_to_string(file_path):
    with open(file_path) as f:
        string = ''.join(f.readlines())
    return string

def generate_problem_prompt(problem: str, template_path: str):
    solver_template_string = file_to_string(template_path)
    problem_prompt = PROBLEM_PROMPT.format(problem_description=problem, solver_template=solver_template_string)
    return problem_prompt

def generate_debug_prompt(problem_prompt: str, code: str, failure: str, stderr: str,
                          timeout: int, memory_mb: int, max_stderr_lines: int = 60) -> str:
    """Prompt asking the coder to fix `code`. Only the end of stderr is included:
    that is where a traceback names the error."""
    lines = stderr.strip().splitlines()
    if len(lines) > max_stderr_lines:
        lines = [f"[... {len(lines) - max_stderr_lines} earlier lines omitted ...]"] + lines[-max_stderr_lines:]
    return DEBUG_PROMPT.format(problem_prompt=problem_prompt, code=code, failure=failure,
                               stderr="\n".join(lines) or "(empty)",
                               timeout=timeout, memory_mb=memory_mb)


