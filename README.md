# AgenticODE

A multi-agent LLM pipeline that solves ordinary differential equation (ODE) problems given in
natural language. Several agents work together in a loop: they plan a solution, write a Python
script, run it in a sandbox, check the result automatically against a reference solution, and
review it. The repository also has tools to run whole benchmarks and turn the results into tables.

```
           ┌────────────────────────────── iteration k ──────────────────────────────┐
problem ──►│ Strategist ──plan──► Coder ──solver.py──► Sandbox ──run.json──► Evaluator │──► reward ≥ 95? ──► stop
 (JSON)    │     ▲                  ▲  │ crash/timeout                         │      │        │ no
           │     │                  └──┘ (self-debug, max_debug_attempts)     ▼      │        ▼
           │     └──────────── critic report + history ◄─────────── Critic (sees plots)  next iteration
           └──────────────────────────────────────────────────────────────────────────┘
```

---

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Quick start](#3-quick-start)
4. [How the pipeline works](#4-how-the-pipeline-works)
5. [Configuration](#5-configuration)
6. [Problems](#6-problems)
7. [Output of a run](#7-output-of-a-run)
8. [Batch runs (benchmarks)](#8-batch-runs-benchmarks)
9. [Aggregating results](#9-aggregating-results)
10. [Other tools](#10-other-tools)
11. [Repository layout](#11-repository-layout)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Requirements

- **Linux.** The generated code runs in a [bubblewrap](https://github.com/containers/bubblewrap)
  sandbox, and the pipeline will not run without it.
- **Python ≥ 3.12.** The sandbox runner uses `sys.monitoring`, which needs Python 3.12 or newer.
- **`bwrap` and `prlimit`** on your `PATH`:
  ```bash
  sudo apt install bubblewrap util-linux     # Debian/Ubuntu
  ```
- **API keys** for every LLM provider that a configured agent uses (see [Configuration](#5-configuration)).
  The supported providers are Google (Gemini), Groq and NVIDIA.

## 2. Installation

From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Generated scripts run with the same interpreter as the pipeline, so numpy, scipy, sympy and
matplotlib from this environment are available inside the sandbox. The sandbox mounts the
virtual environment read-only.

### API keys

Copy the template and fill in the keys you need:

```bash
cp .env.template .env
```

```dotenv
GOOGLE_API_KEY="..."
GROQ_API_KEY="..."
NVIDIA_API_KEY="..."     # only needed if an agent uses provider="nvidia"
```

`.env` is loaded from the project root and is listed in `.gitignore`. Generated code can't read
it, because the sandbox hides your home directory and gives the script no environment variables.

To check that a key and model work, run:

```bash
python -m agentic_ode.testing
```

This sends a small prompt to the strategist's model and prints the answer.

## 3. Quick start

Solve one problem:

```bash
python -m agentic_ode problems/newton_cooling.json
```

The console shows each step (planning, writing code, each attempt, the evaluation, the critic's
reward). When the run ends, it prints why it stopped and where the run folder is:

```
Stopped: iteration 1: high enough reward reached
Run folder: /…/runs/newton_cooling/2026-12-22_14-03-11
```

Run the **single-agent ablation** (one agent writes the script directly, with no plan, no
debugging and no refinement):

```bash
python -m agentic_ode --single-agent problems/newton_cooling.json
```

## 4. How the pipeline works

The entry point is [agentic_ode/\_\_main\_\_.py](agentic_ode/__main__.py). One run is a loop of
up to `max_iters` iterations. Each iteration has these steps:

| Step | Component | What happens |
|------|-----------|--------------|
| 1. Plan | **Strategist** ([agents.py](agentic_ode/agents.py) `create_plan`) | Reads the problem and writes an implementation plan (`plan.md`). From iteration 2 on, it also gets the previous plan, the critic's last report, and a short history of all earlier iterations (approach, method, outcome, error, reward, critic summary). |
| 2. Code | **Coder** (`write_code`) | Turns the plan into a standalone script `solver.py` with a top-level `solve(t_eval)` function (the *solve contract*, see below). |
| 3. Execute | **Executor** ([executor.py](agentic_ode/executor.py)) | Runs the script in the sandbox and records the exit code, stdout/stderr and what `solve()` returned into `run.json`. |
| 3b. Debug | **Coder** (`fix_code`) | If the script crashed, timed out, never called `solve()` or returned the wrong type, the coder gets the error and fixes the script. It can try up to `max_debug_attempts` times. |
| 4. Evaluate | **Evaluator** ([evaluator.py](agentic_ode/evaluator.py)) | Compares the returned solution with a reference (an exact solution, or a high-accuracy numerical solution checked with a second solver). It also checks problem-specific invariants and any requested scalar answers. The result is written to `evaluation.json`. |
| 5. Critique | **Critic** (`critique`) | Gets the problem, the plan, the evaluation report and up to 4 plots as images. It writes a diagnostic report (`critic_report.md`) and a **reward from 0 to 100**. |

The loop stops when one of these happens:

- the reward is **≥ 95** (`REWARD_THRESHOLD` in `__main__.py`),
- `max_iters` is reached,
- the critic gives no reward, or
- an LLM request fails after all retries (`LLMError`).

### The solve contract

Every generated script must define `solve(t_eval: np.ndarray) -> dict` and call it when the script
runs. The dict must have these keys:

| Key | Meaning |
|-----|---------|
| `t` | the time points (equal to `t_eval`) |
| `y` | array of shape `(n_states, len(t_eval))` |
| `states` | state names, one per row of `y`, e.g. `["x", "x_dot"]` |
| `answers` | named scalar results the problem asks for, e.g. `{"t_reach_40": 20.12}` |
| `approach` | `"analytical"`, `"semi-analytical"` or `"numerical"` |
| `method` | e.g. `"sympy dsolve"`, `"RK45"`, `"Radau"` |
| `expression`, `self_check` | closed form and the SymPy check, for analytical solutions |
| `rtol`, `atol`, `nfev` | integrator settings and cost, for numerical solutions |
| `assumptions` | list of strings |

The full text is in `SOLVE_CONTRACT_V2` in [prompts.py](agentic_ode/prompts.py).
[sandbox_runner.py](agentic_ode/sandbox_runner.py) captures what `solve()` returns, so the script
runs unchanged.

### Sandbox

Generated code is untrusted. [executor.py](agentic_ode/executor.py) runs it under `bwrap` with
these restrictions:

- no network,
- no access to your home directory and no inherited environment variables,
- a read-only system and virtual environment,
- `prlimit` limits on memory, file size and the number of processes.

The only place the script can write to is its own `output/` folder, which is also its working
directory. Plots saved there are passed to the critic.

### The critic's reward

The critic scores against a fixed rubric (`CRITIC_AGENT_SYSTEM_PROMPT_V6` in `prompts.py`) with
three parts:

- **Integrity (0–40):** the script ran, the output format is right, the plots are good, and the
  requested results are reported.
- **Accuracy (0–40):** taken mostly from the evaluation report, based on the ratio of the
  maximum relative error to the tolerance.
- **Methodological optimality (0–20):** whether the approach was suitable for the problem.

Note that the *reward* steers the loop,
but whether a problem counts as *solved* in the analysis depends only on whether the automatic
evaluation passed.

## 5. Configuration

All settings are in [agentic_ode/config.py](agentic_ode/config.py), in the frozen dataclass
`AppConfig`. Change the defaults there. There are no CLI flags for them, so that every run of a
batch uses the same configuration.

### Models per role

```python
strategist: ModelConfig = ModelConfig(model="gemini-3.8-flash", provider="google")
coder:      ModelConfig = ModelConfig(model="gemini-3.5-flash-lite", provider="google")
critic:     ModelConfig = ModelConfig(model="gemini-4-hydrogen", provider="google")
agent:      ModelConfig = ModelConfig(model="gemini-3.8-flash", provider="google")  # single-agent mode only
```

`ModelConfig(model, provider, temperature=0.0)` accepts these providers:

| provider | env variable | LangChain class |
|----------|--------------|-----------------|
| `google` | `GOOGLE_API_KEY` | `ChatGoogleGenerativeAI` |
| `groq`   | `GROQ_API_KEY`   | `ChatGroq` |
| `nvidia` | `NVIDIA_API_KEY` | `ChatNVIDIA` |

`ollama` is listed in `PROVIDER_ENV_KEYS`, but [llm.py](agentic_ode/llm.py) `make_chat_model` has
no chat model for it yet. To add a provider, add a branch in `make_chat_model` and an entry in
`PROVIDER_ENV_KEYS`.

The critic receives the plots as images, so give it a model that accepts image input.

### Loop and execution settings

| Field | Default | Meaning |
|-------|---------|---------|
| `max_iters` | 3 | strategist → coder → critic iterations per run |
| `max_debug_attempts` | 2 | runs of the script per iteration (the first one plus fixes) |
| `llm_retries` | 2 | re-prompts when a model's answer cannot be parsed (no code block, no `REWARD:` line, …) |
| `exec_timeout` | 120 s | wall-clock limit per script |
| `exec_memory_mb` | 4096 | address-space limit |
| `exec_file_mb` | 100 | maximum size of any file the script writes |
| `exec_max_procs` | 256 | maximum processes and threads |
| `runs_dir` | `runs/` | where run folders are created |

Timeouts and client-side retries for the API requests (`REQUEST_TIMEOUT`, `NVIDIA_TIMEOUT`,
`API_RETRIES`) are set at the top of `llm.py`.

### Overrides in code

`get_config()` builds a modified config without editing the defaults:

```python
from agentic_ode.config import get_config
cfg = get_config({"max_iters": 5, "coder": {"model": "openai/gpt-oss-120b", "provider": "groq"}})
cfg = get_config(model="gemini-3.8-flash", provider="google")   # same model for every role
```

`single_agent_config(cfg)` returns the ablation config: `single_agent=True`, `max_iters=1` and
`max_debug_attempts=0`.

## 6. Problems

A problem is a JSON file in [problems/](problems/):

```json
{
    "problem_name": "newton_cooling",
    "problem": "A cup of coffee cools according to Newton's law of cooling\n$$\\dot{T}(t) = -k\\,(T(t) - T_{\\mathrm{env}})$$\n... Solve the equation on the interval $t \\in [0, 60]$ and plot $T(t)$."
}
```

- `problem` is the text the agents see. It can use LaTeX (escape backslashes in JSON).
- `problem_name` names the run folder `runs/<problem_name>/` and selects the evaluator.
  It must match a key in `EVALUATORS` at the bottom of [evaluator.py](agentic_ode/evaluator.py).
  If no evaluator matches, the run still works, but it is not checked automatically and the
  critic is told that there was no evaluation.

[problems/problems.tex](problems/problems.tex) has all problems with their sources, formatted for
LaTeX. [problems/template.json](problems/template.json) is a starting point for new problems; the
batch runner skips it.

### Problem set

| Group | Problems |
|-------|----------|
| Basic / analytical | `dahlquist`, `newton_cooling`, `radioactive_decay`, `drying_cloth`, `damped_oscillator`, `rlc_circuit` |
| Word problems (ODE-Bench) | `ode-bench-0`, `ode-bench-4`, `ode-bench-9`, `ode-bench-17` (`problem_name` `"ODE BENCHMARK n"`) |
| Modelling | `falling_body`, `cannon_shot`, `forest_biomass`, `pollution_tank`, `insect_population`, `newton_cooling_unknown_t0` |
| Higher order / systems | `coupled_higher_order`, `vanderpol_mu`, `vanderpol_eps` |
| Stiff | `robertson_kinetics`, `hires`, `deceptive_stiffness` |
| Traps | `misleading_log_exp` |

### Adding a problem

1. Create `problems/my_problem.json` with a unique `problem_name`.
2. Add an evaluator in `evaluator.py` by subclassing `BaseEvaluator`:

   ```python
   class MyProblemEvaluator(BaseEvaluator):
       """x' = -x^2, x(0) = 1, on [0, 10]."""
       t_end = 10.0
       states = ["x"]                       # reference state order
       aliases = {"x": ["y", "u"]}          # other names a script may use
       tol = 1e-4                           # max error relative to each state's max |value|

       def y0(self):
           return np.array([1.0])

       def rhs(self, t, y):
           return -y ** 2

       def exact(self, t):                  # optional; otherwise the reference is computed numerically
           return (1.0 / (1.0 + t))[None, :]
   ```

   Other hooks you can define:
   - `optional_states`: states that are only compared if the script returns them.
   - `jac(self, t, y)`: an analytical Jacobian, for stiff problems.
   - `ref_method` and `ref_check_method`: the two numerical reference solvers.
   - `extra_checks(self, t, y)`: invariants such as conservation or positivity, written with
     `self.limit(value, min=…, max=…)`.
   - A check for requested scalar answers, with tolerance `answer_tol`. See existing evaluators
     such as `NewtonCoolingUnknownT0Evaluator` or `CannonShotEvaluator`.
3. Register the evaluator: `EVALUATORS["my_problem"] = MyProblemEvaluator`.
4. Optionally, add the problem to `problems/problems.tex`.

How the evaluator compares a script's solution with the reference:

- The script's states are matched to the reference states by name, using `aliases` and spelling
  normalisation (`x_dot`, `xDot` and `x'` all match). If the names don't match, it falls back to
  matching by position.
- `t` must be strictly increasing, start at `t0` or later and end at `t_end`.
- The error of each state is `|y − y_ref| / max|y_ref|`.

## 7. Output of a run

Each run creates `runs/<problem_name>/<timestamp>/`:

```
runs/newton_cooling/2026-12-22_14-03-11/
├── summary.json              # whole run: stop reason, rewards, best iteration, durations, token usage
├── iteration_1/
│   ├── plan.md               # strategist's plan (not in single-agent mode)
│   ├── critic_report.md      # critic's diagnostic report, ends with "REWARD: <n>"
│   ├── usage.json            # one record per LLM request (role, model, tokens, time, errors)
│   ├── attempt_1/
│   │   ├── solver.py         # the generated script
│   │   ├── run.json          # exit code, timeout, stdout, stderr, solve() result
│   │   ├── evaluation.json   # evaluator report (only for the last attempt of the iteration)
│   │   └── output/           # the script's working directory: plots and other files
│   └── attempt_2/ …          # if the first attempt failed and the coder fixed it
└── iteration_2/ …
```

Useful fields in `summary.json`:

- `stop_reason`
- `best_reward` and `best_iteration`
- `rewards`: one per iteration
- `iterations[*].evaluation_passed`, `max_rel_err`, `approach`, `method`, `outcome`
- `usage.by_role`: token counts and LLM time per agent

`summary.json` is rewritten after every iteration (with `stop_reason: "running"`), so you can
inspect a run while it is still going.

## 8. Batch runs (benchmarks)

[agentic_ode/batch.py](agentic_ode/batch.py) runs many problems several times each. Every run is
its own `python -m agentic_ode` process, so it behaves exactly like a single run.

```bash
python -m agentic_ode.batch                                # all problems, 5 repetitions each
python -m agentic_ode.batch -k 3 rlc_circuit hires         # selected problems (problem_name, file name or path)
python -m agentic_ode.batch --name eval_v6                 # name the batch folder (default: timestamp)
python -m agentic_ode.batch --timeout 1800                 # kill a single run after 30 minutes
python -m agentic_ode.batch --single-agent --name ablation # ablation batch
```

Resume an interrupted batch (Ctrl-C, quota exhausted, reboot):

```bash
python -m agentic_ode.batch --resume runs/_batches/eval_v6
python -m agentic_ode.batch --resume runs/_batches/eval_v6 --retry-errors   # also redo failed runs
```

How a batch behaves:

- **Order.** Runs go by repetition: repetition 1 of every problem, then repetition 2, and so on.
  A partial batch therefore still covers every problem, and requests to one provider are spread
  over different problems.
- **Status.** Each run gets a status: `completed`, `provider_error`, `unusable_llm_response`,
  `no_reward`, `batch_timeout` or `crashed`.
- **Stopping on provider errors.** After 3 `provider_error`s in a row (e.g. a rate limit or
  exhausted quota), the batch stops and prints the command to resume it.
- **Retrying.** `--retry-errors` redoes only `provider_error`, `batch_timeout` and `crashed`
  runs. Those are infrastructure failures. Agent failures (`unusable_llm_response`,
  `no_reward`) are kept, so the results are not distorted. A retried run marks the old entry as
  `"superseded": true`.
- **Config check.** A resumed batch always uses the mode it was started with. If `config.py`
  changed since the batch started, it prints a warning.

The batch folder `runs/_batches/<name>/` contains:

```
manifest.json   start time, repetitions, problem list, config snapshot, one entry per finished run
logs/           console output of every run (<problem>_rep<k>.log)
```

The manifest is written after every run, so nothing finished is lost if the batch is interrupted.

## 9. Aggregating results

[agentic_ode/aggregate.py](agentic_ode/aggregate.py) builds result tables from stored files only.
It never runs or re-evaluates anything.

```bash
python -m agentic_ode.aggregate eval_v5                    # one batch (name or folder)
python -m agentic_ode.aggregate eval_v4 eval_v5            # several batches, plus a comparison table
```

For each batch it (over)writes `runs/_batches/<name>/results/` with:

| File | Content |
|------|---------|
| `results.md` | all tables (also printed to the console) |
| `tables.tex` | the same tables as LaTeX `table` environments |
| `runs.csv` | one row per run, for your own plots and checks |

The tables are:

- solve rate per problem,
- solved-by-iteration k,
- failure categories (script failures and evaluation failures),
- critic reward versus evaluation outcome,
- token usage and time per role,
- with several batches, a comparison table.

Definitions used in the tables:

- **Counted run:** any run except `provider_error`, `batch_timeout` and `crashed`. The others are
  listed, but are left out of every rate, mean and median.
- **Solved:** some iteration passed the automatic evaluation. The critic's reward plays no role.
- **Error and approach:** taken from the first iteration that passed.
- Batches are **never pooled**, because their models, prompts or evaluator may differ.

## 10. Other tools

```bash
# Re-evaluate an existing run (its last attempt) with the current evaluator
python -m agentic_ode.evaluator runs/damped_oscillator/2026-12-06_15-53-38

# Check API connectivity for the strategist's model
python -m agentic_ode.testing
```

[agentic_ode/loop.py](agentic_ode/loop.py) holds only pseudocode of the loop, for reference. It is
not used.

## 11. Repository layout

```
AgenticODE/
├── agentic_ode/
│   ├── __main__.py        # single run: the strategist → coder → executor → evaluator → critic loop
│   ├── agents.py          # agent calls (plan, write/fix code, single-agent solve, critique, reward parsing)
│   ├── prompts.py         # all system prompts and prompt builders, the solve contract
│   ├── llm.py             # provider-agnostic LLM calls, response parsing, retries, usage logging
│   ├── config.py          # AppConfig / ModelConfig, API key handling, get_config, single_agent_config
│   ├── executor.py        # bubblewrap sandbox, run.json, reading plots safely
│   ├── sandbox_runner.py  # runs inside the sandbox, captures solve()'s return value
│   ├── evaluator.py       # BaseEvaluator and one evaluator per problem
│   ├── batch.py           # benchmark runner (manifest, resume, retry)
│   ├── aggregate.py       # result tables (Markdown, LaTeX, CSV)
│   ├── testing.py         # API smoke test
│   └── loop.py            # pseudocode only
├── problems/              # problem JSON files, template.json, problems.tex
├── runs/                  # all output (git-ignored)
├── .env.template          # API key template
└── pyproject.toml
```

## 12. Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `Refusing to run generated code without a sandbox: bwrap and prlimit are required` | Install `bubblewrap` and `util-linux`. On Ubuntu ≥ 24.04, unprivileged user namespaces may be blocked by AppArmor; allow them for `bwrap`, or set `kernel.apparmor_restrict_unprivileged_userns=0`. |
| `Missing API key(s): …` | Add the key to `.env` in the project root. |
| `Stopping: iteration k: … request failed …` | Provider error (rate limit, 5xx, timeout). In a batch, use `--resume … --retry-errors` later. |
| `… no usable response …` | The model didn't follow the output format (no code block, no `REWARD:` line) within `llm_retries` re-prompts. Try a stronger model or more retries. |
| `No evaluator for 'xyz', skipping evaluation` | The `problem_name` has no entry in `EVALUATORS`. |
| Script killed by `SIGKILL` / `SIGXFSZ` | Memory or file-size limit hit. Raise `exec_memory_mb` / `exec_file_mb` if that is legitimate. |
| `Unknown problem 'xyz'` in a batch | Use the `problem_name`, the file name without `.json`, or a path. |
