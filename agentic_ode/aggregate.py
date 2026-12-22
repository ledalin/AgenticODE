"""Aggregate the runs of one or more batches into result tables.

Usage (from the project root):
    python -m agentic_ode.aggregate eval_v5             # batch name or folder
    python -m agentic_ode.aggregate eval_v4 eval_v5     # several batches, plus a comparison

Only stored files are read (manifest.json, summary.json, run.json); nothing is run or
re-evaluated. For every batch the folder runs/_batches/<name>/results/ is (over)written:
    results.md    all tables, also printed
    tables.tex    the same tables for LaTeX, one table environment each
    runs.csv      one row per run, for own plots and checks

Definitions
    counted run     a run that did not end with provider_error, batch_timeout or crashed.
                    The other runs are reported, but are in no rate, mean or median.
    solved          some iteration passed the automatic evaluation. The critic's reward
                    plays no role in this.
    solved by k     solved in iteration k or earlier, divided by all counted runs.
    error           max_rel_err of the evaluation, i.e. the largest error over all states and
                    time points, in the first iteration that passed. Unsolved runs have none.
    approach        analytical or numerical, and the method, as the script reported them in the
                    first iteration that passed. Unsolved runs have none.
Superseded manifest entries (replaced by --retry-errors) are skipped.
Batches are never pooled: their models, prompts or evaluator may differ.
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from .batch import BATCHES_DIR, RETRY_STATUSES, active_runs
from .config import PROJECT_ROOT

ROLES = ("strategist", "coder", "coder-debug", "agent", "critic")
TOKEN_KEYS = ("input_tokens", "output_tokens")


# Loading

def script_failure(run: dict) -> str:
    """Category of a failed script execution, from its run.json."""
    if run["timed_out"]:
        return "time limit exceeded"
    lines = (run.get("stderr") or "").strip().splitlines()
    last = lines[-1] if lines else ""
    if run["exit_code"] == 0:
        return "no usable return value of solve()"
    if "checkodesol" in last:
        return "script's own SymPy check (checkodesol) failed"
    name = last.split(":")[0].split(".")[-1].strip()
    return name if name.isidentifier() else "other error"


def evaluation_failures(problems: list[str]) -> set[str]:
    """Categories of an evaluation report's failure reasons."""
    categories = set()
    for p in problems:
        if "requested result" in p:
            categories.add("requested result wrong or missing")
        elif "exceeds tol" in p:
            categories.add("error above tolerance")
        elif p.startswith("t ") and "interval" in p:
            categories.add("wrong time interval")
        else:
            categories.add("other: " + p[:60])
    return categories


def load_run(entry: dict) -> dict:
    """One row of results for a manifest entry."""
    row = {"problem": entry["problem_name"], "repetition": entry["repetition"],
           "status": entry["status"], "counted": entry["status"] not in RETRY_STATUSES,
           "run_dir": entry["run_dir"], "duration_s": entry["duration_s"],
           "iterations": [], "script_failures": [], "usage": {}}
    path = PROJECT_ROOT / entry["run_dir"] / "summary.json" if entry["run_dir"] else None
    if path is None or not path.is_file():
        if row["counted"]:
            sys.exit(f"{entry['problem_name']} repetition {entry['repetition']}: "
                     f"{path} is missing, but the manifest says {entry['status']!r}.")
        return row
    summary = json.loads(path.read_text())
    row["iterations"] = summary["iterations"]
    row["usage"] = summary.get("usage", {}).get("by_role", {})
    # The loop only stops with this reason right after the iteration the critic accepted.
    row["accepted"] = "reward reached" in summary["stop_reason"]
    for it in row["iterations"]:
        for a in it["attempts"]:
            if not a["success"]:
                run_json = path.parent / it["folder"] / f"attempt_{a['attempt']}" / "run.json"
                row["script_failures"].append(script_failure(json.loads(run_json.read_text())))
    first = next((it for it in row["iterations"] if it["evaluation_passed"]), None)
    row["solved_in"] = first["iteration"] if first else None
    for key in ("max_rel_err", "approach", "method"):
        row[key] = first[key] if first else None
    return row


def load_batch(name: str) -> dict:
    batch_dir = next((d for d in (BATCHES_DIR / name, Path(name))
                      if (d / "manifest.json").is_file()), None)
    if batch_dir is None:
        sys.exit(f"No batch {name!r} (no manifest.json in {BATCHES_DIR / name} or {name}).")
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    rows = [load_run(r) for r in active_runs(manifest)]
    return {"name": batch_dir.resolve().name, "dir": batch_dir, "manifest": manifest,
            "rows": rows, "counted": [r for r in rows if r["counted"]],
            "n_planned": len(manifest["problems"]) * manifest["repeats"]}


# Formatting

def rate(n: int, total: int) -> str:
    return f"{n}/{total} ({100 * n / total:.0f}%)" if total else "-"


def number(value, spec: str) -> str:
    if value is None:
        return "-"
    return "0" if value == 0 and "e" in spec else format(value, spec)


def med(values) -> float | None:
    values = [v for v in values if v is not None]
    return median(values) if values else None


def avg(values) -> float | None:
    values = list(values)
    return mean(values) if values else None


def tally(values) -> str:
    """The value if all are equal, otherwise every value with its count."""
    counts = Counter(v for v in values if v is not None)
    if len(counts) <= 1:
        return next(iter(counts), "-")
    return ", ".join(f"{n} {v}" for v, n in counts.most_common())


# Tables: dicts with a key, a caption, a header and rows of strings

def solved_by(rows: list[dict], k: int) -> int:
    return sum(r["solved_in"] is not None and r["solved_in"] <= k for r in rows)


def problem_table(batch: dict) -> dict:
    def line(name, rows):
        its = [it for r in rows for it in r["iterations"]]
        return [name, tally(r["approach"] for r in rows), tally(r["method"] for r in rows),
                rate(solved_by(rows, 1), len(rows)),
                rate(sum(r["solved_in"] is not None for r in rows), len(rows)),
                number(avg(len(r["iterations"]) for r in rows), ".2f"),
                number(avg(it["n_attempts"] for it in its), ".2f"),
                number(med(r["max_rel_err"] for r in rows), ".1e"),
                number(med(r["duration_s"] for r in rows), ".0f")]
    names = dict.fromkeys(r["problem"] for r in batch["rows"])
    body = [line(n, [r for r in batch["counted"] if r["problem"] == n]) for n in names]
    total = line("All", batch["counted"])
    total[2] = total[7] = "-"       # methods and errors of different problems are not comparable
    return {"key": "problems", "caption": "Results per problem (iterations and scripts: mean; error and time: median)",
            "header": ["Problem", "Approach", "Method", "Solved (it. 1)", "Solved", "Iterations",
                       "Scripts/it.", "Error", "Time [s]"],
            "rows": body, "total": total}


def iteration_table(batch: dict) -> dict:
    rows, body = batch["counted"], []
    for k in range(1, batch["manifest"]["config"]["max_iters"] + 1):
        its = [it for r in rows for it in r["iterations"] if it["iteration"] == k]
        body.append([str(k), str(len(its)),
                     str(sum(not it["success"] for it in its)),
                     str(sum(it["success"] and it["evaluation_passed"] is False for it in its)),
                     str(sum(bool(it["evaluation_passed"]) for it in its)),
                     rate(solved_by(rows, k), len(rows))])
    return {"key": "iterations", "caption": "Effect of the refinement loop",
            "header": ["Iteration", "Runs", "No valid solution", "Evaluation failed",
                       "Evaluation passed", "Solved by k"],
            "rows": body}


def failure_table(batch: dict) -> dict:
    scripts, evaluations = Counter(), Counter()
    for r in batch["counted"]:
        scripts.update(r["script_failures"])
        for it in r["iterations"]:
            if it["success"] and it["evaluation_passed"] is False:
                evaluations.update(evaluation_failures(it["problems"]))
    return {"key": "failures", "caption": "Causes of failed scripts and failed evaluations",
            "header": ["Stage", "Cause", "Count"],
            "rows": [["script", c, str(n)] for c, n in scripts.most_common()]
                    + [["evaluation", c, str(n)] for c, n in evaluations.most_common()]}


def critic_table(batch: dict) -> dict:
    """Did the critic accept exactly the iterations that passed the evaluation?"""
    counts, rewards = Counter(), defaultdict(list)
    for r in batch["counted"]:
        for it in r["iterations"]:
            if it["evaluation_passed"] and it["success"]:
                outcome = "evaluation passed"
            elif not it["success"]:
                outcome = "no valid solution"
            else:
                outcome = ("evaluation failed" if it["evaluation_passed"] is False
                           else "not evaluated")
            if it["reward"] is None:
                verdict = "no reward"
            else:
                last = it is r["iterations"][-1]
                verdict = "accepted" if r["accepted"] and last else "rejected"
                rewards[outcome].append(it["reward"])
            counts[outcome, verdict] += 1
    body = []
    for outcome in ("evaluation passed", "evaluation failed", "no valid solution", "not evaluated"):
        n = [counts[outcome, v] for v in ("accepted", "rejected", "no reward")]
        if sum(n):
            values = rewards[outcome]
            spread = f"{min(values):g} to {max(values):g}" if values else "-"
            body.append([outcome, *map(str, n), number(avg(values), ".1f"), spread])
    return {"key": "critic", "caption": "Critic verdict per iteration",
            "header": ["Outcome", "Accepted", "Rejected", "No reward", "Mean reward",
                       "Reward range"],
            "rows": body}


def usage_table(batch: dict) -> dict:
    rows = [r for r in batch["counted"] if r["usage"]]
    body, totals = [], [0.0] * 4
    for role in ROLES:
        used = [r["usage"][role] for r in rows if role in r["usage"]]
        if not used:
            continue
        values = [sum(u[key] for u in used) / len(rows)
                  for key in ("n_calls", *TOKEN_KEYS, "llm_time_s")]
        totals = [a + b for a, b in zip(totals, values)]
        model = used[0]["model"].split(":", 1)[1].split("/")[-1]
        body.append([role, model, f"{values[0]:.2f}", *(f"{v:.0f}" for v in values[1:])])
    return {"key": "usage", "caption": "Mean LLM usage per run",
            "header": ["Agent", "Model", "Calls", "Input tokens", "Output tokens", "LLM time [s]"],
            "rows": body,
            "total": ["All", "", f"{totals[0]:.2f}", *(f"{v:.0f}" for v in totals[1:])]}


def comparison_table(batches: list[dict]) -> dict:
    body = []
    for b in batches:
        rows, cfg = b["counted"], b["manifest"]["config"]
        tokens = [sum(u[k] for u in r["usage"].values() for k in TOKEN_KEYS)
                  for r in rows if r["usage"]]
        # In a single-agent batch, one agent does the work of strategist and coder.
        single = cfg.get("single_agent", False)
        models = [cfg[role]["model"].split("/")[-1]
                  for role in ("strategist", "agent" if single else "coder", "critic")]
        if single:
            models[0] = "none (single agent)"
        body.append([b["name"], *models,
                     f"{len(rows)}/{b['n_planned']}", rate(solved_by(rows, 1), len(rows)),
                     rate(sum(r["solved_in"] is not None for r in rows), len(rows)),
                     number(avg(len(r["iterations"]) for r in rows), ".2f"),
                     number(avg(tokens), ".0f"), number(med(r["duration_s"] for r in rows), ".0f")])
    return {"key": "comparison", "caption": "Comparison of the batches",
            "header": ["Batch", "Strategist", "Coder", "Critic", "Counted runs",
                       "Solved in it. 1", "Solved", "Mean iterations", "Tokens per run",
                       "Median time [s]"],
            "rows": body}


def notes(batch: dict) -> list[str]:
    """What a reader must know before using the numbers."""
    rows, out = batch["rows"], []
    statuses = Counter(r["status"] for r in rows)
    out.append(f"{len(batch['counted'])} of {batch['n_planned']} planned runs are counted ("
               + ", ".join(f"{s}: {n}" for s, n in sorted(statuses.items())) + ").")
    if len(batch["counted"]) < batch["n_planned"]:
        out.append("WARNING: the batch is incomplete, so problems may have different numbers of runs.")
    no_evaluator = sorted({r["problem"] for r in batch["counted"] for it in r["iterations"]
                           if it["success"] and it["evaluation_passed"] is None})
    if no_evaluator:
        out.append("WARNING: no evaluator, so never counted as solved: " + ", ".join(no_evaluator))
    missing = sum(u["n_missing_tokens"] for r in batch["counted"] for u in r["usage"].values())
    if missing:
        out.append(f"WARNING: {missing} requests without token counts; the usage is too low.")
    no_usage = sum(not r["usage"] for r in batch["counted"])
    if no_usage:
        out.append(f"WARNING: {no_usage} runs without usage data are left out of the usage table.")
    return out


# Output

def to_markdown(table: dict) -> str:
    rows = [table["header"], *table["rows"], *([table["total"]] if "total" in table else [])]
    widths = [max(len(r[i]) for r in rows) for i in range(len(table["header"]))]
    lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |" for r in rows]
    lines.insert(1, "|" + "|".join("-" * (w + 2) for w in widths) + "|")
    return f"### {table['caption']}\n\n" + "\n".join(lines) + "\n"


def tex_cell(text: str) -> str:
    if text == "-":
        return "--"
    mantissa, e, exponent = text.partition("e")
    if e and mantissa.replace(".", "").isdigit():               # 1.2e-09 -> $1.2\cdot10^{-9}$
        return f"${mantissa}\\cdot10^{{{int(exponent)}}}$"
    for char in "_%&#$":
        text = text.replace(char, "\\" + char)
    return text


def to_latex(table: dict, batch_name: str) -> str:
    def line(cells):
        return " & ".join(map(tex_cell, cells)) + r" \\"
    n_text = {"problems": 3, "usage": 2, "failures": 2, "comparison": 4}.get(table["key"], 1)
    columns = "l" * n_text + "r" * (len(table["header"]) - n_text)
    total = [r"\hline", line(table["total"])] if "total" in table else []
    if table["key"] == "problems":      # the approach counts may use the empty method cell
        name, approach = map(tex_cell, table["total"][:2])
        total[1] = total[1].replace(f"{name} & {approach} & --",
                                    rf"{name} & \multicolumn{{2}}{{l}}{{{approach}}}", 1)
    return "\n".join([r"\begin{table*}[htbp]", rf"\caption{{{table['caption']}}}",
                      rf"\label{{tab:{batch_name}_{table['key']}}}", r"\centering",
                      r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
                      rf"\begin{{tabular}}{{{columns}}}", r"\hline",
                      line(table["header"]), r"\hline", *map(line, table["rows"]), *total,
                      r"\hline", r"\end{tabular}", r"\end{table*}", ""])


def write_csv(path: Path, batch: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["problem", "repetition", "status", "counted", "solved", "solved_in_iteration",
                    "n_iterations", "n_scripts", "n_failed_scripts", "rewards", "approach", "method", "max_rel_err",
                    "duration_s", *TOKEN_KEYS, "run_dir"])
        for r in batch["rows"]:
            solved_in = r.get("solved_in")
            w.writerow([r["problem"], r["repetition"], r["status"], r["counted"],
                        solved_in is not None, solved_in, len(r["iterations"]),
                        sum(it["n_attempts"] for it in r["iterations"]),
                        len(r["script_failures"]),
                        " ".join("none" if it["reward"] is None else f"{it['reward']:g}"
                                 for it in r["iterations"]),
                        r.get("approach"), r.get("method"), r.get("max_rel_err"), r["duration_s"],
                        *(sum(u[k] for u in r["usage"].values()) for k in TOKEN_KEYS),
                        r["run_dir"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("batches", nargs="+", help="batch names or folders")
    args = parser.parse_args()

    batches = [load_batch(name) for name in args.batches]
    for batch in batches:
        tables = [t for t in (f(batch) for f in (problem_table, iteration_table, failure_table,
                                                 critic_table, usage_table)) if t["rows"]]
        text = "\n".join([f"## {batch['name']}\n", *(f"- {n}" for n in notes(batch)), "",
                          *map(to_markdown, tables)])
        out = batch["dir"] / "results"
        out.mkdir(exist_ok=True)
        (out / "results.md").write_text(text)
        (out / "tables.tex").write_text("\n".join(to_latex(t, batch["name"]) for t in tables))
        write_csv(out / "runs.csv", batch)
        print(text)
        print(f"Saved to {out}\n")
    if len(batches) > 1:
        print(to_markdown(comparison_table(batches)))


if __name__ == "__main__":
    main()
