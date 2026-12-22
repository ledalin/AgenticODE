"""Runs inside the sandbox: executes a generated script as __main__ and records
what its top-level solve() function returns.

Usage: python -I sandbox_runner.py <script> <result_file>

The script runs unchanged, including its own `if __name__ == "__main__":` block.
Returns from solve() are caught with sys.monitoring; the last one is written to
<result_file> as JSON when the script ends, whether it succeeded or not.
This file must stay standalone: the agentic_ode package is not mounted in the sandbox.
"""
import json
import runpy
import sys
import traceback

script, result_file = sys.argv[1], sys.argv[2]
mon = sys.monitoring
TOOL = mon.PROFILER_ID
captured = {"calls": 0, "result": None}


def to_jsonable(obj):
    """Convert solve()'s return value to JSON types (numpy arrays/scalars via .tolist())."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, "tolist"):      # numpy array or numpy scalar
        return to_jsonable(obj.tolist())
    if hasattr(obj, "__float__"):   # e.g. a SymPy number; expressions with symbols raise
        try:
            return float(obj)
        except (TypeError, ValueError):
            pass
    return repr(obj)


def on_return(code, offset, value):
    if code.co_filename == script and code.co_qualname == "solve":
        captured["calls"] += 1
        try:
            captured["result"] = to_jsonable(value)   # convert now, before the script can modify it
        except Exception as e:
            captured["result"] = f"<could not convert solve() result: {e!r}>"
        return None
    return mon.DISABLE   # stop watching this function; keeps the overhead negligible


mon.use_tool_id(TOOL, "agentic_ode")
mon.register_callback(TOOL, mon.events.PY_RETURN, on_return)
mon.set_events(TOOL, mon.events.PY_RETURN)
sys.argv = [script]
exit_code = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit:
    raise
except BaseException as e:
    # Print the traceback from the script's first frame on, without this runner's frames.
    tb = e.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename != script:
        tb = tb.tb_next
    traceback.print_exception(type(e), e, tb)
    exit_code = 1
finally:
    mon.set_events(TOOL, 0)
    with open(result_file, "w") as f:
        json.dump(captured, f)
sys.exit(exit_code)
