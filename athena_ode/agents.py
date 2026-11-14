from .config import AppConfig
from .executor import ExecResult, failure_reason
from .llm import call_code
from .prompts import CODING_AGENT_SYSTEM_PROMPT_V2, generate_debug_prompt


def write_code(problem: str, cfg: AppConfig, plan = None) -> str:
    """Ask the coder LLM for a Python script that solves `problem`."""
    return call_code(cfg.coder, CODING_AGENT_SYSTEM_PROMPT_V2, problem,
                     retries=cfg.llm_retries, role="coder")


def fix_code(problem: str, code: str, result: ExecResult, cfg: AppConfig) -> str:
    """Ask the coder LLM to repair `code`, which failed with `result` when it was run.
    `problem` is the same prompt write_code() got, so the fix keeps to the original task."""
    prompt = generate_debug_prompt(problem, code, failure_reason(result, cfg), result.stderr,
                                   timeout=cfg.exec_timeout, memory_mb=cfg.exec_memory_mb)
    return call_code(cfg.coder, CODING_AGENT_SYSTEM_PROMPT_V2, prompt,
                     retries=cfg.llm_retries, role="coder-debug")


def create_plan(problem: str, cfg: AppConfig):  
    #todo
    pass

def critique(problem: str):     #should take problem, solver script, output
    #todo
    pass                        #should return feedback
