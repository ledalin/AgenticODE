from .config import AppConfig
from .executor import ExecResult, failure_reason
from .llm import call_code, call_text
from .prompts import (CODING_AGENT_SYSTEM_PROMPT_V4, STRATEGIST_AGENT_SYSTEM_PROMPT_V2,
                      generate_debug_prompt, generate_strategist_prompt)


def create_plan(problem: str, cfg: AppConfig) -> str:
    """Ask the strategist LLM for a natural-language implementation plan for `problem`."""
    return call_text(cfg.strategist, STRATEGIST_AGENT_SYSTEM_PROMPT_V2, generate_strategist_prompt(problem),
                     retries=cfg.llm_retries, role="strategist")


def write_code(task: str, cfg: AppConfig) -> str:
    """Ask the coder LLM for a Python script that implements `task` (the prompt with the plan)."""
    
    return call_code(cfg.coder, CODING_AGENT_SYSTEM_PROMPT_V4, task,
                     retries=cfg.llm_retries, role="coder")


def fix_code(task: str, code: str, result: ExecResult, cfg: AppConfig) -> str:
    """Ask the coder LLM to repair `code`, which failed with `result` when it was run.
    `task` is the same prompt write_code() got, so the fix keeps to the plan."""
    prompt = generate_debug_prompt(task, code, failure_reason(result, cfg), result.stderr,
                                   timeout=cfg.exec_timeout, memory_mb=cfg.exec_memory_mb)
    return call_code(cfg.coder, CODING_AGENT_SYSTEM_PROMPT_V4, prompt,
                     retries=cfg.llm_retries, role="coder-debug")

def critique(problem: str):     #should take problem, solver script, output
    #todo
    pass                        #should return feedback
