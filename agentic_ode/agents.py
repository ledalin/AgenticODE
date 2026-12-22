import re

from .config import AppConfig
from .executor import ExecResult, failure_reason
from .llm import call_code, call_parsed, call_text
from .prompts import (CODING_AGENT_SYSTEM_PROMPT_V10, CRITIC_AGENT_SYSTEM_PROMPT_V6,
                      CRITIC_SINGLE_AGENT_SYSTEM_PROMPT_V1, SINGLE_AGENT_SYSTEM_PROMPT_V2,
                      STRATEGIST_AGENT_SYSTEM_PROMPT_V6, generate_critic_prompt,
                      generate_debug_prompt, generate_single_agent_critic_prompt,
                      generate_single_agent_prompt, generate_strategist_prompt,
                      generate_strategist_refinement_prompt)

# The critic ends its report with "REWARD: <number>" (Markdown emphasis tolerated).
_REWARD_RE = re.compile(r"^[\s*_#>]*REWARD[\s*_]*:[\s*_]*([0-9]*\.?[0-9]+)", re.IGNORECASE | re.MULTILINE)


def create_plan(problem: str, cfg: AppConfig, history: list[dict] | None = None,
                previous_plan: str | None = None, critic_report: str | None = None) -> str:
    if history:
        prompt = generate_strategist_refinement_prompt(problem, history, previous_plan or "",
                                                       critic_report or "")
    else:
        prompt = generate_strategist_prompt(problem)
    return call_text(cfg.strategist, STRATEGIST_AGENT_SYSTEM_PROMPT_V6, prompt,
                     retries=cfg.llm_retries, role="strategist")


def write_code(task: str, cfg: AppConfig) -> str:
    
    return call_code(cfg.coder, CODING_AGENT_SYSTEM_PROMPT_V10, task,
                     retries=cfg.llm_retries, role="coder")


def solve_directly(problem: str, cfg: AppConfig) -> str:
    """Single-agent ablation: the script, written directly from the problem without a plan."""
    return call_code(cfg.agent, SINGLE_AGENT_SYSTEM_PROMPT_V2, generate_single_agent_prompt(problem),
                     retries=cfg.llm_retries, role="agent")


def fix_code(task: str, code: str, result: ExecResult, cfg: AppConfig) -> str:
    prompt = generate_debug_prompt(task, code, failure_reason(result, cfg), result.stderr,
                                   timeout=cfg.exec_timeout, memory_mb=cfg.exec_memory_mb)
    return call_code(cfg.coder, CODING_AGENT_SYSTEM_PROMPT_V10, prompt,
                     retries=cfg.llm_retries, role="coder-debug")

def _parse_critic_answer(text: str) -> tuple[str, float]:
    matches = _REWARD_RE.findall(text)
    if not matches:
        raise ValueError('The report must end with a line "REWARD: <number between 0 and 100>".')
    reward = float(matches[-1])
    if not 0.0 <= reward <= 100.0:
        raise ValueError(f"The reward must be between 0 and 100, got {reward}.")
    return text.strip() + "\n", reward


def critique(problem: str, plan: str, evaluation: dict | None,
             plots: list[tuple[str, bytes]], cfg: AppConfig) -> tuple[str, float]:
    """Ask the critic to assess an attempt. `plots` are (file name, PNG bytes).
    Returns the Markdown diagnostic report and the reward in [0, 100]."""
    prompt = generate_critic_prompt(problem, plan, evaluation, [name for name, _ in plots])
    return call_parsed(cfg.critic, CRITIC_AGENT_SYSTEM_PROMPT_V6, prompt, _parse_critic_answer,
                       images=[png for _, png in plots], retries=cfg.llm_retries, role="critic")


def critique_single_agent(problem: str, code: str, evaluation: dict | None,
                          plots: list[tuple[str, bytes]], cfg: AppConfig) -> tuple[str, float]:
    """Like critique, for a script written without a plan: the critic sees the script instead."""
    prompt = generate_single_agent_critic_prompt(problem, code, evaluation,
                                                 [name for name, _ in plots])
    return call_parsed(cfg.critic, CRITIC_SINGLE_AGENT_SYSTEM_PROMPT_V1, prompt, _parse_critic_answer,
                       images=[png for _, png in plots], retries=cfg.llm_retries, role="critic")
