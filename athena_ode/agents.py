from .config import AppConfig
from .llm import call_code
from .prompts import CODER_SYSTEM


def write_code(problem: str, cfg: AppConfig) -> str:
    """Ask the coder LLM for a Python script that solves `problem`."""
    return call_code(cfg.coder, CODER_SYSTEM, problem,
                     retries=cfg.llm_retries, role="coder")
