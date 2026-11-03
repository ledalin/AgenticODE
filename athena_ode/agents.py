from .config import AppConfig
from .llm import call_code
from .prompts import CODING_AGENT_SYSTEM_PROMPT_V2


def write_code(problem: str, cfg: AppConfig, plan = None) -> str:
    """Ask the coder LLM for a Python script that solves `problem`."""
    return call_code(cfg.coder, CODING_AGENT_SYSTEM_PROMPT_V2, problem,
                     retries=cfg.llm_retries, role="coder")


def create_plan(problem: str, cfg: AppConfig):  
    #todo
    pass

def critique(problem: str):     #should take problem, solver script, output
    #todo
    pass                        #should return feedback
