import os
import sys
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

PROVIDER_ENV_KEYS = {
    "google": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
    "ollama": "OLLAMA_API_KEY"
}
 

@dataclass(frozen=True)
class ModelConfig:
    model: str
    provider: str
    temperature: float = 0.0

    def __post_init__(self):
        if self.provider not in PROVIDER_ENV_KEYS:
            raise ValueError(
                f"Unknown provider {self.provider!r}; expected one of {sorted(PROVIDER_ENV_KEYS)}.")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be in [0, 2], got {self.temperature}.")


def _default_strategist() -> ModelConfig:      
    return ModelConfig(model="gemini-3.8-flash", provider="google")


def _default_coder() -> ModelConfig:       
    return ModelConfig(model="openai/gpt-oss-120b", provider="groq")


def _default_critic() -> ModelConfig:   
    return ModelConfig(model="gemini-3.8-flash", provider="google")


@dataclass(frozen=True)
class AppConfig:

    # --- Agents ---
    strategist: ModelConfig = field(default_factory=_default_strategist)
    #strategist: ModelConfig = ModelConfig(model="gemini-4-hydrogen", provider="google")
    #strategist: ModelConfig = ModelConfig(model="qwen/qwen3.8-27b", provider="groq")
    #strategist: ModelConfig = field(default_factory=_default_strategist)
    #coder: ModelConfig = field(default_factory=_default_coder)
    #coder: ModelConfig = ModelConfig(model="qwen/qwen3.8-27b", provider="groq")
    coder: ModelConfig = ModelConfig(model="gemini-3.5-flash-lite", provider="google")
    #critic: ModelConfig = field(default_factory=_default_critic)
    #critic: ModelConfig = ModelConfig(model="nvidia/nemotron-3.5-super-vl-120b-a12b", provider="nvidia")
    critic: ModelConfig = ModelConfig(model="gemini-4-hydrogen", provider="google")


    # --- Ablation: one agent instead of strategist and coder (see single_agent_config) ---
    single_agent: bool = False
    agent: ModelConfig = ModelConfig(model="gemini-3.5-flash-lite", provider="google")          # its model; by default the same as the coder's

    # --- Loop ---
    max_iters: int = 3           
    llm_retries: int = 2         # re-prompts when an LLM returns unparseable JSON
    max_debug_attempts: int = 2 

    # --- Execution ---
    exec_timeout: int = 120                    # seconds before a generated script is killed
    exec_memory_mb: int = 4096                 # address-space limit per process
    exec_file_mb: int = 100                    # maximum size of any file it writes, logs included
    exec_max_procs: int = 256                  # maximum processes and threads
    python_executable: str = sys.executable    # interpreter that runs generated code
    runs_dir: Path = PROJECT_ROOT / "runs"     # created by the loop when a run starts

    # --- Verifier ---
    ic_tol: float = 1e-8               # max |y(t0) - y0| allowed
    rtol_refine_factor: float = 100.0  # self-convergence rerun uses rtol / factor
    self_conv_tol: float = 1e-4        # max relative endpoint difference between the two runs

    def __post_init__(self):
        for name in ("max_iters", "exec_timeout", "exec_memory_mb", "exec_file_mb",
                     "exec_max_procs", "rtol_refine_factor"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
        for name in ("llm_retries", "max_debug_attempts"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}.")
        # Accept plain strings for paths (e.g. from the CLI or a JSON override).
        object.__setattr__(self, "runs_dir", Path(self.runs_dir))

    @property
    def roles(self) -> dict[str, ModelConfig]:
        if self.single_agent:
            return {"agent": self.agent, "critic": self.critic}
        return {"strategist": self.strategist, "coder": self.coder, "critic": self.critic}

    def check_api_keys(self) -> None:
        """Fail early if a provider used by any role has no API key set."""
        missing = sorted({
            PROVIDER_ENV_KEYS[m.provider]
            for m in self.roles.values()
            if not os.environ.get(PROVIDER_ENV_KEYS[m.provider])
        })
        if missing:
            raise RuntimeError(
                f"Missing API key(s): {', '.join(missing)}. Set them in {PROJECT_ROOT / '.env'}.")


_ROLE_NAMES = ("strategist", "coder", "critic", "agent")
_FIELD_NAMES = {f.name for f in fields(AppConfig)}


def get_config(overrides: dict | None = None, *, model: str | None = None,
               provider: str | None = None) -> AppConfig:
    """Return the default config with `overrides` applied.

    `overrides` may set top-level fields ({"max_iters": 10}) or individual role
    fields ({"coder": {"model": "gemini-3.5-flash", "provider": "google"}}).
    `model` / `provider` set the same LLM for all roles (applied first).
    """
    cfg = AppConfig()

    if model or provider:
        role_changes = {k: v for k, v in (("model", model), ("provider", provider)) if v}
        cfg = replace(cfg, **{role: replace(getattr(cfg, role), **role_changes)
                              for role in _ROLE_NAMES})

    if not overrides:
        return cfg

    unknown = set(overrides) - _FIELD_NAMES
    if unknown:
        raise KeyError(f"Unknown config field(s): {sorted(unknown)}")

    changes = {}
    for key, value in overrides.items():
        if key in _ROLE_NAMES and isinstance(value, dict):
            changes[key] = replace(getattr(cfg, key), **value)
        else:
            changes[key] = value
    return replace(cfg, **changes)


def single_agent_config(cfg: AppConfig) -> AppConfig:
    """The ablation baseline: one agent writes the script directly from the problem. It is run
    once, without debugging and refinement; the evaluation and the critic stay."""
    return replace(cfg, single_agent=True, max_iters=1, max_debug_attempts=0)


# Default configuration, importable as `from athena_ode.config import config`.
config = get_config()
