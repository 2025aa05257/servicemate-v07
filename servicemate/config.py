"""Central configuration for ServiceMate (V07: Appliance repair service, Hinglish challenge).

Every value can be overridden with an environment variable SM_<NAME>, e.g.
SM_BACKEND=hf SM_MODEL=Qwen/Qwen2.5-7B-Instruct. Experiment scripts change the
environment and call reload(). Justifications: docs/design_choices.md.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# field name -> (ENV NAME, default)
SPEC = {
    # model / backend
    "backend": ("BACKEND", "mock"),                 # hf | ollama | openai | mock
    "model": ("MODEL", "Qwen/Qwen2.5-7B-Instruct"),
    "load_in_4bit": ("LOAD_4BIT", False),
    "api_base": ("API_BASE", "http://localhost:11434"),
    "api_key": ("API_KEY", ""),
    "seed": ("SEED", 42),
    # generation settings per turn type (Task 2d)
    "temp_nlu": ("TEMP_NLU", 0.0),
    "temp_react": ("TEMP_REACT", 0.0),
    "temp_response": ("TEMP_RESPONSE", 0.3),
    "top_p": ("TOP_P", 0.9),
    "max_new_tokens_nlu": ("MAX_NEW_NLU", 300),
    "max_new_tokens_react": ("MAX_NEW_REACT", 250),
    "max_new_tokens_response": ("MAX_NEW_RESPONSE", 200),
    # prompting
    "system_prompt_version": ("SYSTEM_PROMPT", "v2"),
    "nlu_method": ("NLU_METHOD", "few_shot"),       # zero_shot | few_shot | cot
    # orchestration
    "agent_mode": ("AGENT_MODE", "react"),          # react | baseline
    "react_max_steps": ("REACT_MAX_STEPS", 6),
    # memory
    "stm_strategy": ("STM", "summary"),             # window | summary
    "stm_window_turns": ("STM_WINDOW", 4),
    "ltm_retrieval": ("LTM", "hybrid"),             # hybrid | recency
    "ltm_top_k": ("LTM_TOPK", 5),
    # token budget (Task 4e)
    "context_budget": ("CONTEXT_BUDGET", 4096),
    "reply_reserve": ("REPLY_RESERVE", 512),
    "budget_strategy": ("BUDGET_STRATEGY", "priority"),  # priority | fifo
    # special challenge + own improvement (Task 6)
    "hinglish_support": ("HINGLISH", True),
    "date_grounding": ("DATE_GROUNDING", True),
    # optimisation (Task 5b)
    "optimize": ("OPTIMIZE", False),
    # reliability / fault injection (Task 3d)
    "tool_fail_rate": ("TOOL_FAIL_RATE", 0.0),
    "tool_max_retries": ("TOOL_RETRIES", 2),
    "crash_after_react_step": ("CRASH_AFTER_STEP", 0),
    # paths / bookkeeping
    "db_path": ("DB", str(ROOT / "data" / "servicemate.db")),
    "log_path": ("LOG", str(ROOT / "logs" / "servicemate.jsonl")),
    "prompts_dir": ("PROMPTS_DIR", str(ROOT / "prompts")),
    "experiment": ("EXPERIMENT", "interactive"),
    "run_id": ("RUN_ID", ""),
}


def _env(name: str, default):
    v = os.environ.get("SM_" + name)
    if v is None or v == "":
        return default
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(float(v))
    if isinstance(default, float):
        return float(v)
    return v


@dataclass
class Config:
    backend: str
    model: str
    load_in_4bit: bool
    api_base: str
    api_key: str
    seed: int
    temp_nlu: float
    temp_react: float
    temp_response: float
    top_p: float
    max_new_tokens_nlu: int
    max_new_tokens_react: int
    max_new_tokens_response: int
    system_prompt_version: str
    nlu_method: str
    agent_mode: str
    react_max_steps: int
    stm_strategy: str
    stm_window_turns: int
    ltm_retrieval: str
    ltm_top_k: int
    context_budget: int
    reply_reserve: int
    budget_strategy: str
    hinglish_support: bool
    date_grounding: bool
    optimize: bool
    tool_fail_rate: float
    tool_max_retries: int
    crash_after_react_step: int
    db_path: str
    log_path: str
    prompts_dir: str
    experiment: str
    run_id: str

    def as_dict(self):
        d = asdict(self)
        d.pop("api_key", None)
        return d


def load() -> Config:
    return Config(**{f: _env(env, default) for f, (env, default) in SPEC.items()})


CFG = load()


def reload() -> Config:
    """Re-read the environment (experiment scripts change settings between runs)."""
    global CFG
    CFG = load()
    return CFG
