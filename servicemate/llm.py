"""LLM backends behind one interface. Every call is logged with exact token
counts, latency and generation settings (Task 1d, 5a, 5c use these numbers).

Backends
  hf      - Hugging Face transformers on local GPU (BITS Prayogshala). Exact
            token counts from the model tokenizer. Optional 4-bit (NF4).
  ollama  - local Ollama server (/api/chat). Token counts from Ollama.
  openai  - any OpenAI-compatible server (vLLM, LM Studio, hosted APIs).
  mock    - deterministic rule-based stand-in used ONLY to test the pipeline
            offline. Never report mock numbers as model results.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

from . import config, logger, tokens


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model: str


class HFBackend:
    def __init__(self, model_id: str, load_in_4bit: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        kw = {"device_map": "auto", "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        try:   # newer transformers may try to fetch optional hub "kernels"; we never want that
            self.model = AutoModelForCausalLM.from_pretrained(model_id, use_kernels=False, **kw)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        self.model.eval()
        self.name = model_id + (" [nf4]" if load_in_4bit else "")
        tokens.set_tokenizer(self.tok, model_id)

    def generate(self, messages, temperature, top_p, max_tokens, meta=None):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.model.device)
        t0 = time.time()
        with self.torch.no_grad():
            gen = dict(max_new_tokens=max_tokens, pad_token_id=self.tok.eos_token_id)
            if temperature and temperature > 0:
                gen.update(do_sample=True, temperature=temperature, top_p=top_p)
            else:
                gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            out = self.model.generate(**ids, **gen)
        new = out[0][ids["input_ids"].shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True)
        return LLMResult(text, int(ids["input_ids"].shape[1]), int(len(new)),
                         (time.time() - t0) * 1000, self.name)


class OllamaBackend:
    def __init__(self, model_id: str, base: str):
        self.model_id, self.base, self.name = model_id, base.rstrip("/"), model_id

    def generate(self, messages, temperature, top_p, max_tokens, meta=None):
        import requests
        t0 = time.time()
        r = requests.post(f"{self.base}/api/chat", json={
            "model": self.model_id, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "top_p": top_p, "num_predict": max_tokens,
                        "seed": config.CFG.seed}}, timeout=300)
        r.raise_for_status()
        j = r.json()
        return LLMResult(j["message"]["content"], j.get("prompt_eval_count", tokens.count_messages(messages)),
                         j.get("eval_count", 0), (time.time() - t0) * 1000, self.name)


class OpenAICompatBackend:
    def __init__(self, model_id: str, base: str, key: str):
        self.model_id, self.base, self.key, self.name = model_id, base.rstrip("/"), key, model_id

    def generate(self, messages, temperature, top_p, max_tokens, meta=None):
        import requests
        t0 = time.time()
        r = requests.post(f"{self.base}/v1/chat/completions",
                          headers={"Authorization": f"Bearer {self.key}"} if self.key else {},
                          json={"model": self.model_id, "messages": messages, "temperature": temperature,
                                "top_p": top_p, "max_tokens": max_tokens, "seed": config.CFG.seed},
                          timeout=300)
        r.raise_for_status()
        j = r.json()
        u = j.get("usage", {})
        return LLMResult(j["choices"][0]["message"]["content"],
                         u.get("prompt_tokens", tokens.count_messages(messages)),
                         u.get("completion_tokens", 0), (time.time() - t0) * 1000, self.name)


class MockBackend:
    name = "mock-rules"

    def generate(self, messages, temperature, top_p, max_tokens, meta=None):
        from . import mock_llm
        t0 = time.time()
        text = mock_llm.respond(messages, meta or {}, temperature)
        return LLMResult(text, tokens.count_messages(messages), tokens.count(text),
                         (time.time() - t0) * 1000 + 1.0, self.name)


_backend = None
_backend_key = None


def get_backend():
    global _backend, _backend_key
    c = config.CFG
    key = (c.backend, c.model, c.load_in_4bit, c.api_base)
    if _backend is None or _backend_key != key:
        if c.backend == "hf":
            _backend = HFBackend(c.model, c.load_in_4bit)
        elif c.backend == "ollama":
            _backend = OllamaBackend(c.model, c.api_base)
        elif c.backend == "openai":
            _backend = OpenAICompatBackend(c.model, c.api_base, c.api_key)
        else:
            _backend = MockBackend()
        _backend_key = key
    return _backend


def chat(messages: list[dict], *, purpose: str, temperature: float, max_tokens: int,
         top_p: float | None = None, meta: dict | None = None, **log_fields) -> LLMResult:
    """Single entry point for all LLM calls; logs one 'llm_call' event."""
    b = get_backend()
    top_p = config.CFG.top_p if top_p is None else top_p
    try:
        res = b.generate(messages, temperature, top_p, max_tokens, meta)
        error = None
    except Exception as e:  # network / OOM: never crash the conversation
        res = LLMResult("", tokens.count_messages(messages), 0, 0.0, getattr(b, "name", "?"))
        error = f"{type(e).__name__}: {e}"
    logger.log("llm_call", purpose=purpose, model=res.model, tokenizer=tokens.tokenizer_name(),
               prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
               total_tokens=res.prompt_tokens + res.completion_tokens,
               latency_ms=round(res.latency_ms, 1), temperature=temperature, top_p=top_p,
               max_tokens=max_tokens, error=error, output=res.text, **log_fields)
    if error:
        raise RuntimeError(error)
    return res


def extract_json(text: str):
    """Pull the first JSON object out of a model reply (handles code fences / prose)."""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        for p in parts[1::2]:
            p = p[4:] if p.lower().startswith("json") else p
            try:
                return json.loads(p.strip())
            except Exception:
                pass
    start = t.find("{")
    while start != -1:
        depth, instr, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if instr:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    instr = False
            elif ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(t[start:i + 1])
        start = t.find("{", start + 1)
    raise ValueError("no JSON object found")
