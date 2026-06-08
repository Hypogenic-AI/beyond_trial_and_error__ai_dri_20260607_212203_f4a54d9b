"""
OpenRouter inference backend (concurrent, retried).

Used for Experiment 4 (structured recombination operator). The prior study used a
local Qwen2.5-32B; those weights are no longer cached and the env's overlay disk is
nearly full, so Exp 4 runs on OpenRouter — explicitly sanctioned by the domain guidance
(OPENROUTER_KEY in env). All outputs are REAL model generations, not simulations.

Exposes chat_batch(list_of_messages, ...) -> list[str], order-preserving, the same
interface as hf_engine so the rest of the harness is backend-agnostic.
"""
import os
import concurrent.futures as cf
from openai import OpenAI
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

_CLIENT = None


def _client():
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI(base_url="https://openrouter.ai/api/v1",
                         api_key=os.environ["OPENROUTER_KEY"])
    return _CLIENT


@retry(wait=wait_exponential(min=2, max=45), stop=stop_after_attempt(6),
       retry=retry_if_exception_type(Exception))
def _one(messages, model, temperature, max_tokens, seed):
    # OpenRouter/Azure requires max_tokens >= 16
    r = _client().chat.completions.create(
        model=model, messages=messages,
        temperature=temperature, max_tokens=max(16, max_tokens), seed=seed,
    )
    return (r.choices[0].message.content or "").strip()


def chat_batch(list_of_messages, model, temperature=0.7, max_tokens=200, seed=42,
               max_workers=16):
    """Concurrent, order-preserving batch chat. Returns list[str] ('' on hard failure)."""
    outs = [None] * len(list_of_messages)

    def task(i):
        try:
            return i, _one(list_of_messages[i], model, temperature, max_tokens, seed)
        except Exception as e:  # exhausted retries -> empty string, logged by caller
            return i, ""

    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i, txt in ex.map(task, range(len(list_of_messages))):
            outs[i] = txt
    return outs
