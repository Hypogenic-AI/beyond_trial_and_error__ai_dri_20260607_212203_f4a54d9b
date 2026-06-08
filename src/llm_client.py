"""LLM client. Backed by the in-process HF Transformers engine (hf_engine).

Keeps the chat_many(list_of_messages, ...) interface used by generate.py / judge.py so the
rest of the pipeline is backend-agnostic.
"""
import hf_engine


def model_name():
    return hf_engine.model_name()


def chat_many(list_of_messages, temperature=0.7, max_tokens=400, seed=None, model=None,
              max_workers=None, batch_size=48):
    seed = 42 if seed is None else seed
    return hf_engine.chat_batch(list_of_messages, temperature=temperature,
                                max_tokens=max_tokens, seed=seed, batch_size=batch_size)
