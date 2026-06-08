"""
Local LLM inference via HuggingFace Transformers + PyTorch SDPA attention.
(vLLM/Triton/FlashInfer require a CUDA/C compiler that is absent in this environment;
Transformers with attn_implementation='sdpa' uses prebuilt PyTorch kernels — no JIT.)

Loads Qwen2.5-32B-Instruct in bf16 across the visible GPUs and exposes batched chat.
"""
import os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-32B-Instruct")
_TOK = None
_MODEL = None


def load():
    global _TOK, _MODEL
    if _MODEL is not None:
        return
    t = time.time()
    _TOK = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    if _TOK.pad_token is None:
        _TOK.pad_token = _TOK.eos_token
    _MODEL = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa",
    )
    _MODEL.eval()
    print(f"[hf_engine] loaded {MODEL_ID} in {time.time()-t:.0f}s "
          f"across {torch.cuda.device_count()} GPU(s)")


def model_name():
    return MODEL_ID


@torch.no_grad()
def chat_batch(list_of_messages, temperature=0.7, max_tokens=200, seed=42, batch_size=24):
    """messages = list of [{'role','content'},...]; returns list[str]. Batched, order-preserving."""
    load()
    torch.manual_seed(seed)
    do_sample = temperature is not None and temperature > 0
    outs = [None] * len(list_of_messages)
    prompts = [_TOK.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
               for m in list_of_messages]
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s:s + batch_size]
        enc = _TOK(chunk, return_tensors="pt", padding=True, truncation=True,
                   max_length=3500).to(_MODEL.device)
        gen = _MODEL.generate(
            **enc, max_new_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=0.9 if do_sample else None,
            pad_token_id=_TOK.pad_token_id,
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        dec = _TOK.batch_decode(new, skip_special_tokens=True)
        for k, d in enumerate(dec):
            outs[s + k] = d.strip()
    return outs
