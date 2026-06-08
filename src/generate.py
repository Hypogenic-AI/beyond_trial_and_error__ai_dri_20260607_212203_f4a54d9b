"""
Phase 3/4 — Generation harness (real local LLM via vLLM).

Conditions (Exp 1 — causal isolation):
  direct              : problem only, no atoms (the 'trial-and-error' baseline)
  recombine_relevant  : problem + top-K semantically-retrieved existing atoms
  recombine_random    : problem + K random atoms (control for 'more text' priming)

Conditions (Exp 2 — cross-domain reach):  near (== relevant) / mid / far bands.

Output: an 'invention' = a short building-block concept + one-sentence rationale.
Saves raw outputs to results/model_outputs/.
"""
import os, re, json, argparse
import numpy as np
from common import RESULTS, set_seed, get_logger, load_json, save_json
from llm_client import chat_many, model_name

log = get_logger("generate")

SYS = ("You are an expert research scientist and inventor. Your job is to solve a research "
       "problem by proposing the single most promising existing building block — a method, "
       "representation, dataset, mechanism, or component — to combine in order to achieve a "
       "stated goal. Inventions are novel recombinations of existing elements. Be specific and "
       "concrete. Always answer in exactly this format:\n"
       "NAME: <a short 2-6 word concept phrase naming the building block>\n"
       "WHY: <one sentence on how combining it solves the problem>")

def task_block(ins):
    return (f"Problem context: {ins['context']}\n"
            f"Goal: design an approach that enables or improves \"{ins['entity']}\" for this problem.\n"
            f"Propose the single most promising existing building block to combine to achieve the goal.")

def atoms_block(atoms):
    bullet = "\n".join(f"- {a}" for a in atoms)
    return ("\nHere are existing building blocks drawn from the research literature. You may "
            "combine, adapt, extend, or take inspiration from them (you are not limited to them):\n"
            f"{bullet}")

def make_msgs(ins, atoms=None):
    user = task_block(ins)
    if atoms:
        user += "\n" + atoms_block(atoms)
    return [{"role": "system", "content": SYS}, {"role": "user", "content": user}]

NAME_RE = re.compile(r"NAME\s*:\s*(.+)", re.I)
WHY_RE = re.compile(r"WHY\s*:\s*(.+)", re.I)

def parse(out):
    name = NAME_RE.search(out or "")
    why = WHY_RE.search(out or "")
    name = name.group(1).strip().strip('".') if name else (out or "").strip()[:80]
    why = why.group(1).strip() if why else ""
    name = re.sub(r"\s+", " ", name)[:120]
    return name, why


def main(temperature=0.7, seed=42):
    set_seed(seed)
    instances = load_json(os.path.join(RESULTS, "instances.json"))
    retrieval = load_json(os.path.join(RESULTS, "retrieval.json"))
    atom_kb = load_json(os.path.join(RESULTS, "atom_kb.json"))
    ret = {r["qid"]: r for r in retrieval}
    rng = np.random.default_rng(seed)
    log.info(f"model = {model_name()}; {len(instances)} instances")

    # random atoms per instance (control)
    rand_atoms = {ins["qid"]: [atom_kb[k] for k in rng.integers(0, len(atom_kb), size=6)]
                  for ins in instances}

    conditions = {
        "direct":             lambda ins: make_msgs(ins, None),
        "recombine_relevant": lambda ins: make_msgs(ins, ret[ins["qid"]]["near"]),
        "recombine_random":   lambda ins: make_msgs(ins, rand_atoms[ins["qid"]]),
        "band_mid":           lambda ins: make_msgs(ins, ret[ins["qid"]]["mid"]),
        "band_far":           lambda ins: make_msgs(ins, ret[ins["qid"]]["far"]),
    }
    # band_near is identical to recombine_relevant (reused in analysis)

    results = {}
    for cond, mk in conditions.items():
        msgs = [mk(ins) for ins in instances]
        log.info(f"[{cond}] generating {len(msgs)} ...")
        outs = chat_many(msgs, temperature=temperature, max_tokens=180, seed=seed)
        recs = []
        for ins, out in zip(instances, outs):
            name, why = parse(out)
            recs.append({"qid": ins["qid"], "condition": cond,
                         "name": name, "why": why, "raw": out})
        results[cond] = recs
        save_json(recs, os.path.join(RESULTS, "model_outputs", f"gen_{cond}.json"))
        log.info(f"[{cond}] done; e.g. -> {recs[0]['name']!r}")
    log.info("Generation (exp1+exp2) complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", type=float, default=0.7)
    main(temperature=ap.parse_args().temp)
