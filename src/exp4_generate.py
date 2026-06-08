"""
Experiment 4 — Does a STRUCTURED recombination operator beat the naive one (and Direct)?

The prior study (Qwen2.5-32B, results/) found the NAIVE operator (retrieve relevant atoms,
concatenate into the prompt, ask to recombine) is WORSE than Direct generation, via anchoring /
design fixation. Its #1 stated next step: implement the *structured* machinery the leading systems
add (multi-level generalization, decompose->compose, self-critique) and re-run the identical
contrasts. This script does exactly that, on the same 160 instances and same retrieved atoms.

Conditions (all on ONE OpenRouter model, for internal comparability):
  direct                : problem only (trial-and-error baseline)
  recombine_relevant    : naive operator (replication of the prior negative finding on this model)
  recombine_structured  : 3-step operator
        A) ABSTRACT each retrieved atom to its transferable principle/function
        B) RECOMBINE at the principle level (surface atoms hidden -> de-anchored; analogical transfer)
        C) CRITIQUE & REVISE (feasibility + anti-echo check)

Outputs -> results/exp4/model_outputs/gen_<cond>.json  (prior study in results/ is untouched)
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import openrouter_engine as ore
from generate import SYS, task_block, atoms_block, make_msgs, parse  # reuse prior conventions
from common import RESULTS, set_seed, get_logger, load_json, save_json

log = get_logger("exp4_generate")
EXP4 = os.path.join(RESULTS, "exp4")
os.makedirs(os.path.join(EXP4, "model_outputs"), exist_ok=True)

# ---------- Structured operator prompts ----------
ABSTRACT_SYS = (
    "You are an expert at scientific abstraction and analogical reasoning. You will be given a "
    "research goal and a list of existing research building blocks. For EACH building block, state "
    "in one short phrase the underlying TRANSFERABLE PRINCIPLE or FUNCTION it embodies — the reusable "
    "mechanism or property, NOT its surface name or domain. Think: 'what does this fundamentally DO "
    "that could transfer to other problems?'\n"
    "Respond as a numbered list, one principle per line, no extra text.")

def abstract_msgs(ins, atoms):
    bullet = "\n".join(f"{i+1}. {a}" for i, a in enumerate(atoms))
    user = (f"Research goal: enable or improve \"{ins['entity']}\" for this problem.\n"
            f"Problem context: {ins['context']}\n\n"
            f"Existing building blocks:\n{bullet}\n\n"
            "For each, give its underlying transferable principle/function.")
    return [{"role": "system", "content": ABSTRACT_SYS}, {"role": "user", "content": user}]

RECOMBINE_SYS = (
    "You are an expert research scientist and inventor. Inventions are novel recombinations of "
    "existing principles. You are given a research problem and a set of ABSTRACT transferable "
    "principles distilled from prior work. SYNTHESIZE the single most promising building block to "
    "achieve the goal by RECOMBINING two or more of these principles (and/or transferring a "
    "principle by analogy from another domain). Do NOT simply rename or restate one principle; the "
    "proposal must be a concrete mechanism that combines them. Be specific.\n"
    "Answer in exactly this format:\n"
    "NAME: <a short 2-6 word concept phrase naming the building block>\n"
    "WHY: <one sentence on which principles you combined and how it solves the problem>")

def recombine_msgs(ins, principles_text):
    user = (f"Problem context: {ins['context']}\n"
            f"Goal: design an approach that enables or improves \"{ins['entity']}\" for this problem.\n\n"
            f"Abstract transferable principles distilled from prior work:\n{principles_text}\n\n"
            "Synthesize the single most promising building block by recombining these principles.")
    return [{"role": "system", "content": RECOMBINE_SYS}, {"role": "user", "content": user}]

CRITIQUE_SYS = (
    "You are a rigorous research reviewer improving a draft invention. Given the problem and a "
    "proposed building block, check three things: (1) is it concrete and feasible? (2) is it merely "
    "an echo/rename of one existing element rather than a genuine recombination? (3) does it truly "
    "address the stated goal? If it can be improved on any of these, output an IMPROVED final "
    "proposal; otherwise restate it unchanged.\n"
    "Answer in exactly this format:\n"
    "NAME: <a short 2-6 word concept phrase>\n"
    "WHY: <one improved sentence>")

def critique_msgs(ins, name, why):
    user = (f"Problem context: {ins['context']}\n"
            f"Goal: enable or improve \"{ins['entity']}\".\n"
            f"Draft proposal -> NAME: {name}\nWHY: {why}\n\n"
            "Review and output the final improved proposal.")
    return [{"role": "system", "content": CRITIQUE_SYS}, {"role": "user", "content": user}]


def gen(msgs, model, temperature, max_tokens, seed, tag):
    log.info(f"[{tag}] {len(msgs)} calls -> {model} (T={temperature})")
    return ore.chat_batch(msgs, model=model, temperature=temperature,
                          max_tokens=max_tokens, seed=seed)


def run_structured(instances, ret, model, seed):
    """3-step structured operator. Saves intermediates for transparency."""
    # Step A: abstract the SAME 6 near atoms used by recombine_relevant
    aA = [abstract_msgs(ins, ret[ins["qid"]]["near"]) for ins in instances]
    princ = gen(aA, model, 0.7, 220, seed, "structured:A-abstract")
    # Step B: principle-level recombination (surface atoms hidden -> de-anchor)
    aB = [recombine_msgs(ins, princ[i]) for i, ins in enumerate(instances)]
    draft = gen(aB, model, 0.7, 180, seed, "structured:B-recombine")
    dparsed = [parse(d) for d in draft]
    # Step C: self-critique & revise
    aC = [critique_msgs(ins, dparsed[i][0], dparsed[i][1]) for i, ins in enumerate(instances)]
    final = gen(aC, model, 0.7, 180, seed, "structured:C-critique")
    recs = []
    for i, ins in enumerate(instances):
        name, why = parse(final[i])
        recs.append({"qid": ins["qid"], "condition": "recombine_structured",
                     "name": name, "why": why, "raw": final[i],
                     "principles": princ[i], "draft_raw": draft[i]})
    return recs


def run_simple(instances, ret, model, seed, condition):
    if condition == "direct":
        msgs = [make_msgs(ins, None) for ins in instances]
    elif condition == "recombine_relevant":
        msgs = [make_msgs(ins, ret[ins["qid"]]["near"]) for ins in instances]
    else:
        raise ValueError(condition)
    outs = gen(msgs, model, 0.7, 180, seed, condition)
    recs = []
    for ins, out in zip(instances, outs):
        name, why = parse(out)
        recs.append({"qid": ins["qid"], "condition": condition, "name": name,
                     "why": why, "raw": out})
    return recs


def main(model, conditions, n, seed=42):
    set_seed(seed)
    instances = load_json(os.path.join(RESULTS, "instances.json"))[:n]
    retrieval = load_json(os.path.join(RESULTS, "retrieval.json"))
    ret = {r["qid"]: r for r in retrieval}
    log.info(f"model={model}  n={len(instances)}  conditions={conditions}")
    for cond in conditions:
        if cond == "recombine_structured":
            recs = run_structured(instances, ret, model, seed)
        else:
            recs = run_simple(instances, ret, model, seed, cond)
        nempty = sum(1 for r in recs if not r["raw"])
        save_json(recs, os.path.join(EXP4, "model_outputs", f"gen_{cond}.json"))
        log.info(f"[{cond}] saved n={len(recs)} (empty={nempty}); e.g. -> {recs[0]['name']!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen/qwen-2.5-72b-instruct")
    ap.add_argument("--conditions", nargs="+",
                    default=["direct", "recombine_relevant", "recombine_structured"])
    ap.add_argument("--n", type=int, default=160)
    a = ap.parse_args()
    main(a.model, a.conditions, a.n)
