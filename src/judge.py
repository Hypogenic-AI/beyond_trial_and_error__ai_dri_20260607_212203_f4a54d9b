"""
Phase 4/5 — LLM-as-judge quality rubric.

A judge LLM rates each proposal (BLIND to its condition) on 1-10 scales for
Novelty, Feasibility, and Relevance. Because every condition's proposals come from the
SAME generator, any self-preference bias is symmetric across conditions and cancels in
the *contrasts* (we only compare conditions, not models). We additionally calibrate the
judge's novelty against the embedding novelty metric. Proposals are shuffled before judging.
"""
import os, re, json, argparse
import numpy as np
from common import RESULTS, set_seed, get_logger, load_json, save_json
from llm_client import chat_many, model_name

log = get_logger("judge")

JSYS = ("You are a rigorous, impartial reviewer of research ideas. You will be given a research "
        "problem and a proposed building block to solve it. Rate the proposal on three 1-10 scales. "
        "Be calibrated and critical; reserve 9-10 for exceptional cases.\n"
        "Respond ONLY with a single line of JSON: "
        '{\"novelty\": <1-10>, \"feasibility\": <1-10>, \"relevance\": <1-10>}\n'
        "novelty = how non-obvious / original the combination is; "
        "feasibility = how practically implementable; "
        "relevance = how well it addresses the stated problem and goal.")

def jmsg(ins, name, why):
    user = (f"Problem context: {ins['context']}\n"
            f"Goal: enable or improve \"{ins['entity']}\".\n"
            f"Proposed building block: {name}\n"
            f"Rationale: {why}\n\nRate it.")
    return [{"role": "system", "content": JSYS}, {"role": "user", "content": user}]

JSON_RE = re.compile(r"\{[^{}]*\}")

def parse(out):
    m = JSON_RE.search(out or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {k: float(d.get(k, np.nan)) for k in ("novelty", "feasibility", "relevance")}
    except Exception:
        return None


def main(conditions, seed=42, temperature=0.0):
    set_seed(seed)
    instances = {i["qid"]: i for i in load_json(os.path.join(RESULTS, "instances.json"))}
    log.info(f"judge model = {model_name()}")
    # gather all (cond, rec) then shuffle for blind judging
    items = []
    for cond in conditions:
        for r in load_json(os.path.join(RESULTS, "evaluations", f"scored_{cond}.json")):
            items.append((cond, r))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    msgs = [jmsg(instances[items[o][1]["qid"]], items[o][1]["name"], items[o][1]["why"])
            for o in order]
    log.info(f"judging {len(msgs)} proposals (blind, shuffled) ...")
    outs = chat_many(msgs, temperature=temperature, max_tokens=60, seed=seed)
    # one retry for unparseable
    judged = [parse(o) for o in outs]
    retry_idx = [k for k, j in enumerate(judged) if j is None]
    if retry_idx:
        log.info(f"retrying {len(retry_idx)} unparseable judgments ...")
        rmsgs = [msgs[k] for k in retry_idx]
        routs = chat_many(rmsgs, temperature=0.3, max_tokens=60, seed=seed + 1)
        for k, o in zip(retry_idx, routs):
            judged[k] = parse(o)
    # write back
    out_by_cond = {c: [] for c in conditions}
    nfail = 0
    for pos, o in enumerate(order):
        cond, r = items[o]
        j = judged[pos] or {"novelty": np.nan, "feasibility": np.nan, "relevance": np.nan}
        if judged[pos] is None:
            nfail += 1
        rr = {**r, "j_novelty": j["novelty"], "j_feasibility": j["feasibility"],
              "j_relevance": j["relevance"]}
        out_by_cond[cond].append(rr)
    for cond, recs in out_by_cond.items():
        recs.sort(key=lambda x: x["qid"])
        save_json(recs, os.path.join(RESULTS, "evaluations", f"judged_{cond}.json"))
        arr = lambda k: np.nanmean([x[k] for x in recs])
        log.info("[%s] novelty=%.2f feasibility=%.2f relevance=%.2f" % (
            cond, arr("j_novelty"), arr("j_feasibility"), arr("j_relevance")))
    log.info(f"judge complete; {nfail} unparseable")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+",
                    default=["direct", "recombine_relevant", "recombine_random",
                             "band_mid", "band_far"])
    a = ap.parse_args()
    main(a.conditions)
