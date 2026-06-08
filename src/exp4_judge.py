"""
Exp 4 LLM-as-judge — uses a DIFFERENT model family (google/gemini-2.5-flash) than the
generator (Qwen-72B), directly addressing the prior study's 'judge == generator family'
limitation. Blind (condition hidden) and shuffled. Same 1-10 Novelty/Feasibility/Relevance rubric.

Outputs -> results/exp4/evaluations/judged_<cond>.json
"""
import os, sys, re, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import openrouter_engine as ore
from judge import JSYS, jmsg, parse  # reuse exact rubric + parser
from common import RESULTS, set_seed, get_logger, load_json, save_json

log = get_logger("exp4_judge")
EXP4 = os.path.join(RESULTS, "exp4")


def main(conditions, model, seed=42):
    set_seed(seed)
    instances = {i["qid"]: i for i in load_json(os.path.join(RESULTS, "instances.json"))}
    items = []
    for cond in conditions:
        for r in load_json(os.path.join(EXP4, "evaluations", f"scored_{cond}.json")):
            items.append((cond, r))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    msgs = [jmsg(instances[items[o][1]["qid"]], items[o][1]["name"], items[o][1]["why"])
            for o in order]
    log.info(f"judge={model} (cross-family); judging {len(msgs)} proposals blind+shuffled")
    outs = ore.chat_batch(msgs, model=model, temperature=0.0, max_tokens=60, seed=seed)
    judged = [parse(o) for o in outs]
    retry_idx = [k for k, j in enumerate(judged) if j is None]
    if retry_idx:
        log.info(f"retrying {len(retry_idx)} unparseable ...")
        routs = ore.chat_batch([msgs[k] for k in retry_idx], model=model,
                               temperature=0.3, max_tokens=60, seed=seed + 1)
        for k, o in zip(retry_idx, routs):
            judged[k] = parse(o)
    out_by_cond = {c: [] for c in conditions}
    nfail = 0
    for pos, o in enumerate(order):
        cond, r = items[o]
        j = judged[pos] or {"novelty": np.nan, "feasibility": np.nan, "relevance": np.nan}
        if judged[pos] is None:
            nfail += 1
        out_by_cond[cond].append({**r, "j_novelty": j["novelty"],
                                  "j_feasibility": j["feasibility"], "j_relevance": j["relevance"]})
    for cond, recs in out_by_cond.items():
        recs.sort(key=lambda x: x["qid"])
        save_json(recs, os.path.join(EXP4, "evaluations", f"judged_{cond}.json"))
        arr = lambda k: np.nanmean([x[k] for x in recs])
        log.info("[%s] novelty=%.2f feasibility=%.2f relevance=%.2f" % (
            cond, arr("j_novelty"), arr("j_feasibility"), arr("j_relevance")))
    log.info(f"judge complete; {nfail} unparseable")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--conditions", nargs="+",
                    default=["direct", "recombine_relevant", "recombine_structured"])
    a = ap.parse_args()
    main(a.conditions, a.model)
