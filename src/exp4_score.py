"""
Exp 4 scoring — identical metrics to the prior study (score.py), plus an ANCHORING / echo
metric (did the proposal copy one of the 6 supplied 'near' atoms?), which was the prior study's
mechanism for why naive recombination fails. Embeddings run locally on GPU (SPECTER + mpnet).

Outputs -> results/exp4/evaluations/scored_<cond>.json  and  results/exp4/scores_long.csv
"""
import os, sys, glob, re
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, get_logger, load_json, save_json, embed

log = get_logger("exp4_score")
MPNET = "sentence-transformers/all-mpnet-base-v2"
EXP4 = os.path.join(RESULTS, "exp4")
os.makedirs(os.path.join(EXP4, "evaluations"), exist_ok=True)


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower()).strip()


def echo_flag(name, atoms, thresh=0.8):
    """True if the proposal name copies/strongly overlaps a supplied atom (token-Jaccard or substring)."""
    n = norm(name)
    if not n:
        return False
    ntok = set(n.split())
    for a in atoms:
        an = norm(a)
        if not an:
            continue
        if an in n or n in an:
            return True
        atok = set(an.split())
        if atok and ntok:
            j = len(ntok & atok) / len(ntok | atok)
            if j >= thresh:
                return True
    return False


def main():
    instances = load_json(os.path.join(RESULTS, "instances.json"))
    by_qid = {i["qid"]: i for i in instances}
    retrieval = {r["qid"]: r for r in load_json(os.path.join(RESULTS, "retrieval.json"))}
    atom_emb = np.load(os.path.join(RESULTS, "atom_emb.npy"))

    qids_sorted = sorted(by_qid)
    tidx = {q: k for k, q in enumerate(qids_sorted)}
    targets = [by_qid[q]["target"] for q in qids_sorted]
    contexts = [by_qid[q]["context"] for q in qids_sorted]
    t_sp = embed(targets); t_mp = embed(targets, name=MPNET); c_sp = embed(contexts)

    rows = []
    for path in sorted(glob.glob(os.path.join(EXP4, "model_outputs", "gen_*.json"))):
        cond = os.path.basename(path)[4:-5]
        recs = load_json(path)
        names = [r["name"] for r in recs]
        n_sp = embed(names); n_mp = embed(names, name=MPNET)
        kb_max = (n_sp @ atom_emb.T).max(axis=1)
        scored = []
        for k, r in enumerate(recs):
            q = r["qid"]; ti = tidx[q]
            near = retrieval[q]["near"]
            rec = {**r,
                   "fidelity_specter": float(n_sp[k] @ t_sp[ti]),
                   "fidelity_mpnet": float(n_mp[k] @ t_mp[ti]),
                   "novelty_ctx": 1.0 - float(n_sp[k] @ c_sp[ti]),
                   "novelty_kb": 1.0 - float(kb_max[k]),
                   "echo": int(echo_flag(r["name"], near))}
            # don't carry bulky intermediate text into the tidy csv rows
            rec.pop("principles", None); rec.pop("draft_raw", None); rec.pop("raw", None)
            scored.append({**r, **{k2: rec[k2] for k2 in
                          ("fidelity_specter", "fidelity_mpnet", "novelty_ctx", "novelty_kb", "echo")}})
            rows.append({"qid": q, "condition": cond, "name": r["name"],
                         **{k2: rec[k2] for k2 in ("fidelity_specter", "fidelity_mpnet",
                                                    "novelty_ctx", "novelty_kb", "echo")}})
        save_json(scored, os.path.join(EXP4, "evaluations", f"scored_{cond}.json"))
        m = lambda key: np.mean([s[key] for s in scored])
        log.info("[%s] n=%d fid_sp=%.3f fid_mp=%.3f nov_ctx=%.3f nov_kb=%.3f echo=%.2f" % (
            cond, len(scored), m("fidelity_specter"), m("fidelity_mpnet"),
            m("novelty_ctx"), m("novelty_kb"), m("echo")))
    pd.DataFrame(rows).to_csv(os.path.join(EXP4, "scores_long.csv"), index=False)
    log.info(f"Saved {EXP4}/scores_long.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
