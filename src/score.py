"""
Phase 4/5 — Scoring & metrics.

For every generated proposal compute:
  fidelity_specter : cos(proposal NAME, ground-truth target)   [SPECTER]
  fidelity_mpnet   : cos(proposal NAME, ground-truth target)   [all-mpnet] (robustness)
  novelty_ctx      : 1 - cos(proposal NAME, problem context)   (distance from the problem)
  novelty_kb       : 1 - max cos(proposal NAME, all KB atoms)  (distance from nearest existing atom)
Saves results/evaluations/scored_<cond>.json and a tidy results/scores_long.csv
"""
import os, json, glob
import numpy as np
import pandas as pd
from common import RESULTS, get_logger, load_json, save_json, embed

log = get_logger("score")
MPNET = "sentence-transformers/all-mpnet-base-v2"


def main():
    instances = load_json(os.path.join(RESULTS, "instances.json"))
    by_qid = {i["qid"]: i for i in instances}
    atom_emb = np.load(os.path.join(RESULTS, "atom_emb.npy"))

    # ground-truth target & context embeddings (SPECTER + mpnet)
    targets = [by_qid[q]["target"] for q in sorted(by_qid)]
    contexts = [by_qid[q]["context"] for q in sorted(by_qid)]
    qids_sorted = sorted(by_qid)
    t_sp = embed(targets); t_mp = embed(targets, name=MPNET)
    c_sp = embed(contexts)
    tidx = {q: k for k, q in enumerate(qids_sorted)}

    rows = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "model_outputs", "gen_*.json"))):
        cond = os.path.basename(path)[4:-5]
        recs = load_json(path)
        names = [r["name"] for r in recs]
        n_sp = embed(names); n_mp = embed(names, name=MPNET)
        # nearest-KB similarity (vectorised)
        kb_sim = n_sp @ atom_emb.T          # (R, A)
        kb_max = kb_sim.max(axis=1)
        scored = []
        for k, r in enumerate(recs):
            q = r["qid"]; ti = tidx[q]
            fid_sp = float(n_sp[k] @ t_sp[ti])
            fid_mp = float(n_mp[k] @ t_mp[ti])
            nov_ctx = 1.0 - float(n_sp[k] @ c_sp[ti])
            nov_kb = 1.0 - float(kb_max[k])
            rec = {**r, "fidelity_specter": fid_sp, "fidelity_mpnet": fid_mp,
                   "novelty_ctx": nov_ctx, "novelty_kb": nov_kb}
            scored.append(rec); rows.append(rec)
        save_json(scored, os.path.join(RESULTS, "evaluations", f"scored_{cond}.json"))
        log.info("[%s] n=%d  fid_sp=%.3f fid_mp=%.3f nov_ctx=%.3f nov_kb=%.3f" % (
            cond, len(scored),
            np.mean([s["fidelity_specter"] for s in scored]),
            np.mean([s["fidelity_mpnet"] for s in scored]),
            np.mean([s["novelty_ctx"] for s in scored]),
            np.mean([s["novelty_kb"] for s in scored])))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "scores_long.csv"), index=False)
    log.info(f"Saved scores_long.csv ({len(df)} rows)")


if __name__ == "__main__":
    main()
