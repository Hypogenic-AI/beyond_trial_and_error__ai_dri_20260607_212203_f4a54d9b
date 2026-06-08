"""
Phase 4 — Experiment 3: distinctness under over-generation.

For a subset of instances, draw M samples (temperature=1.0) under Direct and Recombine-Relevant.
Measure the distinct-idea rate = #embedding-clusters / M (atoms within cos>=0.8 are 'the same idea').
Tests whether recombination escapes the duplication collapse Si et al. observed (~5% unique).
"""
import os, json, argparse
import numpy as np
from common import RESULTS, set_seed, get_logger, load_json, save_json, embed
from generate import make_msgs, parse
from llm_client import chat_many
from sklearn.cluster import AgglomerativeClustering

log = get_logger("diversity")


def distinct_rate(names, thresh=0.8):
    """#clusters / #samples using agglomerative clustering on cosine distance."""
    if len(names) <= 1:
        return 1.0, 1
    emb = embed(names)
    D = 1.0 - (emb @ emb.T)
    D = np.clip(D, 0, 2); np.fill_diagonal(D, 0.0)
    cl = AgglomerativeClustering(n_clusters=None, metric="precomputed",
                                 linkage="average", distance_threshold=1 - thresh)
    labels = cl.fit_predict(D)
    k = len(set(labels))
    return k / len(names), k


def main(n_subset=60, M=8, temperature=1.0, seed=42):
    set_seed(seed)
    instances = load_json(os.path.join(RESULTS, "instances.json"))[:n_subset]
    retrieval = {r["qid"]: r for r in load_json(os.path.join(RESULTS, "retrieval.json"))}
    conds = {
        "direct": lambda ins: make_msgs(ins, None),
        "recombine_relevant": lambda ins: make_msgs(ins, retrieval[ins["qid"]]["near"]),
    }
    rows = []
    per_instance = []
    for cond, mk in conds.items():
        # M samples per instance: flatten, vary seed per sample for diversity
        msgs, owners = [], []
        for ins in instances:
            for m in range(M):
                msgs.append(mk(ins)); owners.append(ins["qid"])
        log.info(f"[{cond}] generating {len(msgs)} ({len(instances)}x{M}) ...")
        outs = chat_many(msgs, temperature=temperature, max_tokens=80, seed=seed)
        names_all = [parse(o)[0] for o in outs]
        # group by instance
        by_q = {}
        for q, nm in zip(owners, names_all):
            by_q.setdefault(q, []).append(nm)
        for q, names in by_q.items():
            dr, k = distinct_rate(names)
            per_instance.append({"qid": q, "condition": cond, "distinct_rate": dr,
                                 "n_clusters": k, "M": M, "names": names})
            rows.append(dr)
        save_json([p for p in per_instance if p["condition"] == cond],
                  os.path.join(RESULTS, "evaluations", f"diversity_{cond}.json"))
        drs = [p["distinct_rate"] for p in per_instance if p["condition"] == cond]
        log.info(f"[{cond}] mean distinct_rate={np.mean(drs):.3f} (M={M})")
    save_json(per_instance, os.path.join(RESULTS, "evaluations", "diversity_all.json"))
    log.info("Diversity experiment complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--M", type=int, default=8)
    a = ap.parse_args(); main(n_subset=a.n, M=a.M)
