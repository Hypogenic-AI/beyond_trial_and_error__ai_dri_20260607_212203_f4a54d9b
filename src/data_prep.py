"""
Phase 2 — Data preparation.

Builds:
  results/instances.json   : N held-out test instances (forward=False = "X is done by using ___")
  results/atom_kb.json     : the knowledge base of existing atomic concepts (from train)
  results/atom_emb.npy     : SPECTER embeddings of every atom (aligned to atom_kb order)
  results/retrieval.json   : per-instance retrieved atoms with Near/Mid/Far distance bands,
                             leakage-filtered (ground-truth target & near-duplicates removed)
"""
import os, re, json, argparse
import numpy as np
from common import (DATA, RESULTS, set_seed, get_logger, load_jsonl, save_json, embed)

log = get_logger("data_prep")


def clean_context(rec):
    """Extract the problem 'context' (drop the templated 'X is done by using Material|' head)."""
    inp = rec["input"]
    ctx = inp.split("| context:", 1)[1].strip() if "| context:" in inp else inp
    return re.sub(r"\s+", " ", ctx).strip()


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def build_atom_kb(train, min_count=2, max_atoms=40000):
    """Atoms = concept phrases that appear as entity/output in the literature (train)."""
    from collections import Counter
    cnt = Counter()
    for r in train:
        for key in ("entity", "output"):
            c = norm(r[key])
            if 1 <= len(c.split()) <= 8 and len(c) >= 3:
                cnt[c] += 1
    atoms = [a for a, c in cnt.most_common() if c >= min_count][:max_atoms]
    return atoms


def main(n_instances=160, k_pool=120, seed=42):
    set_seed(seed)
    log.info("Loading SciMON splits ...")
    test = load_jsonl(os.path.join(DATA, "test.json"))
    train = load_jsonl(os.path.join(DATA, "train.json"))
    log.info(f"test={len(test)} train={len(train)}")

    # ---- 1. Select clean 'invention' instances: forward=False, non-trivial context ----
    cand = []
    seen_ctx = set()
    for r in test:
        if r.get("forward") is not False:
            continue
        ctx = clean_context(r)
        if len(ctx.split()) < 12:          # need a real problem statement
            continue
        if len(r["output"].split()) > 8:   # target atom should be a concept phrase
            continue
        key = (norm(r["entity"]), norm(r["output"]), ctx[:60])
        if key in seen_ctx:
            continue
        seen_ctx.add(key)
        cand.append({
            "id": r["id"], "year": r.get("year"),
            "entity": r["entity"].strip(), "relation": r["relation"],
            "target": r["output"].strip(),       # ground-truth invented/combined element
            "context": ctx, "rel_sent": r["rel_sent"].strip(),
        })
    log.info(f"{len(cand)} candidate instances after filtering")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(cand))[:n_instances]
    instances = [cand[i] for i in sorted(idx.tolist())]
    for i, ins in enumerate(instances):
        ins["qid"] = i
    save_json(instances, os.path.join(RESULTS, "instances.json"))
    log.info(f"Saved {len(instances)} instances")

    # ---- 2. Build atom KB and embed ----
    log.info("Building atom KB from train ...")
    atoms = build_atom_kb(train)
    log.info(f"{len(atoms)} unique atoms; embedding with SPECTER ...")
    atom_emb = embed(atoms)               # (A, d) normalized
    np.save(os.path.join(RESULTS, "atom_emb.npy"), atom_emb)
    save_json(atoms, os.path.join(RESULTS, "atom_kb.json"))
    log.info(f"atom_emb shape={atom_emb.shape}")

    # ---- 3. Retrieval + Near/Mid/Far bands (leakage-filtered) ----
    log.info("Embedding instance queries & targets ...")
    queries = [f"{ins['entity']}. {ins['context']}" for ins in instances]
    q_emb = embed(queries)
    t_emb = embed([ins["target"] for ins in instances])
    atom_norm = [a for a in atoms]

    # Distance bands are drawn from the FULL ranked atom list (not a narrow top pool),
    # so Near/Mid/Far reflect genuine cross-domain reach. Each band = K atoms centred on a
    # target percentile of the similarity ranking, leakage-filtered.
    K = 6
    A = len(atoms)
    band_pct = {"near": 0.0, "mid": 0.50, "far": 0.90}  # 0=most similar ... 0.90=distant
    retrieval = []
    for i, ins in enumerate(instances):
        sims = atom_emb @ q_emb[i]                     # cos sim to query
        tgt = norm(ins["target"])
        tsim = atom_emb @ t_emb[i]
        order = np.argsort(-sims)                       # high -> low similarity
        # leakage-filtered ranked list of (atom_index) preserving similarity order
        valid = [int(j) for j in order
                 if not (atom_norm[j] == tgt or tgt in atom_norm[j] or atom_norm[j] in tgt
                         or tsim[j] > 0.88)]
        m = len(valid)
        bands, bsims = {}, {}
        for name, pct in band_pct.items():
            center = int(pct * (m - 1))
            start = min(max(0, center - K // 2), m - K)
            sel = valid[start:start + K]
            bands[name] = [atoms[j] for j in sel]
            bsims[name] = float(np.mean([sims[j] for j in sel]))
        retrieval.append({
            "qid": i, "near": bands["near"], "mid": bands["mid"], "far": bands["far"],
            "near_sim": bsims["near"], "mid_sim": bsims["mid"], "far_sim": bsims["far"],
            "pool_size": m,
        })
    save_json(retrieval, os.path.join(RESULTS, "retrieval.json"))
    bands = np.array([[r["near_sim"], r["mid_sim"], r["far_sim"]] for r in retrieval])
    log.info("Mean band sims  Near=%.3f Mid=%.3f Far=%.3f" % tuple(bands.mean(0)))
    log.info("Data prep complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    args = ap.parse_args()
    main(n_instances=args.n)
