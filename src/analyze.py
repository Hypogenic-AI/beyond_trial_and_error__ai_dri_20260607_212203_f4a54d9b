"""
Phase 5 — Statistical analysis & figures.

Paired comparisons on identical instances:
  H1: recombine_relevant vs direct, and vs recombine_random  (fidelity, judge metrics)
  H2: Near(=relevant)/Mid/Far trend (Spearman) on novelty & quality
  H3: distinct_rate recombine_relevant vs direct
Outputs: results/stats.json, results/summary_table.csv, figures/*.png
"""
import os, json, itertools
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS, FIGURES, get_logger, load_json

log = get_logger("analyze")
rng = np.random.default_rng(42)

COND_LABEL = {"direct": "Direct\n(no atoms)", "recombine_relevant": "Recombine\nRelevant",
              "recombine_random": "Recombine\nRandom", "band_mid": "Band\nMid", "band_far": "Band\nFar"}
METRICS_JUDGE = ["j_novelty", "j_feasibility", "j_relevance"]
METRICS_EMB = ["fidelity_specter", "fidelity_mpnet", "novelty_ctx", "novelty_kb"]


def load_judged():
    d = {}
    for c in ["direct", "recombine_relevant", "recombine_random", "band_mid", "band_far"]:
        recs = load_json(os.path.join(RESULTS, "evaluations", f"judged_{c}.json"))
        d[c] = {r["qid"]: r for r in recs}
    return d


def bootstrap_ci(x, fn=np.mean, n=10000, alpha=0.05):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    bs = [fn(rng.choice(x, size=len(x), replace=True)) for _ in range(n)]
    return float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))


def paired(d, a, b, metric):
    """paired arrays for condition a vs b over common qids."""
    qs = sorted(set(d[a]) & set(d[b]))
    xa = np.array([d[a][q][metric] for q in qs], float)
    xb = np.array([d[b][q][metric] for q in qs], float)
    m = ~(np.isnan(xa) | np.isnan(xb))
    return xa[m], xb[m]


def wilcoxon_report(xa, xb):
    diff = xa - xb
    nz = diff[diff != 0]
    if len(nz) < 5:
        return dict(n=len(xa), mean_a=float(np.mean(xa)), mean_b=float(np.mean(xb)),
                    median_diff=float(np.median(diff)), W=None, p=None, rbc=None)
    W, p = stats.wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
    # rank-biserial effect size
    r = stats.rankdata(np.abs(nz)); pos = r[nz > 0].sum(); neg = r[nz < 0].sum()
    rbc = float((pos - neg) / (pos + neg))
    return dict(n=int(len(xa)), mean_a=float(np.mean(xa)), mean_b=float(np.mean(xb)),
                median_diff=float(np.median(diff)), W=float(W), p=float(p), rbc=rbc)


def holm(pvals_dict):
    items = [(k, v) for k, v in pvals_dict.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items); out = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        adj = max(adj, prev); prev = adj
        out[k] = adj
    return out


def main():
    df = pd.read_csv(os.path.join(RESULTS, "scores_long.csv"))
    emb = {c: {int(r.qid): r._asdict() if hasattr(r, "_asdict") else dict(r)
               for _, r in g.iterrows()} for c, g in df.groupby("condition")}
    # rebuild dict-of-dicts for emb metrics
    emb = {}
    for c, g in df.groupby("condition"):
        emb[c] = {int(row["qid"]): {k: row[k] for k in METRICS_EMB} for _, row in g.iterrows()}
    judged = load_judged()

    stats_out = {"H1": {}, "H2": {}, "H3": {}, "descriptives": {}}

    # ---------- descriptives ----------
    for c in emb:
        rec = {}
        for mtr in METRICS_EMB:
            vals = [emb[c][q][mtr] for q in emb[c]]
            lo, hi = bootstrap_ci(vals)
            rec[mtr] = dict(mean=float(np.mean(vals)), ci=[lo, hi])
        for mtr in METRICS_JUDGE:
            vals = [judged[c][q][mtr] for q in judged[c]]
            lo, hi = bootstrap_ci(vals)
            rec[mtr] = dict(mean=float(np.nanmean(vals)), ci=[lo, hi])
        stats_out["descriptives"][c] = rec

    # ---------- H1: relevant vs direct, relevant vs random ----------
    pvals = {}
    for (a, b) in [("recombine_relevant", "direct"), ("recombine_relevant", "recombine_random")]:
        for mtr in METRICS_EMB:
            xa, xb = paired(emb, a, b, mtr)
            r = wilcoxon_report(xa, xb); key = f"{a}_vs_{b}::{mtr}"
            stats_out["H1"][key] = r; pvals[key] = r["p"]
        for mtr in METRICS_JUDGE:
            xa, xb = paired(judged, a, b, mtr)
            r = wilcoxon_report(xa, xb); key = f"{a}_vs_{b}::{mtr}"
            stats_out["H1"][key] = r; pvals[key] = r["p"]
    for k, adj in holm(pvals).items():
        stats_out["H1"][k]["p_holm"] = adj

    # ---------- H2: Near/Mid/Far trend ----------
    band_map = {"Near": "recombine_relevant", "Mid": "band_mid", "Far": "band_far"}
    band_x = {"Near": 0, "Mid": 1, "Far": 2}
    for mtr in METRICS_EMB + METRICS_JUDGE:
        src = emb if mtr in METRICS_EMB else judged
        qs = sorted(set(src["recombine_relevant"]) & set(src["band_mid"]) & set(src["band_far"]))
        xs, ys = [], []
        means = {}
        for bname, cond in band_map.items():
            vals = [src[cond][q][mtr] for q in qs]
            means[bname] = float(np.nanmean(vals))
            for q in qs:
                v = src[cond][q][mtr]
                if not np.isnan(v):
                    xs.append(band_x[bname]); ys.append(v)
        rho, p = stats.spearmanr(xs, ys)
        stats_out["H2"][mtr] = dict(means=means, spearman_rho=float(rho), p=float(p))

    # ---------- H3: distinctness ----------
    dv = {c: {r["qid"]: r["distinct_rate"]
              for r in load_json(os.path.join(RESULTS, "evaluations", f"diversity_{c}.json"))}
          for c in ["direct", "recombine_relevant"]}
    xa, xb = paired(dv, "recombine_relevant", "direct", None) if False else (None, None)
    qs = sorted(set(dv["recombine_relevant"]) & set(dv["direct"]))
    xa = np.array([dv["recombine_relevant"][q] for q in qs])
    xb = np.array([dv["direct"][q] for q in qs])
    stats_out["H3"]["recombine_relevant_vs_direct"] = wilcoxon_report(xa, xb)
    stats_out["H3"]["mean_direct"] = float(np.mean(xb))
    stats_out["H3"]["mean_recombine"] = float(np.mean(xa))

    with open(os.path.join(RESULTS, "stats.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    log.info("Saved stats.json")

    # ---------- summary table ----------
    rows = []
    for c in ["direct", "recombine_relevant", "recombine_random", "band_mid", "band_far"]:
        d = stats_out["descriptives"][c]
        rows.append({"condition": c,
                     "fidelity_specter": round(d["fidelity_specter"]["mean"], 3),
                     "fidelity_mpnet": round(d["fidelity_mpnet"]["mean"], 3),
                     "novelty_ctx": round(d["novelty_ctx"]["mean"], 3),
                     "j_novelty": round(d["j_novelty"]["mean"], 2),
                     "j_feasibility": round(d["j_feasibility"]["mean"], 2),
                     "j_relevance": round(d["j_relevance"]["mean"], 2)})
    sdf = pd.DataFrame(rows); sdf.to_csv(os.path.join(RESULTS, "summary_table.csv"), index=False)
    log.info("\n" + sdf.to_string(index=False))

    make_figures(stats_out, emb, judged, dv)
    log.info("Analysis complete.")


def make_figures(stats_out, emb, judged, dv):
    order = ["direct", "recombine_relevant", "recombine_random", "band_mid", "band_far"]
    colors = ["#444444", "#1f77b4", "#9ecae1", "#ff9e4a", "#d62728"]

    # Fig 1: judge metrics with CIs
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, mtr, title in zip(axes, METRICS_JUDGE, ["Novelty", "Feasibility", "Relevance"]):
        means = [stats_out["descriptives"][c][mtr]["mean"] for c in order]
        cis = [stats_out["descriptives"][c][mtr]["ci"] for c in order]
        err = [[m - lo for m, (lo, hi) in zip(means, cis)], [hi - m for m, (lo, hi) in zip(means, cis)]]
        ax.bar(range(len(order)), means, yerr=err, color=colors, capsize=4)
        ax.set_xticks(range(len(order))); ax.set_xticklabels([COND_LABEL[c] for c in order], fontsize=8)
        ax.set_title(f"Judge: {title} (1-10)"); ax.set_ylim(5.5, 8.0)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("LLM-as-judge quality by condition (mean ± 95% bootstrap CI)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig1_judge_quality.png"), dpi=130)
    plt.close(fig)

    # Fig 2: embedding fidelity & novelty
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, mtr, title in zip(axes, ["fidelity_mpnet", "novelty_ctx"],
                              ["Recombination fidelity to ground-truth\n(mpnet cosine)",
                               "Novelty vs problem context\n(1 - cosine)"]):
        means = [stats_out["descriptives"][c][mtr]["mean"] for c in order]
        cis = [stats_out["descriptives"][c][mtr]["ci"] for c in order]
        err = [[m - lo for m, (lo, hi) in zip(means, cis)], [hi - m for m, (lo, hi) in zip(means, cis)]]
        ax.bar(range(len(order)), means, yerr=err, color=colors, capsize=4)
        ax.set_xticks(range(len(order))); ax.set_xticklabels([COND_LABEL[c] for c in order], fontsize=8)
        ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig2_embedding_metrics.png"), dpi=130)
    plt.close(fig)

    # Fig 3: Near/Mid/Far tradeoff
    bands = ["Near", "Mid", "Far"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    nov = [stats_out["H2"]["novelty_ctx"]["means"][b] for b in bands]
    ax.plot(bands, nov, "o-", color="#d62728", label="Novelty vs context (emb)")
    ax.set_ylabel("Novelty vs context", color="#d62728"); ax.tick_params(axis='y', colors="#d62728")
    ax2 = ax.twinx()
    rel = [stats_out["H2"]["j_relevance"]["means"][b] for b in bands]
    fea = [stats_out["H2"]["j_feasibility"]["means"][b] for b in bands]
    ax2.plot(bands, rel, "s-", color="#1f77b4", label="Judge relevance")
    ax2.plot(bands, fea, "^-", color="#2ca02c", label="Judge feasibility")
    ax2.set_ylabel("Judge score (1-10)")
    ax.set_xlabel("Retrieved-atom distance band (cross-domain reach)")
    ax.set_title("Cross-domain reach: novelty rises, utility falls (Exp 2)")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig3_crossdomain_tradeoff.png"), dpi=130)
    plt.close(fig)

    # Fig 4: distinctness boxplot
    fig, ax = plt.subplots(figsize=(6, 4.4))
    qs = sorted(set(dv["recombine_relevant"]) & set(dv["direct"]))
    data = [[dv["direct"][q] for q in qs], [dv["recombine_relevant"][q] for q in qs]]
    bp = ax.boxplot(data, labels=["Direct", "Recombine\nRelevant"], patch_artist=True, showmeans=True)
    for patch, c in zip(bp["boxes"], ["#444444", "#1f77b4"]):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.set_ylabel("Distinct-idea rate (clusters / 8 samples)")
    ax.set_title("Idea distinctness under over-generation (Exp 3)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig4_distinctness.png"), dpi=130)
    plt.close(fig)
    log.info("Saved 4 figures.")


COND_LABEL = COND_LABEL
if __name__ == "__main__":
    main()
