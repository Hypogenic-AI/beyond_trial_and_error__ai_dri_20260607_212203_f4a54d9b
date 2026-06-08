"""
Exp 4 analysis — does the STRUCTURED operator beat naive recombination and Direct?

Paired Wilcoxon (identical instances) with rank-biserial effect size, 95% bootstrap CIs, and
Holm-Bonferroni across the contrast family. Contrasts:
  structured vs direct      (the key test: does a smarter operator cross the baseline?)
  structured vs relevant    (does structure beat the naive operator?)
  relevant  vs direct       (replication of the prior negative finding on Qwen-72B)
Plus an anchoring/echo proportion test (McNemar) and a summary figure.

Outputs -> results/exp4/stats.json, results/exp4/summary_table.csv, figures/fig5_exp4_structured.png
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, FIGURES, get_logger, load_json
from analyze import bootstrap_ci, wilcoxon_report, holm, paired

log = get_logger("exp4_analyze")
EXP4 = os.path.join(RESULTS, "exp4")
CONDS = ["direct", "recombine_relevant", "recombine_structured"]
METRICS_EMB = ["fidelity_specter", "fidelity_mpnet", "novelty_ctx", "novelty_kb", "echo"]
METRICS_JUDGE = ["j_novelty", "j_feasibility", "j_relevance"]
LABEL = {"direct": "Direct\n(no atoms)", "recombine_relevant": "Recombine\nNaive",
         "recombine_structured": "Recombine\nStructured"}


def load_all():
    judged = {}
    for c in CONDS:
        recs = load_json(os.path.join(EXP4, "evaluations", f"judged_{c}.json"))
        judged[c] = {r["qid"]: r for r in recs}  # judged carries emb metrics + echo too
    return judged


def main():
    d = load_all()  # dict cond -> qid -> rec (has emb + judge + echo)
    out = {"descriptives": {}, "contrasts": {}, "echo": {}}

    for c in CONDS:
        rec = {}
        for mtr in METRICS_EMB + METRICS_JUDGE:
            vals = [d[c][q][mtr] for q in d[c] if not (isinstance(d[c][q][mtr], float) and np.isnan(d[c][q][mtr]))]
            lo, hi = bootstrap_ci(vals)
            rec[mtr] = dict(mean=float(np.nanmean(vals)), ci=[lo, hi])
        out["descriptives"][c] = rec

    contrasts = [("recombine_structured", "direct"),
                 ("recombine_structured", "recombine_relevant"),
                 ("recombine_relevant", "direct")]
    pvals = {}
    for a, b in contrasts:
        for mtr in METRICS_EMB + METRICS_JUDGE:
            xa, xb = paired(d, a, b, mtr)
            r = wilcoxon_report(xa, xb)
            key = f"{a}_vs_{b}::{mtr}"
            out["contrasts"][key] = r
            pvals[key] = r["p"]
    for k, adj in holm(pvals).items():
        out["contrasts"][k]["p_holm"] = adj

    # ---- anchoring / echo: McNemar paired test (structured vs relevant) ----
    qs = sorted(set(d["recombine_relevant"]) & set(d["recombine_structured"]))
    er = np.array([d["recombine_relevant"][q]["echo"] for q in qs])
    es = np.array([d["recombine_structured"][q]["echo"] for q in qs])
    b01 = int(np.sum((er == 0) & (es == 1)))  # relevant no-echo, structured echo
    b10 = int(np.sum((er == 1) & (es == 0)))  # relevant echo, structured no-echo
    # exact binomial McNemar
    nbd = b01 + b10
    p_mc = float(stats.binomtest(min(b01, b10), nbd, 0.5).pvalue) if nbd > 0 else 1.0
    out["echo"] = {"relevant_echo_rate": float(er.mean()), "structured_echo_rate": float(es.mean()),
                   "n_relevant_only": b10, "n_structured_only": b01, "mcnemar_p": p_mc}

    with open(os.path.join(EXP4, "stats.json"), "w") as f:
        json.dump(out, f, indent=2)
    log.info("Saved exp4/stats.json")

    # ---- summary table ----
    rows = []
    for c in CONDS:
        de = out["descriptives"][c]
        rows.append({"condition": c,
                     "fidelity_specter": round(de["fidelity_specter"]["mean"], 3),
                     "fidelity_mpnet": round(de["fidelity_mpnet"]["mean"], 3),
                     "novelty_ctx": round(de["novelty_ctx"]["mean"], 3),
                     "novelty_kb": round(de["novelty_kb"]["mean"], 3),
                     "echo_rate": round(de["echo"]["mean"], 3),
                     "j_novelty": round(de["j_novelty"]["mean"], 2),
                     "j_feasibility": round(de["j_feasibility"]["mean"], 2),
                     "j_relevance": round(de["j_relevance"]["mean"], 2)})
    sdf = pd.DataFrame(rows)
    sdf.to_csv(os.path.join(EXP4, "summary_table.csv"), index=False)
    log.info("\n" + sdf.to_string(index=False))

    # ---- figure ----
    make_figure(out)
    log.info("Exp4 analysis complete.")


def make_figure(out):
    colors = ["#444444", "#1f77b4", "#2ca02c"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    panels = [
        (["j_novelty", "j_feasibility", "j_relevance"], ["Novelty", "Feasibility", "Relevance"],
         "Cross-family judge (Gemini-2.5-flash), 1-10", (5.5, 8.6)),
    ]
    # Panel A: grouped judge bars
    ax = axes[0]
    mtrs = ["j_novelty", "j_feasibility", "j_relevance"]
    x = np.arange(len(mtrs)); w = 0.26
    for i, c in enumerate(CONDS):
        means = [out["descriptives"][c][m]["mean"] for m in mtrs]
        cis = [out["descriptives"][c][m]["ci"] for m in mtrs]
        err = [[m - lo for m, (lo, hi) in zip(means, cis)], [hi - m for m, (lo, hi) in zip(means, cis)]]
        ax.bar(x + (i - 1) * w, means, w, yerr=err, capsize=3, color=colors[i],
               label=LABEL[c].replace("\n", " "))
    ax.set_xticks(x); ax.set_xticklabels(["Novelty", "Feasibility", "Relevance"])
    ax.set_ylim(5.5, 8.8); ax.set_title("Cross-family judge (Gemini-2.5-flash)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # Panel B: fidelity + novelty_kb (embedding)
    ax = axes[1]
    mtrs = ["fidelity_mpnet", "novelty_kb"]
    titles = ["Fidelity to GT (mpnet)", "Novelty vs KB (1-cos)"]
    x = np.arange(len(mtrs))
    for i, c in enumerate(CONDS):
        means = [out["descriptives"][c][m]["mean"] for m in mtrs]
        cis = [out["descriptives"][c][m]["ci"] for m in mtrs]
        err = [[m - lo for m, (lo, hi) in zip(means, cis)], [hi - m for m, (lo, hi) in zip(means, cis)]]
        ax.bar(x + (i - 1) * w, means, w, yerr=err, capsize=3, color=colors[i])
    ax.set_xticks(x); ax.set_xticklabels(titles, fontsize=9)
    ax.set_title("Embedding metrics"); ax.grid(axis="y", alpha=0.3)

    # Panel C: anchoring/echo rate
    ax = axes[2]
    echo = [out["descriptives"][c]["echo"]["mean"] for c in CONDS]
    ax.bar(range(len(CONDS)), echo, color=colors)
    ax.set_xticks(range(len(CONDS))); ax.set_xticklabels([LABEL[c] for c in CONDS], fontsize=8)
    ax.set_ylabel("Echo rate (copied a supplied atom)")
    ax.set_title(f"Anchoring / design fixation\n(McNemar p={out['echo']['mcnemar_p']:.1e})")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Exp 4 — Structured recombination operator vs naive recombination vs Direct (Qwen-2.5-72B, n=160)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig5_exp4_structured.png"), dpi=130)
    plt.close(fig)
    log.info("Saved figures/fig5_exp4_structured.png")


if __name__ == "__main__":
    main()
