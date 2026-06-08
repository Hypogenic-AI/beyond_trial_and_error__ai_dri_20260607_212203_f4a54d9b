# Beyond Trial and Error: AI-Driven Invention (Atomic Modelling)

Does giving a strong LLM the *existing atomic concepts* and asking it to **recombine** them make it a
better inventor than letting it generate freely ("trial and error")? We test this causally on a
ground-truth literature-based-discovery testbed (SciMON, 160 instances) with a real local
**Qwen2.5-32B-Instruct**, isolating the recombination effect with a random-atom control.

## Key findings
- **Recombination does NOT beat direct generation.** Injecting the relevant retrieved atoms
  *significantly reduced* fidelity to what real researchers invented (mpnet 0.206 vs 0.233,
  *p*₍Holm₎=0.043) and judged feasibility (6.30 vs 6.86/10, *p*₍Holm₎=3×10⁻⁸). → **H1 refuted.**
- **Mechanism = anchoring / design fixation.** The model copied a supplied atom 20% of the time
  (vs 1% baseline), narrowing its search toward retrieved-but-suboptimal concepts.
- **Cross-domain reach is a real but double-edged knob.** Near→Far atoms monotonically raise
  embedding-novelty (Spearman ρ=0.85) but lower fidelity/relevance — and the LLM judge does *not*
  perceive the extra novelty (it's off-topic drift). → **H2 supported, with a twist.**
- **Recombination *reduces* idea diversity.** Distinct-rate 0.129 vs 0.206 (*p*=6×10⁻⁷): the same
  atoms anchor every sample. → **H3 refuted (opposite direction).**
- **Takeaway:** the lever for systematizing invention is the *combination operator*, not the
  availability of ingredients. Naïve retrieve-and-recombine is worse than free generation.

### Experiment 4 — the operator *is* the lever (follow-up)
Acting on the study's own #1 next step, we built a **structured recombination operator** — *abstract each
atom to its transferable principle → recombine at the principle level with surface atoms hidden
(de-anchoring) → self-critique* — and re-ran the identical contrasts on a **second model**
(Qwen2.5-72B via OpenRouter, n=160) with a **different-family judge** (Gemini-2.5-flash).
- **Naïve failure replicates** (anchoring 15.6%, lower feasibility, no novelty gain) — not a 32B/self-judge artifact.
- **Structure eliminates anchoring** (echo 15.6%→0%, McNemar *p*=6×10⁻⁸) and is the **only** condition
  that makes the model *more* inventive: judged **novelty 6.62 vs 5.97** for Direct (rbc=+0.83,
  *p*₍Holm₎=4×10⁻¹²), proposals further from known atoms, **relevance preserved** (8.33 vs 8.28).
- **The price is feasibility** (6.96 vs 7.81, *p*₍Holm₎=4×10⁻¹⁵): an operator-level **novelty↔feasibility
  frontier**. → A *smarter operator* unlocks deliberate invention; the open problem is novelty that is
  *also* feasible.

See **[REPORT.md](REPORT.md)** for the full study, statistics, and figures.

## Reproduce
```bash
source .venv/bin/activate            # uv-managed env (see pyproject.toml / requirements.txt)
cd src
python data_prep.py --n 160          # build instances, atom KB (SPECTER), retrieval bands
python generate.py  --temp 0.7       # Exp1+Exp2 generations (loads Qwen2.5-32B locally)
python score.py                      # embedding fidelity/novelty metrics
python judge.py                      # blind LLM-as-judge (novelty/feasibility/relevance)
python diversity.py --n 60 --M 8     # Exp3 distinctness under over-generation
python analyze.py                    # Wilcoxon + bootstrap CIs + Holm + figures

# Experiment 4 (OpenRouter; needs OPENROUTER_KEY in env)
python exp4_generate.py --n 160      # direct / naive / STRUCTURED operator on Qwen2.5-72B
python exp4_score.py                 # embedding metrics + anchoring/echo rate
python exp4_judge.py                 # cross-family judge (Gemini-2.5-flash)
python exp4_analyze.py               # paired stats + McNemar + fig5
```
Seed 42 throughout. Hardware: 4× RTX A6000. Note: the OpenAI key was quota-exhausted and vLLM could
not run (no C/CUDA compiler for JIT kernels) — we use **HF Transformers + PyTorch SDPA** with the
**Qwen2.5-32B-Instruct** open weights (real model, not simulated). Versions in `results/config.json`.

## Structure
```
planning.md                 Phase 0/1 plan + Motivation & Novelty
REPORT.md                   Primary report (findings, stats, discussion, limitations)
src/
  common.py                 seeding, IO, SPECTER/mpnet embeddings
  data_prep.py              instances + 40k-atom KB + leakage-filtered Near/Mid/Far retrieval
  hf_engine.py              local Qwen2.5-32B inference (Transformers, batched, SDPA)
  llm_client.py             backend-agnostic chat_many() wrapper
  generate.py               5 conditions: direct / recombine_relevant / recombine_random / mid / far
  score.py                  embedding metrics -> results/scores_long.csv
  judge.py                  blind shuffled 1-10 rubric
  diversity.py              over-generation distinctness (Exp3)
  analyze.py                statistics + 4 figures
  openrouter_engine.py      concurrent OpenRouter chat backend (Exp4)
  exp4_generate.py          structured recombination operator (abstract→recombine→critique) + baselines
  exp4_score.py / exp4_judge.py / exp4_analyze.py   Exp4 scoring, cross-family judge, stats+fig5
results/                    instances, model_outputs/, evaluations/, stats.json, summary_table.csv, config.json
results/exp4/               Exp4 outputs, evaluations, stats.json, summary_table.csv, config.json
figures/                    fig1 judge quality · fig2 embedding metrics · fig3 cross-domain tradeoff · fig4 distinctness · fig5 Exp4 structured operator
datasets/ code/ papers/     pre-gathered resources (literature_review.md, resources.md)
```
