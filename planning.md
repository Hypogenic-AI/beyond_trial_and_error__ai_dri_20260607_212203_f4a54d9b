# Planning — Beyond Trial and Error: AI-Driven Invention (Atomic Modelling)

## Motivation & Novelty Assessment

### Why This Research Matters
The submitter's thesis is that **every invention is a novel recombination of elements that
already exist**, and that the missing ingredient has been *a smarter way to combine them* rather
than the elements themselves. If true, then an AI that explicitly represents existing knowledge as
**atomic building blocks** and **deliberately recombines** them should out-invent an AI that simply
generates from scratch (the computational analogue of "trial and error"). Confirming this turns
invention from blind search into a directed, systematizable process — the payoff the submitter
envisions (new materials, medicines, alloys). This study tests that claim head-on with real LLMs.

### Gap in Existing Work
From `literature_review.md`, every leading system (SciMON, ResearchAgent, Scideator, Lu et al.
2412.14141) follows the same pipeline — **Atomize → Retrieve cross-domain → Recombine → Score
novelty·utility → Iterate** — but four gaps remain:
1. **Distinct (not just plentiful) recombinations** — Si et al. found ~95% of 4,000 over-generated
   ideas were duplicates. Does explicit recombination actually increase *distinctness*?
2. **Cross-domain reach is the lever, and it's crude** — how *far* to reach for atoms to trade
   novelty against feasibility is unsolved.
3. **Novelty judging is unreliable** (RINoBench: LLM novelty scores diverge from humans).
4. The causal contribution of *relevant-atom recombination* vs. *undirected generation* is asserted
   but rarely isolated with a clean random-atom control on a ground-truth testbed.

### Our Novel Contribution
A **controlled causal test of the recombination hypothesis** on a ground-truth literature-based-
discovery testbed (SciMON), using real local LLMs. We isolate the effect of *atomic recombination*
with three matched conditions — **Direct (trial-and-error)**, **Recombine-Relevant**,
**Recombine-Random** — measuring not only quality but **recombination fidelity to what real
researchers actually invented** and **idea distinctness**. We then sweep **cross-domain retrieval
distance (Near/Mid/Far)** to chart the novelty–feasibility tradeoff (gap #2), and report where
LLM-as-judge novelty is trustworthy (gap #3).

### Experiment Justification
- **Exp 1 — Causal isolation (Direct vs Recombine-Relevant vs Recombine-Random):** Necessary to
  prove the hypothesis *causally*: that recombining *relevant existing atoms* — not merely producing
  more text — drives better invention. The random-atom arm is the control that rules out a priming
  confound (mirrors ResearchAgent's random-entity ablation).
- **Exp 2 — Cross-domain reach sweep (Near/Mid/Far atoms):** Necessary to test the submitter's
  implicit claim that the *right* combination matters: it characterizes how retrieval distance
  trades novelty for feasibility/fidelity — the operational "how far to reach" knob (gap #2).
- **Exp 3 — Distinctness under over-generation:** Necessary to test whether recombination escapes
  the duplication collapse Si et al. observed — i.e., produces genuinely *distinct* inventions
  (gap #1).

---

## Research Question
**Does explicitly representing existing knowledge as atomic concepts and *deliberately recombining*
them let an LLM invent better — more faithful to real innovations, more novel, and more distinct —
than undirected ("trial-and-error") generation? And how does the semantic distance of the recombined
atoms govern the novelty–feasibility tradeoff?**

## Background and Motivation
See Motivation & Novelty Assessment above. The hypothesis operationalizes "invention = recombination
of existing atoms." SciMON's literature-based-discovery data gives a rare **ground truth**: each
instance is a real `(seed concept, relation, target concept)` link drawn from a published paper,
where the *target concept* is the element researchers actually combined with the seed to produce an
innovation. This lets us measure whether AI recombination *recovers what real inventors did*.

## Hypothesis Decomposition
- **H1 (causal recombination effect).** Recombine-Relevant > Direct on recombination fidelity and
  judged quality; Recombine-Relevant > Recombine-Random (relevant atoms, not mere extra text, drive
  the gain). *Independent var:* retrieval condition. *Dependent:* fidelity, novelty, judged quality.
- **H2 (cross-domain tradeoff).** As retrieved-atom distance increases Near→Far, novelty rises while
  feasibility and fidelity fall (a monotone tradeoff).
- **H3 (distinctness).** Under over-generation, Recombine yields a higher distinct-idea rate than
  Direct (escapes duplication collapse).

## Proposed Methodology

### Approach
Instantiate the canonical pipeline literally and ablate it. Build a **knowledge base of atoms** from
SciMON train triples (concepts + the relations/sentences they appear in). For each held-out test
instance, retrieve atoms with a sentence embedding model, give them to the LLM under each condition,
and ask it to propose the target concept/idea. Score against ground truth + novelty + distinctness +
an LLM judge. All inference is **local open-weights LLMs via vLLM** (the provided OpenAI key is
quota-exhausted; local models are explicitly sanctioned by the domain guidance and improve
reproducibility).

### Experimental Steps
1. **Data prep.** Sample N≈150 test instances (filter to well-formed `forward`/`used for`-style
   links with non-trivial context). Build the atom KB from train triples; embed all atoms.
2. **Retrieval.** For each instance, embed the background context; retrieve top-K relevant atoms
   (excluding the ground-truth target and its near-duplicates to prevent answer leakage). For Exp 2,
   bucket retrieved atoms into Near/Mid/Far similarity bands.
3. **Generation (real LLM).** Run Direct / Recombine-Relevant / Recombine-Random prompts
   (Exp 1), and Near/Mid/Far (Exp 2). Over-generate M=8 samples for a subset (Exp 3).
4. **Scoring.** Embed proposals; compute fidelity (cosine to target), novelty (distance to context
   & nearest KB atom), distinctness (unique-cluster rate). LLM-as-judge rubric (novelty/feasibility/
   relevance, 1–10) using a *different* model family to reduce self-preference.
5. **Statistics & figures.** Paired Wilcoxon, bootstrap CIs, effect sizes, Holm correction; plots.

### Baselines
- **Direct generation** (no atoms) — the "trial-and-error" reference, the universal baseline in the
  literature.
- **Recombine-Random** — random-atom control isolating the *relevance* of atoms (à la ResearchAgent).
- Ground-truth target concept — the human-inventor reference for fidelity.

### Evaluation Metrics
- **Recombination fidelity:** cosine similarity (SPECTER + all-mpnet) of proposal to ground-truth
  target; relaxed hit-rate at a calibrated threshold. *Why:* directly measures "did AI recover the
  real invention."
- **Novelty:** embedding distance of proposal to the background context and to nearest KB atom.
  *Why:* the field's standard proxy for novelty.
- **Distinctness/duplication rate:** 1 − (duplicate clusters / samples) under over-generation.
  *Why:* the Si-et-al. failure mode.
- **Judged quality:** LLM-as-judge novelty/feasibility/relevance (1–10). *Why:* utility proxy;
  caveated per RINoBench.

### Statistical Analysis Plan
Paired comparisons on identical instances. **Wilcoxon signed-rank** (similarity dists are non-normal)
for fidelity/novelty/quality between conditions; **rank-biserial correlation** and **Cohen's d** for
effect size; **95% bootstrap CIs** (10k resamples). **Holm–Bonferroni** across the family of
comparisons. Significance α=0.05. For distinctness, two-proportion test. Trend test (Spearman) for
the Near→Far sweep.

## Expected Outcomes
- Support H1 if Recombine-Relevant beats both Direct and Recombine-Random on fidelity/quality with
  meaningful effect size. Refute if Direct ≈ Recombine or Random ≈ Relevant.
- Support H2 if novelty rises and feasibility/fidelity fall monotonically Near→Far.
- Support H3 if distinct-rate(Recombine) > distinct-rate(Direct).

## Timeline and Milestones
1. Env + data prep + KB embeddings (30 min) · 2. vLLM server up + smoke test (20 min) ·
3. Exp 1 generations + scoring (45 min) · 4. Exp 2 + Exp 3 (40 min) · 5. Analysis + figures (30 min) ·
6. REPORT.md + README.md (30 min). ~20% buffer for debugging.

## Potential Challenges
- **Data contamination:** Qwen2.5/Llama may have seen SciMON papers. *Mitigation:* the design is
  *relative* (all conditions equally exposed, so contamination cancels in the contrasts); novelty/
  distinctness don't use ground truth; acknowledged as a validity threat.
- **Answer leakage via retrieval:** exclude ground-truth target + near-duplicates from atoms.
- **LLM-judge unreliability:** use a different model family as judge, report it as a proxy, lean on
  embedding metrics for the primary claims.
- **vLLM/GPU issues:** fallback to a smaller model (Qwen2.5-7B/14B) if 32B won't fit/serve.

## Success Criteria
A complete, reproducible pipeline producing (a) a clear, statistically-tested answer to H1–H3 with
effect sizes and CIs, (b) figures, (c) honest limitations — regardless of whether the hypothesis is
confirmed. Negative/mixed results are reported faithfully.

---

## Addendum — Experiment 4 (deviation from original plan)
Exps 1–3 (above) refuted naïve recombination and diagnosed **anchoring** as the cause, with the explicit
top‑priority next step: *test whether the structured machinery of leading systems crosses the Direct
baseline*. We therefore added **Exp 4 (H4)**, not in the original plan:

- **H4:** A *structured* recombination operator (multi‑level **abstract** → principle‑level **recombine**
  with surface atoms hidden → **self‑critique**) beats both the naïve operator and Direct on judged
  quality, and de‑anchors the model.
- **Design:** identical paired contrasts (Direct / Naïve / Structured) on the **same 160 instances and
  retrieval**, but on a **second model** (Qwen2.5‑72B via OpenRouter — the local 32B weights were no
  longer cached and the overlay disk was full) and a **different‑family judge** (Gemini‑2.5‑flash) —
  which also serves as a cross‑model/cross‑judge robustness check of Exps 1–3.
- **Why this deviation:** it directly answers the study's own headline open question and converts a
  purely negative result into a constructive, actionable one. Outputs in `results/exp4/`; code in
  `src/exp4_*.py` and `src/openrouter_engine.py`.
