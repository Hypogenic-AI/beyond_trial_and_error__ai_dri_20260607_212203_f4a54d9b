# Beyond Trial and Error: AI-Driven Invention (Atomic Modelling)
### A controlled test of the *recombination* hypothesis with real LLMs (Qwen2.5‑32B & ‑72B)
*Exps 1–3: is the naïve operator enough? Exp 4: is a structured operator the real lever?*

**Author:** Automated research session · **Date:** 2026-06-07
**Code:** `src/` · **Results:** `results/` · **Figures:** `figures/`

---

## 1. Executive Summary

The submitter's thesis is that **every invention is a novel recombination of elements that already
exist**, and that what has been missing is *a smarter way to combine them*. We operationalized this
literally: represent existing scientific knowledge as **atomic concepts**, retrieve them, and ask a
strong real LLM (Qwen2.5‑32B‑Instruct) to **recombine** them into the missing element of a real
innovation — then compare against the same model generating **directly** (the "trial‑and‑error"
baseline) on a ground‑truth literature‑based‑discovery testbed (SciMON, 160 instances).

**Key finding (one sentence):** Naively handing a capable LLM the relevant existing "atoms" and asking
it to recombine them **did not** make it a better inventor — it **significantly reduced** fidelity to
what real researchers actually invented (mpnet cosine 0.206 vs 0.233, *p*₍Holm₎=0.043), reduced judged
feasibility (6.30 vs 6.86 / 10, *p*₍Holm₎=3×10⁻⁸), and **collapsed idea diversity** (distinct‑rate
0.129 vs 0.206, *p*=6×10⁻⁷), because the retrieved atoms **anchor** the model (design fixation: it
copied a supplied atom 20% of the time vs 1% at baseline).

**Practical implication:** The raw ingredients being available is *not* sufficient, and the naïve
"smarter way to combine" — concatenating retrieved atoms into the prompt — is actually *worse* than
free generation for a strong modern LLM. Cross‑domain reach is a genuine **novelty knob** (distant
atoms monotonically raise embedding‑novelty, ρ=0.85) but the extra "novelty" is largely off‑topic
drift that human‑proxy judges do not credit and that lowers utility. Systematizing invention will
require the *structured* machinery of the leading systems (multi‑level generalization, explicit
novelty‑optimization loops), not mere retrieval‑and‑recombine.

**Follow‑up finding (Experiment 4 — the operator *is* the lever).** Acting on the study's own #1 next
step, we built a **structured recombination operator** — *abstract each retrieved atom to its
transferable principle → recombine at the principle level with the surface atoms hidden (de‑anchoring) →
self‑critique and revise* — and re‑ran the identical Direct / Naïve / Structured contrasts on a
**second, larger model** (Qwen2.5‑72B via OpenRouter, n=160) with a **different‑family judge**
(Gemini‑2.5‑flash, addressing the judge‑bias caveat). Results sharpen the thesis: (1) the naïve‑operator
failure **replicates** on the new model (anchoring 15.6%, lower feasibility, no novelty gain); (2) the
structured operator **completely eliminates anchoring** (echo 15.6%→0%, McNemar *p*=6×10⁻⁸) and is the
**only** condition that makes the model genuinely *more* inventive — judged novelty **6.62 vs 5.97**
for Direct (rbc=+0.83, *p*₍Holm₎=4×10⁻¹²) and proposals further from all known atoms — **while
preserving relevance** (8.32 vs 8.28, n.s.) and closing the fidelity gap to non‑significance; but (3)
the new novelty is **bought with feasibility** (6.96 vs 7.81, rbc=−0.89, *p*₍Holm₎=4×10⁻¹⁵). So the
submitter is right that a *smarter combination operator* unlocks deliberate, reliable inventiveness — but
the operator **moves the model along a novelty↔feasibility frontier rather than dominating it**, and the
remaining open problem is generating novelty that is *also* feasible. See §4 (Exp 4) and
`figures/fig5_exp4_structured.png`.

---

## 2. Research Question & Motivation

> *"Every new invention is really just the right combination of elements that already exist… why can't
> we systematize that process?"*

**Research question.** Does explicitly representing knowledge as atomic concepts and *deliberately
recombining* them let an LLM invent better — more faithful to real innovations, more novel, more
distinct — than undirected generation? And how does the **semantic distance** of the recombined atoms
govern the novelty–feasibility tradeoff?

**Why it matters.** If "invention = recombination of existing atoms" and an LLM can do this
deliberately, invention becomes a directed, systematizable search rather than blind trial‑and‑error —
the payoff the submitter envisions (materials, medicines, alloys). The literature
(`literature_review.md`) shows every leading system follows the pipeline **Atomize → Retrieve
cross‑domain → Recombine → Score novelty·utility → Iterate**, yet four gaps remain: (1) over‑generation
collapses to ~5% unique ideas (Si et al. 2024); (2) *how far* to reach for atoms is unsolved; (3) LLM
novelty judging is unreliable (RINoBench); (4) the *causal* contribution of relevant‑atom recombination
vs. free generation is asserted but rarely isolated with a random‑atom control on a ground‑truth
testbed. We target gap (4) head‑on and touch (1)–(3).

**Hypotheses.**
- **H1 (causal recombination effect):** Recombine‑Relevant > Direct, and > Recombine‑Random, on
  fidelity and judged quality.
- **H2 (cross‑domain tradeoff):** Near→Far retrieval raises novelty, lowers feasibility/fidelity.
- **H3 (distinctness):** Recombination yields more *distinct* ideas than Direct under over‑generation.

---

## 3. Experimental Setup

**Testbed (ground truth).** SciMON literature‑based‑discovery dataset: each record is a real
`(seed concept, "used for", target concept)` link mined from a published paper. We use the
`forward=False` subset ("*X* is done by using ___"), so the task is *"to achieve the goal given this
problem, propose the existing building block to combine in"* — and the **target concept is what real
researchers actually invented**. We sampled **N = 160** instances (seed 42), filtered to non‑trivial
problem contexts (≥12 words) and concept‑sized targets (≤8 words).

**Atom knowledge base.** 40,000 unique concept phrases (entities + outputs) mined from the SciMON
**train** split = the pool of "existing atoms." Embedded with **SPECTER** (scientific sentence
embeddings).

**Retrieval.** For each instance the problem+goal is embedded; atoms are ranked by cosine. We **filter
leakage** (drop the ground‑truth target and any atom with cosine > 0.88 to it, plus substring matches),
then form three **distance bands** from the full ranked list: **Near** (top), **Mid** (50th pct),
**Far** (90th pct). Mean band similarity: Near 0.86, Mid 0.68, Far 0.61 (well separated).

**Models (real, local).** Generator and judge are **Qwen2.5‑32B‑Instruct** (bf16, HuggingFace
Transformers + PyTorch SDPA attention, 4× RTX A6000). *Note:* the provided OpenAI key was
quota‑exhausted and vLLM could not run (no C/CUDA compiler in the environment for Triton/FlashInfer
JIT), so we used local open‑weights inference — explicitly sanctioned by the domain guidance and more
reproducible. All outputs are **real model generations**, not simulations.

**Conditions.** Each produces an "invention" = `NAME: <concept phrase>` + `WHY: <one sentence>`:
| Condition | Atoms shown | Role |
|---|---|---|
| **Direct** | none | trial‑and‑error baseline |
| **Recombine‑Relevant** | 6 Near atoms | the hypothesis |
| **Recombine‑Random** | 6 random KB atoms | control for "more text"/priming |
| **Band‑Mid / Band‑Far** | 6 Mid / Far atoms | cross‑domain reach (Exp 2; Near = Relevant) |

Generation temperature 0.7, max 180 tokens; **Exp 3** over‑generates **M = 8** samples at
temperature 1.0 on a 60‑instance subset for Direct vs Recombine‑Relevant.

**Metrics.**
- **Recombination fidelity:** cosine(proposal, ground‑truth target) with SPECTER *and* all‑mpnet
  (robustness) — *did the AI recover the real invention?*
- **Novelty:** 1 − cosine(proposal, problem context); 1 − max cosine(proposal, KB).
- **Judged quality:** a **blind, shuffled** LLM‑judge rates Novelty / Feasibility / Relevance (1–10).
- **Distinctness:** #embedding‑clusters / 8 samples (agglomerative, cos ≥ 0.8 = same idea).

**Statistics.** Paired **Wilcoxon signed‑rank** on identical instances; **rank‑biserial correlation**
(rbc) effect size; **95% bootstrap CIs** (10k resamples); **Holm–Bonferroni** across the H1 family;
**Spearman** trend for bands. α = 0.05.

**Cost/compute.** ~2,560 generations + 800 judgments, ≈ 20 min wall‑clock on the A6000s; \$0 API.

---

## 4. Results

### Summary table (means; best per column in **bold**)

| Condition | Fidelity SPECTER | Fidelity mpnet | Novelty vs ctx | Judge Novelty | Judge Feasibility | Judge Relevance |
|---|---|---|---|---|---|---|
| **Direct** | **0.777** | **0.233** | 0.284 | **6.67** | **6.86** | **7.56** |
| Recombine‑Relevant | 0.763 | 0.206 | 0.162 | 6.53 | 6.30 | 7.39 |
| Recombine‑Random | 0.770 | 0.181 | 0.317 | 6.60 | 6.14 | 7.02 |
| Band‑Mid | 0.769 | 0.171 | 0.324 | 6.66 | 6.19 | 7.08 |
| Band‑Far | 0.741 | 0.155 | 0.390 | 6.66 | 6.16 | 6.95 |

`results/summary_table.csv` · figures in `figures/`.

### H1 — Does relevant‑atom recombination beat direct generation? **No.**
Paired Recombine‑Relevant **vs Direct** (n=160, Holm‑corrected):

| Metric | Relevant | Direct | rbc | *p*₍Holm₎ | Verdict |
|---|---|---|---|---|---|
| Fidelity (mpnet) | 0.206 | 0.233 | −0.26 | **0.043** | Recombine **worse** |
| Fidelity (SPECTER) | 0.763 | 0.777 | −0.24 | 0.074 | trend worse |
| Judge Feasibility | 6.30 | 6.86 | −0.68 | **3×10⁻⁸** | Recombine **worse** |
| Judge Relevance | 7.39 | 7.56 | −0.21 | 0.34 | n.s. |
| Judge Novelty | 6.53 | 6.67 | −0.27 | 0.24 | n.s. |
| Novelty vs ctx | 0.162 | 0.284 | −0.99 | 3×10⁻²⁶ | Recombine far **more grounded / less novel** |

Recombine‑**Relevant vs Random**: the only significant *advantage* of relevant over random atoms is
**Judge Relevance** (7.39 vs 7.02, rbc=0.40, *p*₍Holm₎=0.005) — i.e. *within* the recombination regime,
relevant atoms beat random ones, as expected — but **neither beats Direct**.

→ **H1 is refuted.** See `figures/fig1_judge_quality.png`, `figures/fig2_embedding_metrics.png`.

### Mechanism — retrieval **anchoring** (design fixation)
Recombine‑Relevant's proposal **literally contained one of the 6 supplied atoms in 20% of cases**, vs
**1%** for Direct (matched against the same, unshown atoms). The supplied atoms pull the model toward
retrieved‑but‑suboptimal concepts. Example (qid 5, goal "debias prompts", true target "beam search
method"): supplied atoms were about question well‑formedness; **Recombine** echoed *"Natural Question
and Response Generation"* (an off‑target supplied atom) while **Direct** proposed *"Counterfactual Data
Augmentation"* — an actually relevant debiasing method.

### H2 — Cross‑domain reach: a real novelty↔utility tradeoff. **Supported (with a twist).**
Near→Mid→Far (Spearman over n=160×3):

| Metric | Near | Mid | Far | ρ | *p* |
|---|---|---|---|---|---|
| Novelty vs ctx (embedding) | 0.162 | 0.324 | 0.390 | **+0.85** | 10⁻¹³² |
| Fidelity (mpnet) | 0.206 | 0.171 | 0.155 | −0.14 | 0.002 |
| Judge Relevance | 7.39 | 7.08 | 6.95 | −0.20 | 10⁻⁵ |
| **Judge Novelty** | 6.53 | 6.66 | 6.66 | +0.08 | 0.08 (n.s.) |

Distant atoms **monotonically raise embedding‑novelty and lower utility** (fidelity, relevance) — the
classic tradeoff. **The twist:** the LLM **judge does not perceive** the embedding‑novelty increase
(flat, n.s.). The "novelty" of reaching far is largely **off‑topic drift**, not useful novelty — a
concrete instance of RINoBench's warning that embedding/LLM novelty signals diverge.
See `figures/fig3_crossdomain_tradeoff.png`.

### H3 — Distinctness under over‑generation. **Refuted (opposite direction).**
Distinct‑idea rate (clusters / 8 samples), paired n=60: **Direct 0.206 vs Recombine‑Relevant 0.129**
(rbc=−0.95, *p*=6×10⁻⁷). Both are low (heavy duplication, echoing Si et al.'s ~5%‑unique finding), but
recombination is **worse**: the same 6 atoms anchor all 8 samples to the same handful of concepts.
See `figures/fig4_distinctness.png`.

### Experiment 4 — Is the *operator* the lever? A structured recombination operator. **Yes — with a price.**

Exps 1–3 tested the *naïve* operator and diagnosed **anchoring** as the failure mechanism. The clear
follow‑up (our own #1 next step) is to test whether the *structured* machinery the leading systems add
crosses the Direct baseline. We implemented a 3‑step **structured recombination operator** and re‑ran the
**identical contrasts** on a **different model** (Qwen2.5‑72B‑Instruct via OpenRouter) with a
**different‑family judge** (Gemini‑2.5‑flash) — so this is also a cross‑model / cross‑judge robustness
check of Exps 1–3, on the same 160 instances and the same retrieved atoms.

**The structured operator** (`src/exp4_generate.py`):
1. **Abstract** — map each of the 6 retrieved *near* atoms to its underlying *transferable principle/
   function* (multi‑level generalization, L1→higher; à la Lu et al. 2412.14141).
2. **Recombine** — synthesize a building block by combining ≥2 principles (or analogical transfer),
   **with the surface atom strings hidden** — the key de‑anchoring move.
3. **Critique & revise** — a self‑review pass that checks feasibility and explicitly rejects mere
   echoes/renames of a single element.

**Conditions:** `Direct`, `Recombine‑Naïve` (= the Exp‑1 relevant operator, replicated on this model),
`Recombine‑Structured`. Temperature 0.7, n=160, paired Wilcoxon + Holm.

#### Summary table (means; best per row in **bold**)
| Metric | Direct | Recombine‑Naïve | Recombine‑**Structured** |
|---|---|---|---|
| Judge **Novelty** (1–10) | 5.97 | 5.89 | **6.62** |
| Judge **Feasibility** | **7.81** | 7.57 | 6.96 |
| Judge **Relevance** | 8.28 | 8.12 | **8.33** |
| Fidelity to GT (mpnet) | **0.264** | 0.237 | 0.247 |
| Novelty vs KB (1−cos) | 0.041 | 0.023 | **0.066** |
| **Anchoring / echo rate** | 0.00 | 0.156 | **0.00** |

`results/exp4/summary_table.csv` · `results/exp4/stats.json` · `figures/fig5_exp4_structured.png`.

#### Finding 1 — the naïve‑operator failure **replicates** on a second model & judge.
Naïve vs Direct (Holm‑corrected): feasibility **worse** (7.57 vs 7.81, rbc=−0.49, *p*₍Holm₎=2.6×10⁻³),
no novelty gain (5.89 vs 5.97, n.s.), lower context/KB novelty, and **anchoring 15.6%** (vs 0% for
Direct, *p*₍Holm₎=8×10⁻⁶). The central negative result of Exps 1–3 is **not an artifact** of the 32B
model or the same‑family judge.

#### Finding 2 — structure **eliminates anchoring** (the diagnosed cause).
Echo rate **15.6% → 0%**. McNemar on the paired echo flags: **25 instances** flipped naïve‑echo →
structured‑no‑echo, **0** flipped the other way (*p*=6.0×10⁻⁸). Hiding surface atoms and abstracting to
principles works exactly as designed. *Example* (qid 133, goal "unify chit‑chat & task‑oriented
dialogue"): Naïve copied the supplied atom **"Transferable Dialogue State Generator (TRADE)"**;
Structured produced **"Dual‑Intent Dialogue Engine"**. (qid 24, "intrinsic bias"): Naïve →
*"Semantic Role Labeling of Implicit Arguments"* (an off‑target atom); Structured →
*"Prejudice‑Aware Argument Decomposition"*.

#### Finding 3 — structure is the **only** operator that makes the model *more inventive*.
Structured **vs Direct** (Holm‑corrected):
| Metric | Structured | Direct | rbc | *p*₍Holm₎ | Verdict |
|---|---|---|---|---|---|
| Judge **Novelty** | 6.62 | 5.97 | **+0.83** | **4×10⁻¹²** | Structured **more novel** |
| Novelty vs KB | 0.066 | 0.041 | **+0.63** | **6×10⁻¹¹** | further from known atoms |
| Judge **Relevance** | 8.33 | 8.28 | +0.12 | 1.0 (n.s.) | **preserved** |
| Fidelity (mpnet) | 0.247 | 0.264 | −0.08 | 1.0 (n.s.) | gap **no longer sig.** |
| Judge **Feasibility** | 6.96 | 7.81 | **−0.89** | **4×10⁻¹⁵** | Structured **less feasible** |

So the structured operator achieves precisely what the submitter's thesis predicts a "smarter way to
combine" should — it **deliberately and reliably raises inventiveness** (judged novelty up a large
effect, proposals genuinely further from existing knowledge, fully de‑anchored) **without sacrificing
on‑topic relevance**, and it erases the fidelity penalty the naïve operator incurred. Structured also
**beats Naïve** on novelty (6.62 vs 5.89, *p*₍Holm₎=3×10⁻¹³), relevance (8.33 vs 8.12, *p*₍Holm₎=0.015)
and KB‑novelty, confirming the gain is from *structure*, not from atoms per se.

#### Finding 4 — the price is **feasibility**: an operator‑level novelty↔feasibility frontier.
The one thing structure does **not** buy is feasibility (6.96 vs 7.81 Direct; vs 7.57 Naïve) — the same
novelty↔utility tradeoff Exp 2 found *across retrieval distance* reappears *across operator
sophistication*. The deliberate inventiveness is real but lands further out on the frontier, where ideas
are more original but harder to execute. This is the crisp, actionable form of the open problem.

---

## 5. Analysis & Discussion

**Interpretation w.r.t. the hypothesis.** The submitter is right that inventions are recombinations of
existing elements — but our results sharpen *what "a smarter way to combine" must mean*. For a strong
modern LLM, the **naïve** smarter‑way (retrieve relevant atoms, inject into the prompt, ask to
recombine) is **not** smarter: it (a) reduces fidelity to what real inventors did, (b) reduces
feasibility, and (c) reduces idea diversity, all via **anchoring/design‑fixation**. The model's own
parametric knowledge already encodes the "atoms"; spoon‑feeding a *subset* of them narrows its search
rather than widening it.

**Why prior systems still report gains — and Exp 4 confirms it directly.** SciMON, ResearchAgent and Lu
et al. (2412.14141) add machinery our naïve operator omits: **multi‑level generalization** (abstract
atoms to principles before recombining), **explicit novelty‑optimization loops**, **structured
decompose‑then‑compose**, and **reviewing agents**. Exp 4 implements a minimal version of exactly this
machinery and shows it **changes the outcome**: the *operator* matters more than the *ingredients*. The
naïve operator narrows the model (anchoring, lower feasibility, no novelty); the structured operator —
abstract → principle‑recombine → critique — is the **only** condition that lifts judged novelty above
free generation and de‑anchors completely. This is positive evidence that prior systems' gains come from
their *structure*, not from retrieval‑and‑recombine, and it vindicates the submitter's core intuition at
the level that actually matters: a genuinely *smarter combination operator* does unlock deliberate
invention. The catch (Exp 4, Finding 4) is that, untuned, that inventiveness arrives as **novelty traded
for feasibility** — so "systematizing invention" reduces to an *optimization on the novelty↔feasibility
frontier*, which is a far more tractable and well‑posed problem than blind trial‑and‑error.

**The novelty knob is real but double‑edged.** Cross‑domain reach is the field's main lever (Scideator's
Near/Far retrieval; the L1–L4 ladder). We confirm it monotonically moves embedding‑novelty (ρ=0.85),
but uncontrolled reach buys novelty that is *off‑topic*, not *useful* — utility falls and human‑proxy
judges don't credit it. A systematized inventor needs to optimize *useful* novelty, which requires a
novelty metric that tracks human judgment (an open problem, gap #3).

**Error analysis.** Direct failures: occasionally over‑elaborate names ("Hierarchical Symbolic
Execution Engine") that are impressive but unfaithful. Recombine failures: (i) verbatim atom‑copying
when no supplied atom fits (20% anchoring); (ii) when *all* 6 atoms are off‑topic (Far band), proposals
drift off‑problem. Both conditions share the dataset's hard ceiling: the true target is a specific
paper‑level innovation, so absolute fidelity is modest for everyone.

**Surprises.** (1) The random‑atom control was *not* much worse than relevant on most metrics — the
damage comes from injecting atoms *at all*, not just irrelevant ones. (2) Recombination's outputs are
*far more grounded* (novelty‑vs‑context 0.16 vs 0.28) — it makes the model conservative, the opposite
of the "creative recombination" intuition.

---

## 6. Limitations

- **Naïve operator → now partly addressed (Exp 4).** Exps 1–3 tested only the *simplest* operator
  (retrieve‑and‑prompt). Exp 4 implements a structured operator (abstract → principle‑recombine →
  critique) and shows it materially changes the result (de‑anchors, raises novelty). It is still a
  *minimal* version of the leading pipelines — no iterative novelty‑optimization loop, no multi‑agent
  review, a single round of critique. A full‑scale structured pipeline (and tuning the
  novelty↔feasibility tradeoff it exposes) remains the clearest next step.
- **Two models, two judge families — but still narrow.** Findings now replicate across Qwen2.5‑32B
  (local) and Qwen2.5‑72B (OpenRouter), and across a same‑family judge and a different‑family judge
  (Gemini‑2.5‑flash). Both generators are Qwen, however; a non‑Qwen generator (e.g. GPT‑4.1, Llama‑3.x)
  would further test external validity.
- **OpenRouter determinism.** Exp 4 generations are real model outputs but OpenRouter providers do not
  guarantee bit‑identical decoding under a fixed seed; all *analysis* over the saved outputs is fully
  deterministic, and the effect sizes are large (rbc 0.6–0.9) and unlikely to be sampling noise.
- **Leakage filter biases fidelity downward for recombination.** We deliberately exclude the true
  target from retrieved atoms (otherwise the task is trivial retrieval, not invention). This is the
  realistic invention setting — the answer isn't pre‑supplied — but it means recombination is anchored
  to *near‑but‑not‑the‑answer* atoms, which is exactly the mechanism of interest, not an artifact to be
  "fixed."
- **Contamination.** Qwen2.5 (2024) may have seen these (mostly pre‑2023) ACL papers; Direct may
  partly *recall* targets. The design is **relative** (all conditions equally exposed), so contamination
  largely cancels in the contrasts; novelty/distinctness use no ground truth.
- **Judge = generator family → addressed in Exp 4.** In Exps 1–3 judge and generator were the same
  family (self‑preference is symmetric across conditions, so it cancels in contrasts). Exp 4 uses a
  **different‑family** judge (Gemini‑2.5‑flash rating Qwen generations) and reproduces the qualitative
  pattern, so the conclusions are not an artifact of self‑judging. We still lean on embedding metrics
  for the primary fidelity/novelty claims.
- **Single model family / one dataset / short‑phrase embeddings** (SPECTER compresses to 0.7–0.8, hence
  we add mpnet). Cross‑model and cross‑dataset replication is future work.

---

## 7. Conclusions & Next Steps

**Answer to the research question.** On a ground‑truth literature‑based‑discovery testbed, **the
*ingredients* are not the lever — the *combination operator* is.** Naïve atomic recombination
(retrieve‑and‑prompt) does **not** beat undirected generation; it is significantly worse on feasibility
and idea diversity and anchors the model to supplied atoms (replicated across two models and two judge
families). But a **structured** operator — abstract atoms to transferable principles, recombine at the
principle level with surface forms hidden, then self‑critique — **completely de‑anchors the model and is
the only condition that makes it genuinely more inventive** (judged novelty 6.62 vs 5.97, large effect;
proposals further from all known atoms) **while preserving relevance**. The submitter's thesis — that a
*smarter way to combine* existing elements unlocks invention — is therefore **vindicated at the operator
level**, with one crucial correction: the gain comes as **novelty traded for feasibility**, so the
operator moves the model along a novelty↔feasibility frontier rather than strictly dominating Direct.

**So can we systematize invention?** Plausibly yes — invention becomes a *directed optimization* (push
novelty up reliably and deliberately, via a structured operator) rather than blind trial‑and‑error. The
remaining, well‑posed core problem is generating novelty that is **also feasible** — i.e. optimizing on
the frontier the structured operator exposes, with a feasibility/utility signal in the loop.

**Recommended follow‑ups.** (1) Add an explicit **novelty‑optimization loop with a feasibility
constraint** on top of the structured operator and trace out the frontier (does it dominate Direct once
feasibility is in the objective?). (2) Add a diversity/anti‑anchoring objective and re‑measure
distinctness under over‑generation with the structured operator. (3) Replace the embedding novelty proxy
with a RINoBench‑calibrated judge. (4) Replicate the generator across a non‑Qwen family (GPT‑4.1,
Llama‑3.x) and a non‑NLP domain (materials atoms, ElementBERT) to test external validity.

---

## References (used in this study)
- SciMON — Wang et al., ACL 2024 (`2305.14259`) — dataset & novelty loop.
- Combinatorial Creativity: A New Frontier — 2025 (`2509.21043`) — concept‑graph atomic modelling.
- LLMs Can Realize Combinatorial Creativity — Lu et al. 2024 (`2412.14141`) — multi‑level generalization.
- ResearchAgent — Baek et al. 2024 (`2404.07738`) — entities‑as‑atoms, random‑entity ablation.
- Scideator — 2024 (`2409.14634`) — facet recombination, distance‑controlled retrieval.
- Can LLMs Generate Novel Research Ideas? — Si et al. 2024 (`2409.04109`) — duplication‑at‑scale.
- RINoBench — Schopf & Färber 2026 (`2603.10303`) — novelty‑judgment unreliability.
- Models/tools: Qwen2.5‑32B‑Instruct (Exps 1–3, local); Qwen2.5‑72B‑Instruct generator + Gemini‑2.5‑flash
  cross‑family judge (Exp 4, via OpenRouter); sentence‑transformers SPECTER & all‑mpnet‑base‑v2; HF
  Transformers; PyTorch; SciPy; scikit‑learn. Full versions in `results/config.json` and
  `results/exp4/config.json`.
