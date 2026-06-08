# Literature Review — Beyond Trial and Error: AI-Driven Invention (Atomic Modelling)

**Project hypothesis.** Every new invention is, at bottom, *the right combination of elements that already exist*. Discovery has historically been a slow trial-and-error search over this combinatorial space. The claim under investigation is that AI — and LLMs in particular — can drive invention *deliberately* by representing existing knowledge as **atomic building blocks** (concepts, mechanisms, components, relations) and **recombining** them into novel, useful artifacts, rather than blindly searching.

This review maps the AI literature that operationalizes exactly that idea. The dominant computational realization of "invention = recombination of existing atoms" is **combinatorial creativity** (Boden's taxonomy: *combinatorial*, *exploratory*, *transformational*), and the most active empirical arena is **LLM-driven scientific idea / hypothesis generation**. Both are surveyed below, together with the adjacent areas of compositional synthesis, conceptual blending, and materials ("literal-atom") discovery.

---

## 1. Research Area Overview

The field splits into four strands, all directly relevant to the hypothesis:

1. **Theory of combinatorial creativity** — formal definitions of novelty/utility and what it means to "recombine atoms." (Gärdenfors-style conceptual spaces, Boden's three creativity types, formal learning theory.) Papers: *Combinatorial Creativity: A New Frontier* (2509.21043), *Formal Creativity Theory* (2405.02148).
2. **LLM scientific idea / hypothesis generation** — systems that read literature, extract reusable units of knowledge, recombine them, and optimize for novelty. This is the empirical heart of the project. Papers: SciMON (2305.14259), ResearchAgent (2404.07738), *LLMs can Realize Combinatorial Creativity* (2412.14141), Scideator (2409.14634), *Can LLMs Generate Novel Research Ideas?* (2409.04109), The AI Scientist (2408.06292), open-domain hypotheses (2309.02726), data-driven hypothesis generation (2404.04326), and the field survey (2504.05496).
3. **Evaluation of novelty / idea quality** — how to *measure* whether a recombination is genuinely novel and useful. Papers: RINoBench (2603.10303), the human study (2409.04109), and the LLM-feedback study (2310.01783).
4. **Adjacent recombination paradigms** — compositional program synthesis (2503.15540), cross-modal conceptual blending (2506.24085), and "literal atomic modelling" in materials/chemistry (2508.03278, 2502.14912), plus the broad scientific-LLM survey (2406.10833).

A consistent design pattern emerges across the strongest systems and is the **single most important takeaway for our experiment**:

> **Atomize → Generalize/Retrieve cross-domain → Recombine → Score for novelty & utility → Iterate.**

Every leading system decomposes papers into reusable atomic units (entities, facets, "ideation-format" fields, graph nodes), retrieves *distant* atoms to enable cross-domain combination, composes them, and then *explicitly* filters/optimizes for novelty against the existing literature.

---

## 2. Key Papers

### 2.1 LLMs Can Realize Combinatorial Creativity (Lu et al., 2024) — `2412.14141` ★ Core
- **Contribution.** A theory-grounded LLM agent that operationalizes Boden's *combinatorial* creativity for scientific ideas.
- **Methodology.** (a) An *Idea Extractor* agent converts each paper into a semi-structured JSON "ideation format" (innovation name, original problem, key mechanism, novel insight, design rationale, tradeoffs) **plus four parallel generalization levels L1–L4** spanning domain-specific implementation → universal principle. (b) A *generalization-level retrieval* system decomposes a new problem into multiple problem structures, maps them across L1–L4, embeds with `text-embedding-3-large`, and retrieves cross-domain concepts at matching abstraction. (c) A structured two-stage decompose-then-recombine process composes retrieved atoms into a new idea in the same JSON schema.
- **Data.** OAG-Bench (Zhang et al. 2024): 87 papers, each with 3–5 important references (knowledge base); the paper's real innovations are the ground-truth target.
- **Metrics.** Per-field cosine similarity (allenai-specter) to target paper sections: Problem-Structure (PS-Sim), Design-Rationale (DR-Sim), Universal-Principle (UP-Sim), Key-Mechanism (KM-Sim).
- **Results.** Beats a direct-generation baseline by ~7–10% across all metrics (e.g., DR-Sim 0.85 vs 0.78, KM-Sim 0.87 vs 0.77) and is more stable.
- **Relevance.** ⭐ The clearest existing realization of the hypothesis: explicit atomization + multi-level generalization is what lets the model recombine *across domains* instead of trial-and-error within one. The L1–L4 abstraction ladder is a directly reusable design.

### 2.2 Combinatorial Creativity: A New Frontier in Generalization Abilities (2025) — `2509.21043` ★ Core / Atomic Modelling
- **Contribution.** Formalizes combinatorial creativity as a distinct *generalization* ability and gives a clean **graph-of-atomic-concepts** testbed.
- **Methodology.** A conceptual space is an undirected labeled graph `G=(V,E,Σ)`: **nodes = atomic concepts, labeled edges = semantic relations.** A creative artifact is a labeled *walk*; a prompt is `(start u, end v, inclusion set I, exclusion set X)`. Defines continuous **Novelty** `N(P)=α_h·(path length)+α_r·(avg label surprise)` and **Utility** `U(P;x)` (constraint satisfaction), with **Creativity** `C(θ)=E[U·N]`. Trains Transformers (1M/10M/100M) on concept-relation-concept triples and evaluates path composition under constraints.
- **Data.** Synthetic Erdős–Rényi-style graph: |V| = 26³ = 17,576 three-letter concept nodes, ~52,728 letter-labeled edges (avg degree ~6); triples like `(C2, b, C4)`; level-based eval (hops 1–6, constraint levels 1–5 via constrained BFS).
- **Metrics.** Creativity score, Novelty, Utility, error-type distribution (hallucination / invalid path / missing-required / exclusion-violated), vs FLOPs and width/depth.
- **Results.** Creativity scales predictably with size/compute (1M–100M); a width/depth sweet spot exists (~8 layers, E/L ratio 200–300 for 100M); a novelty–utility tension appears as constraints grow.
- **Relevance.** ⭐ This **is** "atomic modelling": concepts-as-nodes, relations-as-edges, invention-as-constrained-recombination, with formal novelty/utility objectives. Its triple format `(concept, relation, concept)` is *identical in shape* to the SciMON dataset we downloaded — making a clean bridge from synthetic toy graph to real scientific knowledge.

### 2.3 SciMON: Scientific Inspiration Machines Optimized for Novelty (Wang et al., ACL 2024) — `2305.14259` ★
- **Contribution.** Moves literature-based discovery from binary link prediction to *natural-language idea generation grounded in literature*, with explicit novelty optimization.
- **Methodology.** Given background context (problem/setting/goal), retrieve "inspirations" from prior papers via **semantic-neighbor, knowledge-graph, and citation-network** retrieval; generate an idea; then **iteratively boost novelty** by comparing to prior papers and refining until sufficiently novel.
- **Data.** A CS/NLP literature-based-discovery dataset of `(concept, relation, concept)` extractions + KG + citation network + a biomedical set (the dataset we downloaded into `datasets/scimon_lbd/` and `code/scimon_clbd/data/`).
- **Relevance.** Provides both a method (retrieve-recombine-optimize-for-novelty) and the **primary real dataset** for our experiment. The iterative novelty-boosting loop is the practical answer to "beyond trial and error."

### 2.4 ResearchAgent (Baek et al., 2024) — `2404.07738` ★
- **Contribution.** Iterative idea generation (problem → method → experiment) with **entities as the atomic units of knowledge.**
- **Methodology.** Start from a high-impact core paper, expand via citation-graph neighbors (similarity-filtered), and augment with an **entity co-occurrence knowledge store** mined across 50,091 papers (BLINK entity linking). Generate `[problem, method, experiment]`, then refine with multiple human-aligned reviewing agents whose criteria are induced from human ratings.
- **Data.** 300 high-impact core papers (>20 citations, ~87 refs each); entity store from 50,091 papers (post-GPT-4-cutoff, May 2023+).
- **Metrics.** 5-point Likert across 15 criteria (Clarity/Relevance/Originality/Feasibility/Significance for problems; Validity/Rigor/Innovativeness/Generalizability for methods; etc.), model- and human-evaluated; pairwise win-rate.
- **Results.** Full model beats all ablations on every metric; the **entity (atom) retrieval** drives the largest creativity gains. Code: `github.com/JinheonBaek/ResearchAgent`.
- **Relevance.** Direct evidence that *retrieving atomic entities to recombine* causally improves originality vs. no-entity and random-entity controls — a built-in ablation design we should mirror.

### 2.5 Scideator (2024) — `2409.14634`
- **Contribution.** Human-LLM system for ideation via **facet recombination** + novelty checking on the same representation.
- **Methodology.** Represent papers/ideas as three ≤7-word facets — **purpose, mechanism, evaluation**. Retrieve analogous papers at three controlled distances (Near / Far / Very-far), recombine facets across papers, then verify novelty against literature with facet-grounded in-context examples.
- **Data/Eval.** 67 consensus-labeled novelty examples; retrieval & classifier ablations; user study (N=22 researchers).
- **Metrics.** Creativity Support Index (CSI), Macro-F1 / Accuracy for the novelty classifier, Wilcoxon tests, Cohen's κ.
- **Results.** Significantly higher creativity support than a paper-level LLM baseline (CSI 70.5 vs 61.0, p<.01); facet-grounded novelty classification beats zero-shot and the AI-Scientist novelty prompt.
- **Relevance.** "Distance-controlled retrieval" is the operational knob for *how far* to reach for atoms — central to balancing novelty vs. feasibility.

### 2.6 Can LLMs Generate Novel Research Ideas? (Si, Yang, Hashimoto, 2024) — `2409.04109` ★ Evaluation gold-standard
- **Contribution.** Largest controlled blind study (100+ NLP researchers) comparing LLM vs. expert ideas.
- **Methodology.** Three conditions — Human (49), AI (LLM agent), AI+Human-rerank. The agent does RAG over Semantic Scholar, **over-generates 4000 seed ideas/topic**, dedups (only ~5% unique!), and LLM-reranks.
- **Results.** AI ideas judged **significantly more novel** than experts' (5.64 / 5.81 vs 4.84, p<0.01), comparable on feasibility/effectiveness, slightly behind on feasibility. Reveals two key failure modes: **idea duplication at scale** and **LLM-as-judge unreliability**. Code/data: `github.com/NoviScl/AI-Researcher` (the human-evaluation data is in `datasets/si2024_idea_eval/`).
- **Relevance.** Sets the evaluation bar and the honest caveats: massive over-generation yields few *distinct* combinations, and automatic novelty judging is shaky — motivating better recombination *and* better novelty metrics.

### 2.7 The AI Scientist (Lu et al., 2024) — `2408.06292`
- **Contribution.** End-to-end autonomous loop: idea → code → experiments → paper → review, < $15/paper.
- **Methodology.** Idea generation conditioned on a code template + growing idea archive (CoT + Reflexion), **novelty-filtered via Semantic Scholar**; experiments executed via the Aider coding agent with traceback-driven self-correction; automated LLM reviewer.
- **Eval.** Automated reviewer on 500 ICLR-2022 papers reaches near-human balanced accuracy (65% vs 66%), superhuman F1 (0.57 vs 0.49).
- **Relevance.** Shows the *full* invention pipeline is automatable and that closing the loop (idea→validation) is what turns recombination into vetted invention. Caveat: ideas often incremental; novelty filter is shallow. Code: `github.com/SakanaAI/AI-Scientist` (cloned).

### 2.8 A Survey on Hypothesis Generation in the Era of LLMs (2025) — `2504.05496`
- **Taxonomy.** Human-centric → Literature-Based Discovery (ARROWSMITH, MOLIERE, KnIT) → text-mining → graph-based → LLM-driven → hybrid/multi-agent. Notes that in blind review AI hypotheses now rate as high as or above human ones on novelty.
- **Metrics catalogued.** BLEU/ROUGE, embedding-based semantic distance for novelty, LLM-as-evaluator composites (plausibility/novelty/relevance), human expert ratings, tournament ranking.
- **Relevance.** The map of the field and a checklist of evaluation options.

### 2.9 RINoBench — Is this Idea Novel? (Schopf & Färber, 2026) — `2603.10303` ★ Evaluation
- **Contribution.** First large benchmark for **research-idea-novelty judgment**: 1,381 expert-judged ideas + **9 automated metrics** for both rubric scores (5-point) and textual justifications.
- **Finding.** LLM *reasoning* mirrors human rationales, but LLM *novelty scores* diverge significantly from human gold — even for top reasoning models. Code: `github.com/TimSchopf/RINoBench`.
- **Relevance.** The state-of-the-art way to *evaluate* whether our recombined ideas are genuinely novel, and a warning that LLM-as-novelty-judge needs validation. (Its own Fig.1 example scores an idea as moderately novel precisely because it "combines existing techniques… but introduces new elements" — the hypothesis in miniature.)

### 2.10 Supporting / adjacent papers (skimmed)
- **Open-domain scientific hypotheses (Yang et al., 2023) — `2309.02726`**: first dataset for *open-domain* social-science hypothesis discovery from raw web corpora; multi-module gen with feedback. Relevant: tests recombination without hand-picked observations.
- **Hypothesis Generation with LLMs (Zhou et al., 2024) — `2404.04326`**: *data-driven* hypotheses from labeled examples; iterative update with a **multi-armed-bandit reward** balancing exploration/exploitation — a principled "beyond trial-and-error" search operator.
- **Formal Creativity Theory (2024) — `2405.02148`**: formal learning-theory definitions of novelty & transformational creativity; argues novelty is neither necessary nor sufficient for transformativeness — sharpens our metric design.
- **LLM-Guided Compositional Program Synthesis (2025) — `2503.15540`**: recover from failure by **decomposing a task into simpler subtasks** the LLM solves and composes — recombination in the program-synthesis domain; a concrete compositional operator.
- **Imagine for Me / IT-Blender (2025) — `2506.24085`**: cross-modal **conceptual blending** (image⊕text) via blended attention in diffusion models; the visual analogue of combinatorial invention and a counter to "design fixation."
- **Generative Models for Materials Discovery — review (2025) — `2508.03278`**: "inverse design" — generate materials from desired properties; the *literal-atom* reading of the hypothesis.
- **Semantic Embeddings of Chemical Elements / ElementBERT (2025) — `2502.14912`**: learns embeddings of literal atomic elements from 1.29M alloy abstracts; element vectors as recombination primitives for Bayesian-optimization design.
- **Survey of Scientific LLMs (2024) — `2406.10833`**: 260+ scientific LLMs across modalities (text/molecule/protein); pretraining-data and architecture map.
- **Can LLMs give useful paper feedback? (Liang et al., 2023) — `2310.01783`**: GPT-4 review pipeline on full PDFs; ~57% of comments rated helpful and substantial overlap with human reviewers — supports the automated-review component of an invention loop.

---

## 3. Common Methodologies (synthesis)

| Stage | How leading systems do it | Papers |
|---|---|---|
| **Atomize** | Decompose papers into reusable units: entities (ResearchAgent), purpose/mechanism/evaluation facets (Scideator), ideation-format JSON + L1–L4 generalizations (2412.14141), graph nodes (2509.21043), `(concept,rel,concept)` triples (SciMON) | 2404.07738, 2409.14634, 2412.14141, 2509.21043, 2305.14259 |
| **Retrieve cross-domain** | Distance-controlled / multi-level / KG + citation + semantic retrieval to fetch *distant* atoms | 2409.14634, 2412.14141, 2305.14259, 2404.07738 |
| **Recombine** | Structured decompose-then-compose; facet swap; path composition; subtask composition | 2412.14141, 2409.14634, 2509.21043, 2503.15540 |
| **Score novelty + utility** | Embedding distance to prior work; LLM-as-judge rubric; novelty-vs-prior-paper checks; formal N·U objective | 2603.10303, 2412.14141, 2509.21043, 2405.02148 |
| **Iterate / search** | Novelty-boosting loop; bandit exploration; Reflexion self-reflection; reviewing agents | 2305.14259, 2404.04326, 2408.06292, 2404.07738 |

## 4. Standard Baselines
- **Direct generation** (LLM given only the problem, no retrieval/recombination structure) — the universal baseline (2412.14141, 2409.14634, 2408.06292).
- **Ablations of the atom source**: no-entity / random-entity (ResearchAgent), no-facet, relevance-RankGPT vs facet retrieval (Scideator) — isolate the contribution of recombination.
- **Human experts** (2409.04109) — the strongest reference point for idea novelty/feasibility.
- **Prior systems** as baselines: SciMON and Yang-2023 are used as baselines by ResearchAgent.
- **LLM-as-judge variants** (GPT-4o/Claude direct & pairwise; AI-Scientist reviewer) — for evaluation, not generation.

## 5. Evaluation Metrics
- **Novelty:** embedding distance to retrieved prior work; rubric 5-point/1-10 novelty; RINoBench's 9 metrics; formal `N(P)` (path length + label surprise).
- **Utility/feasibility/quality:** Likert criteria (clarity, validity, feasibility, significance), constraint-satisfaction `U(P;x)`, expected effectiveness, excitement.
- **Recombination fidelity:** per-field cosine similarity to ground-truth target sections (PS/DR/UP/KM-Sim with allenai-specter / SPECTER).
- **Diversity/duplication:** non-duplicate rate (critical — Si et al. found ~95% of 4000 seed ideas were duplicates).
- **Judge reliability:** balanced accuracy / F1 / AUC vs. human gold; inter-annotator κ / Spearman; mind the AI-Scientist's reported judge limitations and RINoBench's divergence finding.

## 6. Datasets in the Literature
- **SciMON LBD dataset** — `(concept, relation, concept)` triples + KG + citations (CS/NLP & biomedical). *Downloaded* (`datasets/scimon_lbd/`, 135K records). Primary candidate.
- **OAG-Bench** (Zhang et al. 2024) — 87 papers + references with ground-truth innovations; used by 2412.14141. Download instructions in `datasets/README.md`.
- **Si et al. human idea-evaluation data** — 49+49+49 ideas, 298 blind reviews. *Downloaded* (`datasets/si2024_idea_eval/`).
- **RINoBench** — 1,381 expert-judged ideas + 9 metrics (eval). Pull from `github.com/TimSchopf/RINoBench`.
- **Synthetic conceptual graph** (2509.21043) — 17,576 nodes / 52,728 labeled edges; trivially regenerable for controlled atomic-modelling experiments.
- **ConceptNet** — general commonsense graph of atomic concepts+relations (download instructions in `datasets/README.md`; public API was returning 502 at gather time).

## 7. Gaps and Opportunities
1. **Distinct (not just plentiful) recombinations.** Over-generation collapses to ~5% unique ideas (Si et al.). A controlled diversity/coverage objective over the atom graph is under-explored.
2. **Cross-domain reach is the lever, and it's crude.** Distance-controlled retrieval (Scideator) and L1–L4 generalization (2412.14141) are early; *how far to reach* to maximize novelty without killing feasibility is unsolved.
3. **Novelty judging is unreliable.** RINoBench shows LLM novelty scores diverge from humans; the field still leans on embedding distance + LLM-as-judge. A validated novelty metric grounded in the literature graph is an open target.
4. **Synthetic ↔ real gap.** The clean graph formalism (2509.21043) and the messy real triples (SciMON) have never been bridged in one study, despite identical `(concept,rel,concept)` shape.
5. **No end-to-end validation of *utility*.** Most work stops at "rated novel"; only AI-Scientist closes the loop to experiments. Recombination → executable verification is wide open.

## 8. Recommendations for Our Experiment
- **Frame the system as the canonical pipeline:** *atomize → multi-level/cross-domain retrieve → recombine → score novelty·utility → iterate*, instantiating the hypothesis literally.
- **Primary dataset:** `datasets/scimon_lbd/` (real `(concept,relation,concept)` triples). **Controlled companion:** regenerate the 2509.21043 synthetic concept graph to get ground-truth novelty/utility and bridge gap #4. **Validation set:** Si et al. ideas / RINoBench for novelty-judgment calibration.
- **Baselines:** (1) direct LLM generation; (2) recombination with **no-retrieval** and **random-atom** ablations (mirror ResearchAgent) to prove the atomic-recombination effect causally; optionally (3) SciMON / ResearchAgent if compute allows.
- **Metrics:** report novelty (embedding distance to prior + rubric), utility/feasibility, recombination fidelity (SPECTER per-field cosine vs targets), and **distinctness/duplication rate**. Calibrate any LLM-as-judge against RINoBench/human labels before trusting it.
- **Method levers to test:** generalization-level / distance-controlled retrieval (the cross-domain knob), and a principled search operator (bandit-style exploration, 2404.04326, or novelty-boosting loop, SciMON) — the concrete "beyond trial-and-error" mechanisms.
- **Reusable code:** `code/scimon_clbd` (data + retrieval), `code/ai_researcher_si2024` (RAG ideation + reranking + eval), `code/ai_scientist_sakana` (idea archive + novelty filter + automated review). See `code/README.md`.
