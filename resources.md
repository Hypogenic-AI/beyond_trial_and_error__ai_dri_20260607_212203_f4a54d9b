# Resources Catalog

## Summary
Resources gathered for **"Beyond Trial and Error: AI-Driven Invention (Atomic Modelling)"** — the
hypothesis that invention is the recombination of existing *atomic* elements, and that AI can drive
this deliberately rather than by trial-and-error. Gathered: **18 papers, 4 code repos, 2 downloaded +
4 documented datasets.**

- Detailed paper notes: `literature_review.md` (synthesis) and `papers/README.md` (per-paper).
- Deep-read structured notes (8 central papers): `papers/_deepread_notes.json`.

## Papers
Total downloaded: **18** (PDFs in `papers/`, excluded from git).

| # | Title | Yr | arXiv | File | Role |
|---|---|---|---|---|---|
| 1 | LLMs Can Realize Combinatorial Creativity | 2024 | 2412.14141 | `papers/2412.14141_*.pdf` | ★ core (atomize+generalize+recombine) |
| 2 | Combinatorial Creativity: A New Frontier | 2025 | 2509.21043 | `papers/2509.21043_*.pdf` | ★ core (concept-graph atomic modelling) |
| 3 | SciMON: Inspiration Machines Optimized for Novelty | 2023 | 2305.14259 | `papers/2305.14259_*.pdf` | primary dataset + novelty loop |
| 4 | ResearchAgent | 2024 | 2404.07738 | `papers/2404.07738_*.pdf` | entities-as-atoms + ablations |
| 5 | Scideator (facet recombination) | 2024 | 2409.14634 | `papers/2409.14634_*.pdf` | facets + distance-controlled retrieval |
| 6 | Can LLMs Generate Novel Research Ideas? | 2024 | 2409.04109 | `papers/2409.04109_*.pdf` | ★ eval gold-standard + data |
| 7 | The AI Scientist | 2024 | 2408.06292 | `papers/2408.06292_*.pdf` | end-to-end loop |
| 8 | Survey: Hypothesis Generation w/ LLMs | 2025 | 2504.05496 | `papers/2504.05496_*.pdf` | field map |
| 9 | RINoBench (Is this Idea Novel?) | 2026 | 2603.10303 | `papers/2603.10303_*.pdf` | ★ novelty-judgment benchmark |
| 10 | Open-domain scientific hypotheses | 2023 | 2309.02726 | `papers/2309.02726_*.pdf` | open-domain discovery |
| 11 | Hypothesis Generation with LLMs (data) | 2024 | 2404.04326 | `papers/2404.04326_*.pdf` | bandit exploration operator |
| 12 | Formal Creativity Theory | 2024 | 2405.02148 | `papers/2405.02148_*.pdf` | novelty/transformativeness theory |
| 13 | LLM-Guided Compositional Program Synthesis | 2025 | 2503.15540 | `papers/2503.15540_*.pdf` | compositional operator |
| 14 | Imagine for Me (conceptual blending) | 2025 | 2506.24085 | `papers/2506.24085_*.pdf` | cross-modal blending |
| 15 | Generative Models for Materials Discovery (review) | 2025 | 2508.03278 | `papers/2508.03278_*.pdf` | literal-atom inverse design |
| 16 | Semantic Embeddings of Chemical Elements | 2025 | 2502.14912 | `papers/2502.14912_*.pdf` | element primitives (ElementBERT) |
| 17 | Survey of Scientific LLMs | 2024 | 2406.10833 | `papers/2406.10833_*.pdf` | scientific-LLM landscape |
| 18 | Can LLMs give useful paper feedback? | 2023 | 2310.01783 | `papers/2310.01783_*.pdf` | automated-review component |

See `papers/README.md` for abstracts and relevance notes.

## Datasets
Total downloaded: **2** (SciMON LBD, Si et al. idea-eval); **4** documented with download instructions.

| Name | Source | Size | Task | Location | Notes |
|---|---|---|---|---|---|
| SciMON LBD | EagleW/CLBD | 135,814 recs / ~138 MB | concept-relation-concept recombination | `datasets/scimon_lbd/` | ✅ extracted; **primary** |
| Si et al. idea-eval | NoviScl/AI-Researcher | 49+49+49 ideas, 298 reviews | novelty/feasibility calibration | `datasets/si2024_idea_eval/` | ✅ downloaded |
| OAG-Bench | AMiner / THUDM | 87 papers + refs | combinatorial-creativity benchmark | `datasets/oag_bench/` | ⏬ instructions (used by 2412.14141) |
| RINoBench | TimSchopf/RINoBench | 1,381 ideas + 9 metrics | novelty-judgment eval | (clone) | ⏬ instructions |
| Synthetic concept graph | regen (2509.21043) | 17,576 nodes / 52,728 edges | controlled atomic testbed | (script) | 🔁 regenerable |
| ConceptNet | conceptnet.io | ~34M edges | atomic concepts+relations | `datasets/conceptnet_atoms/` | ⏬ dump (API was 502) |

See `datasets/README.md` for formats, samples, and download/load instructions.

## Code Repositories
Total cloned: **4** (`code/`, excluded from git).

| Name | URL | Purpose | Location |
|---|---|---|---|
| SciMON / CLBD | github.com/EagleW/Contextualized-Literature-based-Discovery | data + retrieval + novelty loop | `code/scimon_clbd/` |
| AI-Researcher | github.com/NoviScl/AI-Researcher | RAG ideation + rerank + human-study data | `code/ai_researcher_si2024/` |
| AI-Scientist | github.com/SakanaAI/AI-Scientist | end-to-end discovery loop | `code/ai_scientist_sakana/` |
| Awesome-idea-generation | github.com/Superbooming/Awesome-scientific-idea-generation | curated reference list | `code/awesome_idea_generation/` |

See `code/README.md` for entry points and requirements. ResearchAgent and RINoBench are referenced
(URLs in `code/README.md`) but not cloned.

## Resource Gathering Notes

### Search strategy
The paper-finder service was unavailable (HTTP 500 on `localhost:8000`), so literature search fell
back to the **arXiv API** (10 thematic queries → 103 unique candidates) and the **Semantic Scholar
API** (better relevance/citation ranking). Candidates were triaged by title/abstract relevance to the
recombination hypothesis; 18 were downloaded directly from arXiv PDFs. The 8 most central were
deep-read in parallel (one subagent per paper) producing structured notes in `papers/_deepread_notes.json`.

### Selection criteria
Prioritized papers that *operationalize* "invention = recombination of atomic elements": combinatorial
creativity (theory + LLM realizations), entity/facet/concept-graph recombination, novelty-optimized
idea generation, and rigorous evaluation. Included the literal-atom (materials/chemistry) reading and
adjacent compositional paradigms (program synthesis, conceptual blending) for breadth.

### Challenges encountered
- **paper-finder down** (500) → manual arXiv + Semantic Scholar fallback.
- **`arxiv` library** `Result.download_pdf` removed in installed version → downloaded PDFs via
  `requests` from `arxiv.org/pdf/{id}.pdf` (all 18 verified `%PDF`).
- **`unzip` and `pdftoppm`/poppler not installed** → used Python `zipfile` for archives and `pypdf`
  for text extraction; subagents read PDFs for deep notes.
- **ConceptNet API returned 502** (server-side) → documented the bulk dump download instead.
- **Semantic Scholar rate-limiting** truncated some queries (still surfaced the two core
  combinatorial-creativity papers).

### Gaps / workarounds
- OAG-Bench and RINoBench are large/registration-gated → documented with download instructions rather
  than bundled. The synthetic concept graph (2509.21043) is regenerable on demand for a controlled,
  ground-truth testbed.

## Recommendations for Experiment Design
1. **Primary dataset:** `datasets/scimon_lbd/` (real `(concept, relation, concept)` triples) as the
   knowledge of "existing atoms"; **controlled companion:** regenerate the 2509.21043 concept graph
   for ground-truth novelty/utility.
2. **System:** instantiate the canonical pipeline *atomize → cross-domain/multi-level retrieve →
   recombine → score novelty·utility → iterate* (synthesizing 2412.14141 + SciMON + ResearchAgent).
3. **Baselines:** direct LLM generation; **no-retrieval** and **random-atom** ablations (à la
   ResearchAgent) to causally isolate the recombination effect; optionally SciMON / ResearchAgent.
4. **Metrics:** novelty (embedding distance to prior + rubric), utility/feasibility, recombination
   fidelity (SPECTER per-field cosine), and **distinctness/duplication rate**; calibrate any
   LLM-as-judge against RINoBench / Si et al. labels before trusting it.
5. **Code to reuse:** `code/scimon_clbd` (data + retrieval + novelty loop), `code/ai_researcher_si2024`
   (over-generate/dedup/rerank + eval), `code/ai_scientist_sakana` (idea archive + novelty filter +
   automated review).
