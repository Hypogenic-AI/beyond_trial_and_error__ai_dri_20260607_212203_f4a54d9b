# Datasets

Data files are **not** committed to git (see `datasets/.gitignore`). Small samples live under each
dataset's `samples/` folder. Follow the instructions below to (re)download the full data.

Summary of what is locally available right now:

| Dataset | Status | Records | Location | Task / use |
|---|---|---|---|---|
| SciMON LBD (CS/NLP) | ✅ downloaded | 135,814 | `datasets/scimon_lbd/` | concept-relation-concept recombination → idea generation (**primary**) |
| Si et al. idea-eval | ✅ downloaded | 49+49+49 ideas, 298 reviews | `datasets/si2024_idea_eval/` | novelty/feasibility evaluation calibration |
| OAG-Bench | ⏬ instructions | 87 papers + refs | `datasets/oag_bench/` | combinatorial-creativity benchmark (used by 2412.14141) |
| RINoBench | ⏬ instructions | 1,381 ideas + 9 metrics | (clone from GitHub) | research-idea novelty-judgment benchmark |
| Synthetic concept graph | 🔁 regenerable | 17,576 nodes / 52,728 edges | (script below) | controlled atomic-modelling testbed (2509.21043) |
| ConceptNet | ⏬ instructions | ~34M edges | `datasets/conceptnet_atoms/` | atomic concepts + relations as building blocks |

---

## 1. SciMON Literature-Based-Discovery dataset  ✅ (primary)

- **Source:** SciMON / Contextualized Literature-based Discovery, Wang et al. (ACL 2024). Repo: https://github.com/EagleW/Contextualized-Literature-based-Discovery
- **Local:** `datasets/scimon_lbd/{train,valid,test}.json` (JSONL). Already extracted from
  `code/scimon_clbd/data/local_context_dataset.zip`.
- **Size:** train 114,310 / valid 16,195 / test 5,309 records (~138 MB total).
- **Format (one JSON object per line):**
  ```json
  {"input": "question answering is done by using Material| context: ...",
   "entity": "question answering", "output": "hierarchical table dataset",
   "relation": "used for", "neg_sample": ["...","..."],
   "id": "2022.acl-long.78", "year": 2022,
   "rel_sent": "HiTab: A Hierarchical Table Dataset ...", "forward": false}
  ```
  Each record is effectively a `(entity/concept, relation, output-concept)` triple mined from a
  scientific paper — i.e. an atomic recombination. `neg_sample` gives negatives; `relation` ∈
  {used for, part of, feature of, conjunction, hyponym of, evaluate for, compare, ...}.
- **Re-download / re-extract:**
  ```python
  import zipfile
  zipfile.ZipFile("code/scimon_clbd/data/local_context_dataset.zip").extractall("datasets/scimon_lbd/")
  # also available: kg.zip (IE results), ct.zip (citation network), biomedical.zip, e2t.zip
  ```
  (The repo's data zips are committed in `code/scimon_clbd/data/`. `unzip` is not installed in this
  environment — use Python's `zipfile` as above.)
- **Load:**
  ```python
  import json
  recs = [json.loads(l) for l in open("datasets/scimon_lbd/train.json")]
  ```
- **Sample:** `datasets/scimon_lbd/samples/test.sample.json` (25 records).

## 2. Si et al. human idea-evaluation data  ✅

- **Source:** "Can LLMs Generate Novel Research Ideas?" (Si, Yang, Hashimoto 2024). Repo: https://github.com/NoviScl/AI-Researcher (also cloned at `code/ai_researcher_si2024/`).
- **Local:** `datasets/si2024_idea_eval/data_points_all_anonymized.json` (anonymized review form data),
  `id_title_mapping.csv`.
- **Use:** calibrate novelty/feasibility scoring and LLM-as-judge against real expert reviews
  (298 blind reviews; metrics: Novelty, Excitement, Feasibility, Expected Effectiveness, Overall, 1–10).
- **More data** (generated ideas, reviews) lives in the cloned repo under `reviews_ideation/` and
  `reviews_execution/`.

## 3. OAG-Bench  ⏬

- **Used by:** "LLMs can Realize Combinatorial Creativity" (2412.14141). 87 papers, each with 3–5
  important references; the paper's real innovations are the ground-truth target for recombination.
- **Source:** OAG-Bench / Open Academic Graph (Zhang et al. 2024), AMiner. https://www.aminer.cn/oag-2-1
  and https://github.com/THUDM/OAG-bench
- **Download:**
  ```bash
  # Visit the OAG-Bench page and download the paper-with-references subset, or use the
  # combinatorial-creativity paper's released selection (check its arXiv page / linked repo for the 87-paper list).
  # Place under datasets/oag_bench/
  ```

## 4. RINoBench  ⏬ (evaluation)

- **Used by:** "Is this Idea Novel?" (2603.10303). 1,381 expert-judged research ideas + 9 automated
  novelty-judgment metrics (rubric scores + textual justifications).
- **Download:**
  ```bash
  git clone https://github.com/TimSchopf/RINoBench.git code/rinobench   # data + metric code
  ```

## 5. Synthetic conceptual-space graph  🔁 (controlled testbed)

Reproduces the testbed of "Combinatorial Creativity: A New Frontier" (2509.21043). Gives ground-truth
novelty/utility, so it's the cleanest way to measure atomic recombination.

```python
import random, json
random.seed(0)
import string
nodes = [a+b+c for a in string.ascii_uppercase for b in string.ascii_uppercase
         for c in string.ascii_uppercase]            # 26^3 = 17,576 atomic concepts
labels = list(string.ascii_lowercase)                # 26 relation types
n_edges = round(0.5 * len(nodes) * 6)                 # avg degree ~6 -> 52,728 edges
edges = []
for _ in range(n_edges):
    u, v = random.sample(nodes, 2); rel = random.choice(labels)
    edges.append({"start": u, "rel": rel, "end": v, "token": f"{u}{rel}{v}"})
json.dump({"nodes": nodes, "edges": edges},
          open("datasets/concept_graph/graph.json", "w"))
# A "creative artifact" = labeled walk; a "prompt" = (start u, end v, include I, exclude X).
```

## 6. ConceptNet (atomic building blocks)  ⏬

- **What:** ~34M edges over commonsense concepts with typed relations (`UsedFor`, `PartOf`,
  `Causes`, `HasA`, ...) — a natural "atomic building blocks + combination" knowledge graph.
- **Note:** the live REST API (`api.conceptnet.io`) returned HTTP 502 during gathering, so no live
  sample was captured. Use the full dump instead:
  ```bash
  mkdir -p datasets/conceptnet_atoms
  wget https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz \
       -O datasets/conceptnet_atoms/conceptnet-assertions-5.7.0.csv.gz
  # CSV columns: URI, relation, start, end, JSON-metadata
  ```
  Repo & docs: https://github.com/commonsense/conceptnet5/wiki/Downloads
