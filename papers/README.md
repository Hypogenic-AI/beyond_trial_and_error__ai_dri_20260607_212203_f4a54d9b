# Downloaded Papers

Total: 18 papers (PDFs in this directory; excluded from git via root .gitignore).
Deep-read structured notes for the 8 most central papers are in `_deepread_notes.json`; full metadata in `_metadata.json`.

## 1. LLMs can Realize Combinatorial Creativity: Generating Creative Ideas via LLMs for Scientific Research
- **File:** `2412.14141_lu2024_llms_combinatorial_creativity.pdf`
- **arXiv:** 2412.14141  (https://arxiv.org/pdf/2412.14141v2)
- **Authors:** Tianyang Gu, Jingjin Wang, Zhihao Zhang, HaoHong Li
- **Year:** 2024  |  **Categories:** cs.AI
- **Why relevant:** CORE. Operationalizes Boden combinatorial creativity: atomize papers into ideation-format + L1-L4 generalizations, retrieve cross-domain, recombine. Deep-read.
- **Abstract:** Scientific idea generation has been extensively studied in creativity theory and computational creativity research, providing valuable frameworks for understanding and implementing creative processes. However, recent work using Large Language Models (LLMs) for research idea generation often overlooks these theoretical foundations. We present a framework that explicitly implements combinatorial creativity theory using LLMs, featuring a generalization-level retrieval system for cross-domain knowledge discovery and a structured combinatorial process for idea generation. The retrieval system maps ...

## 2. Combinatorial Creativity: A New Frontier in Generalization Abilities
- **File:** `2509.21043_combinatorial_creativity_generalization_frontier.pdf`
- **arXiv:** 2509.21043  (https://arxiv.org/pdf/2509.21043v5)
- **Authors:** Samuel Schapiro, Sumuk Shashidhar, Alexi Gladstone, Jonah Black, Royce Moon, Dilek Hakkani-Tur
- **Year:** 2025  |  **Categories:** cs.AI, cs.LG
- **Why relevant:** CORE / atomic modelling. Concepts-as-graph-nodes, relations-as-edges; invention = constrained labeled walk; formal Novelty*Utility objective. Deep-read.
- **Abstract:** Artificial intelligence (AI) systems, and Large Language Models (LLMs) in particular, are increasingly employed for creative tasks like scientific idea generation, constituting a form of generalization from training data unaddressed by existing conceptual frameworks. Despite its similarities to compositional generalization (CG), combinatorial creativity (CC) is an open-ended ability. Instead of evaluating for accuracy or correctness against fixed targets, which would contradict the open-ended nature of CC, we propose a theoretical framework and algorithmic task for evaluating outputs by their ...

## 3. SciMON: Scientific Inspiration Machines Optimized for Novelty
- **File:** `2305.14259_wang2023_scimon_inspiration_novelty.pdf`
- **arXiv:** 2305.14259  (https://arxiv.org/pdf/2305.14259v7)
- **Authors:** Qingyun Wang, Doug Downey, Heng Ji, Tom Hope
- **Year:** 2023  |  **Categories:** cs.CL, cs.AI, cs.LG
- **Why relevant:** SciMON: retrieve 'inspirations' + iterative novelty boosting. Source of our primary dataset (concept-relation-concept triples). Skim.
- **Abstract:** We explore and enhance the ability of neural language models to generate novel scientific directions grounded in literature. Work on literature-based hypothesis generation has traditionally focused on binary link prediction--severely limiting the expressivity of hypotheses. This line of work also does not focus on optimizing novelty. We take a dramatic departure with a novel setting in which models use as input background contexts (e.g., problems, experimental settings, goals), and output natural language ideas grounded in literature. We present SciMON, a modeling framework that uses retrieval...

## 4. ResearchAgent: Iterative Research Idea Generation over Scientific Literature with Large Language Models
- **File:** `2404.07738_baek2024_researchagent_idea_generation.pdf`
- **arXiv:** 2404.07738  (https://arxiv.org/pdf/2404.07738v2)
- **Authors:** Jinheon Baek, Sujay Kumar Jauhar, Silviu Cucerzan, Sung Ju Hwang
- **Year:** 2024  |  **Categories:** cs.CL, cs.AI, cs.LG
- **Why relevant:** ResearchAgent: entities as atomic units + co-occurrence store; no-/random-entity ablations prove recombination effect. Deep-read.
- **Abstract:** The pace of scientific research, vital for improving human life, is complex, slow, and needs specialized expertise. Meanwhile, novel, impactful research often stems from both a deep understanding of prior work, and a cross-pollination of ideas across domains and fields. To enhance the productivity of researchers, we propose ResearchAgent, which leverages the encyclopedic knowledge and linguistic reasoning capabilities of Large Language Models (LLMs) to assist them in their work. This system automatically defines novel problems, proposes methods and designs experiments, while iteratively refini...

## 5. Human-LLM Compound System for Scientific Ideation through Facet Recombination and Novelty Evaluation
- **File:** `2409.14634_scideator_facet_recombination.pdf`
- **arXiv:** 2409.14634  (https://arxiv.org/pdf/2409.14634v7)
- **Authors:** Marissa Radensky, Simra Shahid, Raymond Fok, Pao Siangliulue, Tom Hope, Daniel S. Weld
- **Year:** 2024  |  **Categories:** cs.HC, cs.AI
- **Why relevant:** Scideator: purpose/mechanism/evaluation facet recombination + distance-controlled retrieval + novelty classifier. Deep-read.
- **Abstract:** The scientific ideation process often involves blending facets of existing papers to create new ideas. We contribute Scideator, the first human-LLM system for facet-based scientific ideation. Starting from user-provided papers, Scideator extracts key facets -- purposes, mechanisms, and evaluations -- from these and related papers, allowing users to interactively recombine facets to synthesize ideas. Scideator is driven by three design choices: (1) human-in-the-loop facet recombination, in which users select facets from retrieved papers and the system generates ideas by finding analogies across...

## 6. Can LLMs Generate Novel Research Ideas? A Large-Scale Human Study with 100+ NLP Researchers
- **File:** `2409.04109_si2024_llms_generate_novel_research_ideas.pdf`
- **arXiv:** 2409.04109  (https://arxiv.org/pdf/2409.04109v1)
- **Authors:** Chenglei Si, Diyi Yang, Tatsunori Hashimoto
- **Year:** 2024  |  **Categories:** cs.CL, cs.AI, cs.CY, cs.HC
- **Why relevant:** Largest human study: AI ideas more novel than experts'; exposes duplication & LLM-judge unreliability. Eval gold-standard. Deep-read.
- **Abstract:** Recent advancements in large language models (LLMs) have sparked optimism about their potential to accelerate scientific discovery, with a growing number of works proposing research agents that autonomously generate and validate new ideas. Despite this, no evaluations have shown that LLM systems can take the very first step of producing novel, expert-level ideas, let alone perform the entire research process. We address this by establishing an experimental design that evaluates research idea generation while controlling for confounders and performs the first head-to-head comparison between exp...

## 7. The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery
- **File:** `2408.06292_lu2024_ai_scientist_automated_discovery.pdf`
- **arXiv:** 2408.06292  (https://arxiv.org/pdf/2408.06292v3)
- **Authors:** Chris Lu, Cong Lu, Robert Tjarko Lange, Jakob Foerster, Jeff Clune, David Ha
- **Year:** 2024  |  **Categories:** cs.AI, cs.CL, cs.LG
- **Why relevant:** The AI Scientist: end-to-end idea->code->paper->review loop; novelty filter via Semantic Scholar. Deep-read.
- **Abstract:** One of the grand challenges of artificial general intelligence is developing agents capable of conducting scientific research and discovering new knowledge. While frontier models have already been used as aides to human scientists, e.g. for brainstorming ideas, writing code, or prediction tasks, they still conduct only a small part of the scientific process. This paper presents the first comprehensive framework for fully automatic scientific discovery, enabling frontier large language models to perform research independently and communicate their findings. We introduce The AI Scientist, which ...

## 8. A Survey on Hypothesis Generation for Scientific Discovery in the Era of Large Language Models
- **File:** `2504.05496_survey_hypothesis_generation_llm.pdf`
- **arXiv:** 2504.05496  (https://arxiv.org/pdf/2504.05496v1)
- **Authors:** Atilla Kaan Alkan, Shashwat Sourav, Maja Jablonska, Simone Astarita, Rishabh Chakrabarty, Nikhil Garuda
- **Year:** 2025  |  **Categories:** cs.CL
- **Why relevant:** Survey of LLM hypothesis generation; taxonomy + metrics catalogue. Deep-read.
- **Abstract:** Hypothesis generation is a fundamental step in scientific discovery, yet it is increasingly challenged by information overload and disciplinary fragmentation. Recent advances in Large Language Models (LLMs) have sparked growing interest in their potential to enhance and automate this process. This paper presents a comprehensive survey of hypothesis generation with LLMs by (i) reviewing existing methods, from simple prompting techniques to more complex frameworks, and proposing a taxonomy that categorizes these approaches; (ii) analyzing techniques for improving hypothesis quality, such as nove...

## 9. Is this Idea Novel? An Automated Benchmark for Judgment of Research Ideas
- **File:** `2603.10303_is_this_idea_novel_benchmark.pdf`
- **arXiv:** 2603.10303  (https://arxiv.org/pdf/2603.10303v1)
- **Authors:** Tim Schopf, Michael Färber
- **Year:** 2026  |  **Categories:** cs.CL, cs.AI
- **Why relevant:** RINoBench: 1,381 expert-judged ideas + 9 novelty metrics; LLM novelty scores diverge from humans. Eval. Deep-read.
- **Abstract:** Judging the novelty of research ideas is crucial for advancing science, enabling the identification of unexplored directions, and ensuring contributions meaningfully extend existing knowledge rather than reiterate minor variations. However, given the exponential growth of scientific literature, manually judging the novelty of research ideas through literature reviews is labor-intensive, subjective, and infeasible at scale. Therefore, recent efforts have proposed automated approaches for research idea novelty judgment. Yet, evaluation of these approaches remains largely inconsistent and is typi...

## 10. Large Language Models for Automated Open-domain Scientific Hypotheses Discovery
- **File:** `2309.02726_yang2023_open_domain_scientific_hypotheses.pdf`
- **arXiv:** 2309.02726  (https://arxiv.org/pdf/2309.02726v3)
- **Authors:** Zonglin Yang, Xinya Du, Junxian Li, Jie Zheng, Soujanya Poria, Erik Cambria
- **Year:** 2023  |  **Categories:** cs.CL, cs.AI
- **Why relevant:** First open-domain (social-science) hypothesis discovery from raw web corpora. Skim.
- **Abstract:** Hypothetical induction is recognized as the main reasoning type when scientists make observations about the world and try to propose hypotheses to explain those observations. Past research on hypothetical induction is under a constrained setting: (1) the observation annotations in the dataset are carefully manually handpicked sentences (resulting in a close-domain setting); and (2) the ground truth hypotheses are mostly commonsense knowledge, making the task less challenging. In this work, we tackle these problems by proposing the first dataset for social science academic hypotheses discovery,...

## 11. Hypothesis Generation with Large Language Models
- **File:** `2404.04326_zhou2024_hypothesis_generation_llm.pdf`
- **arXiv:** 2404.04326  (https://arxiv.org/pdf/2404.04326v3)
- **Authors:** Yangqiaoyu Zhou, Haokun Liu, Tejes Srivastava, Hongyuan Mei, Chenhao Tan
- **Year:** 2024  |  **Categories:** cs.AI, cs.CL, cs.CY, cs.LG
- **Why relevant:** Data-driven hypothesis generation with multi-armed-bandit exploration/exploitation reward. Skim.
- **Abstract:** Effective generation of novel hypotheses is instrumental to scientific progress. So far, researchers have been the main powerhouse behind hypothesis generation by painstaking data analysis and thinking (also known as the Eureka moment). In this paper, we examine the potential of large language models (LLMs) to generate hypotheses. We focus on hypothesis generation based on data (i.e., labeled examples). To enable LLMs to handle arbitrarily long contexts, we generate initial hypotheses from a small number of examples and then update them iteratively to improve the quality of hypotheses. Inspire...

## 12. Towards a Formal Creativity Theory: Preliminary results in Novelty and Transformativeness
- **File:** `2405.02148_formal_creativity_theory_novelty.pdf`
- **arXiv:** 2405.02148  (https://arxiv.org/pdf/2405.02148v1)
- **Authors:** Luís Espírito Santo, Geraint Wiggins, Amílcar Cardoso
- **Year:** 2024  |  **Categories:** cs.AI, cs.LG
- **Why relevant:** Formal Creativity Theory: learning-theoretic definitions of novelty & transformativeness. Skim.
- **Abstract:** Formalizing creativity-related concepts has been a long-term goal of Computational Creativity. To the same end, we explore Formal Learning Theory in the context of creativity. We provide an introduction to the main concepts of this framework and a re-interpretation of terms commonly found in creativity discussions, proposing formal definitions for novelty and transformational creativity. This formalisation marks the beginning of a research branch we call Formal Creativity Theory, exploring how learning can be included as preparation for exploratory behaviour and how learning is a key part of t...

## 13. LLM-Guided Compositional Program Synthesis
- **File:** `2503.15540_llm_guided_compositional_program_synthesis.pdf`
- **arXiv:** 2503.15540  (https://arxiv.org/pdf/2503.15540v1)
- **Authors:** Ruhma Khan, Sumit Gulwani, Vu Le, Arjun Radhakrishna, Ashish Tiwari, Gust Verbruggen
- **Year:** 2025  |  **Categories:** cs.PL, cs.SE
- **Why relevant:** LLM-guided compositional program synthesis: decompose into subtasks then compose. Skim.
- **Abstract:** Program synthesis from input-output examples, also called programming by example (PBE), has had tremendous impact on automating end-user tasks. Large language models (LLMs) have the ability to solve PBE tasks by generating code in different target languages, but they can fail unpredictably. To recover for failure, most approaches, such as self-reflection, use the LLM to solve the same task, but with a richer context. We introduce a novel technique that recovers from failure by constructing simpler subtasks for the LLM to solve. Our approach performs compositional program synthesis using LLMs, ...

## 14. Imagine for Me: Creative Conceptual Blending of Real Images and Text via Blended Attention
- **File:** `2506.24085_imagine_for_me_conceptual_blending.pdf`
- **arXiv:** 2506.24085  (https://arxiv.org/pdf/2506.24085v2)
- **Authors:** Wonwoong Cho, Yanxia Zhang, Yan-Ying Chen, David I. Inouye
- **Year:** 2025  |  **Categories:** cs.CV, cs.AI
- **Why relevant:** IT-Blender: cross-modal conceptual blending (image+text) via blended attention. Skim.
- **Abstract:** Blending visual and textual concepts into a new visual concept is a unique and powerful trait of human beings that can fuel creativity. However, in practice, cross-modal conceptual blending for humans is prone to cognitive biases, like design fixation, which leads to local minima in the design space. In this paper, we propose a T2I diffusion adapter "IT-Blender" that can automate the blending process to enhance human creativity. Prior works related to cross-modal conceptual blending are limited in encoding a real image without loss of details or in disentangling the image and text inputs. To a...

## 15. Artificial Intelligence and Generative Models for Materials Discovery -- A Review
- **File:** `2508.03278_generative_models_materials_discovery_review.pdf`
- **arXiv:** 2508.03278  (https://arxiv.org/pdf/2508.03278v1)
- **Authors:** Albertus Denny Handoko, Riko I Made
- **Year:** 2025  |  **Categories:** cond-mat.mtrl-sci, cs.AI, physics.app-ph
- **Why relevant:** Review of generative models for materials discovery / inverse design (literal atoms). Skim.
- **Abstract:** High throughput experimentation tools, machine learning (ML) methods, and open material databases are radically changing the way new materials are discovered. From the experimentally driven approach in the past, we are moving quickly towards the artificial intelligence (AI) driven approach, realizing the 'inverse design' capabilities that allow the discovery of new materials given the desired properties. This review aims to discuss different principles of AI-driven generative models that are applicable for materials discovery, including different materials representations available for this pu...

## 16. Semantic Embeddings of Chemical Elements for Enhanced Materials Inference and Discovery
- **File:** `2502.14912_semantic_embeddings_chemical_elements.pdf`
- **arXiv:** 2502.14912  (https://arxiv.org/pdf/2502.14912v2)
- **Authors:** Yunze Jia, Yuehui Xian, Yangyang Xu, Pengfei Dang, Xiangdong Ding, Jun Sun
- **Year:** 2025  |  **Categories:** cs.CL, cond-mat.mtrl-sci, cs.LG
- **Why relevant:** ElementBERT: semantic embeddings of chemical elements as recombination primitives. Skim.
- **Abstract:** We present a framework for generating universal semantic embeddings of chemical elements to advance materials inference and discovery. This framework leverages ElementBERT, a domain-specific BERT-based natural language processing model trained on 1.29 million abstracts of alloy-related scientific papers, to capture latent knowledge and contextual relationships specific to alloys. These semantic embeddings serve as robust elemental descriptors, consistently outperforming traditional empirical descriptors with significant improvements across multiple downstream tasks. These include predicting me...

## 17. A Comprehensive Survey of Scientific Large Language Models and Their Applications in Scientific Discovery
- **File:** `2406.10833_survey_scientific_llms.pdf`
- **arXiv:** 2406.10833  (https://arxiv.org/pdf/2406.10833v3)
- **Authors:** Yu Zhang, Xiusi Chen, Bowen Jin, Sheng Wang, Shuiwang Ji, Wei Wang
- **Year:** 2024  |  **Categories:** cs.CL
- **Why relevant:** Survey of 260+ scientific LLMs across modalities. Skim.
- **Abstract:** In many scientific fields, large language models (LLMs) have revolutionized the way text and other modalities of data (e.g., molecules and proteins) are handled, achieving superior performance in various applications and augmenting the scientific discovery process. Nevertheless, previous surveys on scientific LLMs often concentrate on one or two fields or a single modality. In this paper, we aim to provide a more holistic view of the research landscape by unveiling cross-field and cross-modal connections between scientific LLMs regarding their architectures and pre-training techniques. To this...

## 18. Can large language models provide useful feedback on research papers? A large-scale empirical analysis
- **File:** `2310.01783_hypothesis_search_inductive_reasoning_llm.pdf`
- **arXiv:** 2310.01783  (https://arxiv.org/pdf/2310.01783v1)
- **Authors:** Weixin Liang, Yuhui Zhang, Hancheng Cao, Binglu Wang, Daisy Ding, Xinyu Yang
- **Year:** 2023  |  **Categories:** cs.LG, cs.AI, cs.CL, cs.HC
- **Why relevant:** Liang et al.: can GPT-4 give useful paper feedback? Supports automated-review component. Skim. (filename slug says 'hypothesis_search' but content is the LLM-feedback study.)
- **Abstract:** Expert feedback lays the foundation of rigorous research. However, the rapid growth of scholarly production and intricate knowledge specialization challenge the conventional scientific feedback mechanisms. High-quality peer reviews are increasingly difficult to obtain. Researchers who are more junior or from under-resourced settings have especially hard times getting timely feedback. With the breakthrough of large language models (LLM) such as GPT-4, there is growing interest in using LLMs to generate scientific feedback on research manuscripts. However, the utility of LLM-generated feedback h...
