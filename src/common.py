"""Shared utilities: seeding, IO, embedding model, logging."""
import os, json, random, logging
import numpy as np

SEED = 42
WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(WORKSPACE, "datasets", "scimon_lbd")
RESULTS = os.path.join(WORKSPACE, "results")
FIGURES = os.path.join(WORKSPACE, "figures")
LOGS = os.path.join(WORKSPACE, "logs")
for d in (RESULTS, FIGURES, LOGS, os.path.join(RESULTS, "model_outputs"),
          os.path.join(RESULTS, "evaluations")):
    os.makedirs(d, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name="exp"):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    sh = logging.StreamHandler(); sh.setFormatter(fmt); logger.addHandler(sh)
    fh = logging.FileHandler(os.path.join(LOGS, f"{name}.log")); fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def load_jsonl(path, n=None):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
            if n and len(out) >= n:
                break
    return out


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ---- Embeddings (sentence-transformers, local GPU) ----
_EMB = {}

def get_embedder(name="sentence-transformers/allenai-specter"):
    """Cache and return a SentenceTransformer. SPECTER = scientific text."""
    global _EMB
    if name not in _EMB:
        from sentence_transformers import SentenceTransformer
        _EMB[name] = SentenceTransformer(name, device="cuda")
    return _EMB[name]


def embed(texts, name="sentence-transformers/allenai-specter", batch_size=256):
    model = get_embedder(name)
    return model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False)


def cos(a, b):
    """Cosine similarity of two L2-normalized vectors (or batches)."""
    a = np.asarray(a); b = np.asarray(b)
    return float(np.dot(a, b))
