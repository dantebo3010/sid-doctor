"""sid-doctor: CPU-only, stdlib-only diagnostics for generative-retrieval semantic IDs."""

from .calculator import (
    HONESTY_CAVEAT,
    MODEL_ASSUMPTION,
    CodebookEstimate,
    PlanResult,
    estimate_codebook,
    plan_codebook,
    recommend_codebook_size,
)
from .clinc150 import (
    Clinc150Catalog,
    Clinc150Provenance,
    hashed_tfidf_embeddings,
    load_clinc150_catalog,
)
from .data import Dataset, generate_synthetic_embeddings, load_embeddings
from .diagnostics import DiagnosticReport, diagnose
from .stability import adjusted_rand_index, run_e1_experiment
from .tokenizer import (
    ProductQuantizationTokenizer,
    RKMeansTokenizer,
    RandomCodeTokenizer,
    TokenizationResult,
    subspace_slices,
)
from .trie import PrefixTrie

__version__ = "0.1.0"

__all__ = [
    "Clinc150Catalog",
    "Clinc150Provenance",
    "CodebookEstimate",
    "Dataset",
    "DiagnosticReport",
    "HONESTY_CAVEAT",
    "MODEL_ASSUMPTION",
    "PlanResult",
    "PrefixTrie",
    "ProductQuantizationTokenizer",
    "RKMeansTokenizer",
    "RandomCodeTokenizer",
    "TokenizationResult",
    "__version__",
    "adjusted_rand_index",
    "diagnose",
    "estimate_codebook",
    "generate_synthetic_embeddings",
    "hashed_tfidf_embeddings",
    "load_clinc150_catalog",
    "load_embeddings",
    "plan_codebook",
    "recommend_codebook_size",
    "run_e1_experiment",
    "subspace_slices",
]
