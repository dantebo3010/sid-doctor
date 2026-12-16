"""sid-doctor: CPU-only, stdlib-only diagnostics for generative-retrieval semantic IDs."""

from .clinc150 import (
    Clinc150Catalog,
    Clinc150Provenance,
    hashed_tfidf_embeddings,
    load_clinc150_catalog,
)
from .data import Dataset, generate_synthetic_embeddings, load_embeddings
from .diagnostics import DiagnosticReport, diagnose
from .tokenizer import RKMeansTokenizer, TokenizationResult
from .trie import PrefixTrie

__version__ = "0.1.0"

__all__ = [
    "Clinc150Catalog",
    "Clinc150Provenance",
    "Dataset",
    "DiagnosticReport",
    "PrefixTrie",
    "RKMeansTokenizer",
    "TokenizationResult",
    "__version__",
    "diagnose",
    "generate_synthetic_embeddings",
    "hashed_tfidf_embeddings",
    "load_clinc150_catalog",
    "load_embeddings",
]
