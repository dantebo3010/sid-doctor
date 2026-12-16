"""sid-doctor: CPU-only, stdlib-only diagnostics for generative-retrieval semantic IDs."""

from .audit import (
    AuditReport,
    CompareReport,
    FileSummary,
    LevelAudit,
    PairRetention,
    PrefixAri,
    PrefixAudit,
    audit_sids,
    compare_sids,
    compute_pair_retention,
)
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
from .data import (
    Dataset,
    apply_item_ids,
    generate_synthetic_embeddings,
    load_embeddings,
    load_item_ids,
)
from .diagnostics import DiagnosticReport, diagnose
from .repair import RepairReport, repair_sid_file, repair_sids, validate_repair_output_path
from .sidfiles import MAX_SID_ITEMS, SidCatalog, export_sids_jsonl, load_sids, parse_code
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
    "AuditReport",
    "Clinc150Catalog",
    "Clinc150Provenance",
    "CodebookEstimate",
    "CompareReport",
    "Dataset",
    "DiagnosticReport",
    "FileSummary",
    "HONESTY_CAVEAT",
    "LevelAudit",
    "MAX_SID_ITEMS",
    "MODEL_ASSUMPTION",
    "PairRetention",
    "PlanResult",
    "PrefixAri",
    "PrefixAudit",
    "PrefixTrie",
    "ProductQuantizationTokenizer",
    "RKMeansTokenizer",
    "RandomCodeTokenizer",
    "RepairReport",
    "SidCatalog",
    "TokenizationResult",
    "__version__",
    "adjusted_rand_index",
    "apply_item_ids",
    "audit_sids",
    "compare_sids",
    "compute_pair_retention",
    "diagnose",
    "estimate_codebook",
    "export_sids_jsonl",
    "generate_synthetic_embeddings",
    "hashed_tfidf_embeddings",
    "load_clinc150_catalog",
    "load_embeddings",
    "load_item_ids",
    "load_sids",
    "parse_code",
    "plan_codebook",
    "recommend_codebook_size",
    "repair_sid_file",
    "repair_sids",
    "run_e1_experiment",
    "subspace_slices",
    "validate_repair_output_path",
]
