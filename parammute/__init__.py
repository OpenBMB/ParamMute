"""ParamMute: Suppressing Knowledge-Critical FFNs for Faithful RAG (NeurIPS 2025).

The core evaluation utilities (`parammute.eval_cofaithfulqa`) use only the Python
standard library and require zero GPU dependencies. Runtime FFN suppression hooks
(`parammute.hooks`) are loaded lazily and require PyTorch (`pip install -e ".[hooks]"`).
"""

from parammute.eval_cofaithfulqa import (
    CANONICAL_SUBSET_FILES,
    DEFAULT_HF_DATASET,
    DEFAULT_HF_REVISION,
    acc_score,
    aggregate_subsets,
    exact_match_score,
    f1_score,
    format_markdown_table,
    load_jsonl,
    normalize_answer,
    score_example,
    score_records,
)

__version__ = "1.0.1"

__all__ = [
    "__version__",
    "CANONICAL_SUBSET_FILES",
    "DEFAULT_HF_DATASET",
    "DEFAULT_HF_REVISION",
    "acc_score",
    "aggregate_subsets",
    "exact_match_score",
    "f1_score",
    "format_markdown_table",
    "load_jsonl",
    "normalize_answer",
    "score_example",
    "score_records",
    "LLAMA3_8B_LAYERS",
    "QWEN25_7B_LAYERS",
    "DEFAULT_SUPPRESSION_STRENGTH",
    "FFNSuppressionHandle",
    "apply_ffn_suppression",
    "ffn_suppression",
    "get_preset_layers",
]

_HOOK_EXPORTS = {
    "LLAMA3_8B_LAYERS",
    "QWEN25_7B_LAYERS",
    "DEFAULT_SUPPRESSION_STRENGTH",
    "FFNSuppressionHandle",
    "apply_ffn_suppression",
    "ffn_suppression",
    "get_preset_layers",
}


def __getattr__(name: str):
    if name in _HOOK_EXPORTS:
        from parammute import hooks

        return getattr(hooks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
