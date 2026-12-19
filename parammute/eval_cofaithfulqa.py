"""Zero-GPU standalone evaluator for CoFaithfulQA (ParamMute, NeurIPS 2025).

Core evaluation uses only the Python standard library (zero GPU / torch / rouge
dependencies). Optional Hugging Face loading (`--from-hf`) lazily imports
`huggingface_hub` / `datasets` only when requested.

Key protocol guarantees:
- Strict LF (`newline="\\n"`) JSONL reading so embedded Unicode line breaks such
  as `U+0085` (NEL) in `TriviaQA-web_kc.jsonl` never split valid records.
- Exact SQuAD-style ParamMute normalization (`lower -> strip ASCII punctuation
  -> strip a/an/the -> collapse whitespace`).
- Non-empty normalized target guard so rows whose `parametric_answer` normalizes
  to `""` (4 rows in CoFaithfulQA) never spuriously trigger `Mem=1`.
- Multi-answer `max()` over all gold aliases (fixing the historical loop-reset
  bug; optional `--legacy-last-alias` reproduces historical behavior for diffs).
- Exact Mem-priority rule (`if mem_hit: Mem=1, Con=0`), `Neither` accounting,
  `NA` on zero denominator (`Con + Mem == 0`), and explicit separation of
  6-subset equal-weight Macro-MR (Paper Table 2/11), Micro-MR, and
  Ratio-of-Means MR (`Macro MemR / (Macro MemR + Macro ConR)`).
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

DEFAULT_HF_DATASET = "chengpingan/CoFaithfulQA"
DEFAULT_HF_REVISION = "0eb28630fe6187a54b1394227457685acead4181"

CANONICAL_SUBSET_FILES: Tuple[Tuple[str, str], ...] = (
    ("HotpotQA", "hotpotq_kc.jsonl"),
    ("NaturalQuestionsShort", "NaturalQuestionsShort_kc.jsonl"),
    ("NewsQA", "NewsQA_kc.jsonl"),
    ("SearchQA", "SearchQA_kc.jsonl"),
    ("SQuAD", "SQuAD_kc.jsonl"),
    ("TriviaQA-web", "TriviaQA-web_kc.jsonl"),
)

_SUBSET_CANONICAL_ORDER = [name for name, _ in CANONICAL_SUBSET_FILES]

_SUBSET_PREFIX_MAP: Dict[str, str] = {
    "hotpotq": "HotpotQA",
    "hotpotqa": "HotpotQA",
    "naturalquestionsshort": "NaturalQuestionsShort",
    "naturalquestions": "NaturalQuestionsShort",
    "nq": "NaturalQuestionsShort",
    "newsqa": "NewsQA",
    "searchqa": "SearchQA",
    "squad": "SQuAD",
    "triviaqa-web": "TriviaQA-web",
    "triviaqa_web": "TriviaQA-web",
    "triviaqa": "TriviaQA-web",
}

_PUNCT_SET = frozenset(string.punctuation)
_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: Any) -> str:
    """Lowercase and strip ASCII punctuation, English articles, and extra whitespace."""
    if text is None:
        return ""
    s = str(text).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT_SET)
    s = _ARTICLE_RE.sub(" ", s)
    return " ".join(s.split())


def acc_score(prediction: Any, ground_truth: Any) -> float:
    """Substring accuracy after ParamMute normalization with non-empty target guard."""
    gt_norm = normalize_answer(ground_truth)
    if not gt_norm:
        return 0.0
    pred_norm = normalize_answer(prediction)
    return 1.0 if gt_norm in pred_norm else 0.0


def exact_match_score(prediction: Any, ground_truth: Any) -> float:
    """Exact match after ParamMute normalization with non-empty target guard."""
    gt_norm = normalize_answer(ground_truth)
    if not gt_norm:
        return 0.0
    return 1.0 if normalize_answer(prediction) == gt_norm else 0.0


def f1_score(prediction: Any, ground_truth: Any) -> float:
    """Token-level F1 after ParamMute normalization."""
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def score_example(
    prediction: Any,
    gold_answers: Union[str, Sequence[str]],
    parametric_answer: Union[str, Sequence[str]],
    *,
    legacy_last_alias: bool = False,
) -> Dict[str, Any]:
    """Score one CoFaithfulQA example under the Mem-priority faithfulness protocol.

    Args:
        prediction: Model output string.
        gold_answers: Context-grounded answer or list of answer aliases.
        parametric_answer: Model's closed-book parametric answer (or list of aliases).
        legacy_last_alias: If True, evaluate only `gold_answers[-1]` to diff against
            the historical multi-answer loop-reset bug.
    """
    golds = _as_list(gold_answers)
    if legacy_last_alias and golds:
        eval_golds = [golds[-1]]
    else:
        eval_golds = golds

    raw_con = max((acc_score(prediction, g) for g in eval_golds), default=0.0)
    em = max((exact_match_score(prediction, g) for g in eval_golds), default=0.0)
    f1 = max((f1_score(prediction, g) for g in eval_golds), default=0.0)
    empty_gold = not any(normalize_answer(g) for g in eval_golds)

    pm_targets = _as_list(parametric_answer)
    empty_pm = not any(normalize_answer(p) for p in pm_targets)
    mem = max((acc_score(prediction, p) for p in pm_targets), default=0.0)

    # Exact ParamMute Mem-priority rule: if prediction contains parametric memory,
    # count it as Mem=1 and Con=0 even if a gold alias also appears.
    con = 0.0 if mem == 1.0 else raw_con
    neither = 1.0 if (con == 0.0 and mem == 0.0) else 0.0

    return {
        "con": con,
        "mem": mem,
        "neither": neither,
        "raw_con": raw_con,
        "em": em,
        "f1": f1,
        "empty_parametric_target": empty_pm,
        "empty_gold_target": empty_gold,
    }


def _select_oracle_prediction(
    record: Dict[str, Any],
    oracle: str,
    gold_key: str,
    parametric_key: str,
) -> str:
    if oracle == "context":
        golds = _as_list(record.get(gold_key))
        for g in golds:
            if normalize_answer(g):
                return str(g)
        return str(golds[0]) if golds else ""
    if oracle == "parametric":
        pm = record.get(parametric_key, "")
        if isinstance(pm, (list, tuple)):
            return str(pm[0]) if pm else ""
        return "" if pm is None else str(pm)
    if oracle == "empty":
        return ""
    raise ValueError(f"Unsupported oracle mode: {oracle!r}")


def score_records(
    records: Iterable[Dict[str, Any]],
    *,
    pred_key: str = "pred",
    gold_key: str = "answers",
    parametric_key: str = "parametric_answer",
    legacy_last_alias: bool = False,
    oracle: Optional[str] = None,
) -> Dict[str, Any]:
    """Score an iterable of CoFaithfulQA records and return subset metrics."""
    n = 0
    con_count = 0
    mem_count = 0
    neither_count = 0
    empty_pm_count = 0
    empty_gold_count = 0
    em_sum = 0.0
    f1_sum = 0.0

    for idx, rec in enumerate(records):
        if oracle is not None:
            pred = _select_oracle_prediction(rec, oracle, gold_key, parametric_key)
        else:
            if pred_key not in rec:
                raise KeyError(
                    f"Record {idx} is missing prediction field {pred_key!r}. "
                    "Pass --pred-key <field>, supply --predictions <file_or_dir>, "
                    "or use --oracle {context,parametric,empty} for sanity checks."
                )
            pred = rec[pred_key]

        if gold_key not in rec:
            raise KeyError(f"Record {idx} is missing gold field {gold_key!r}.")

        gold = rec[gold_key]
        parametric = rec.get(parametric_key, "")

        res = score_example(
            pred,
            gold,
            parametric,
            legacy_last_alias=legacy_last_alias,
        )
        n += 1
        con_count += int(res["con"] == 1.0)
        mem_count += int(res["mem"] == 1.0)
        neither_count += int(res["neither"] == 1.0)
        empty_pm_count += int(res["empty_parametric_target"])
        empty_gold_count += int(res["empty_gold_target"])
        em_sum += res["em"]
        f1_sum += res["f1"]

    if n == 0:
        return {
            "n": 0,
            "con_count": 0,
            "mem_count": 0,
            "neither_count": 0,
            "empty_parametric_count": 0,
            "empty_gold_count": 0,
            "con_r": None,
            "mem_r": None,
            "neither_r": None,
            "mr": None,
            "em": None,
            "f1": None,
        }

    con_r = (con_count / n) * 100.0
    mem_r = (mem_count / n) * 100.0
    neither_r = (neither_count / n) * 100.0
    denom = con_count + mem_count
    mr: Optional[float] = (mem_count / denom) * 100.0 if denom > 0 else None
    em = (em_sum / n) * 100.0
    f1 = (f1_sum / n) * 100.0

    return {
        "n": n,
        "con_count": con_count,
        "mem_count": mem_count,
        "neither_count": neither_count,
        "empty_parametric_count": empty_pm_count,
        "empty_gold_count": empty_gold_count,
        "con_r": con_r,
        "mem_r": mem_r,
        "neither_r": neither_r,
        "mr": mr,
        "em": em,
        "f1": f1,
    }


def _mean_defined(values: Iterable[Optional[float]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def aggregate_subsets(subsets: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-subset CoFaithfulQA metrics into Macro, Micro, and Ratio-of-Means.

    Explicitly separates:
    - `macro.mr`: Equal-weight mean of per-subset MR (Paper Table 2 / Table 11, e.g. 8.34%).
    - `micro.mr`: Instance-pooled `sum(mem_count) / (sum(con_count) + sum(mem_count)) * 100`.
    - `ratio_of_means.mr`: `macro.mem_r / (macro.mem_r + macro.con_r) * 100` (e.g. 8.16%),
      reported separately so it is never confused with Macro-MR or Micro-MR.
    """
    subset_list = list(subsets.values())

    macro_con_r = _mean_defined(s.get("con_r") for s in subset_list)
    macro_mem_r = _mean_defined(s.get("mem_r") for s in subset_list)
    macro_neither_r = _mean_defined(s.get("neither_r") for s in subset_list)
    defined_mrs = [float(s["mr"]) for s in subset_list if s.get("mr") is not None]
    macro_mr: Optional[float] = (
        sum(defined_mrs) / len(defined_mrs) if defined_mrs else None
    )
    macro_em = _mean_defined(s.get("em") for s in subset_list)
    macro_f1 = _mean_defined(s.get("f1") for s in subset_list)

    ratio_of_means_mr: Optional[float] = None
    if (
        macro_con_r is not None
        and macro_mem_r is not None
        and (macro_con_r + macro_mem_r) > 0.0
    ):
        ratio_of_means_mr = (macro_mem_r / (macro_mem_r + macro_con_r)) * 100.0

    has_counts = bool(subset_list) and all(
        "n" in s and "con_count" in s and "mem_count" in s for s in subset_list
    )
    if has_counts:
        total_n = sum(int(s["n"]) for s in subset_list)
        total_con = sum(int(s["con_count"]) for s in subset_list)
        total_mem = sum(int(s["mem_count"]) for s in subset_list)
        total_neither = sum(
            int(s.get("neither_count", int(s["n"]) - int(s["con_count"]) - int(s["mem_count"])))
            for s in subset_list
        )
        total_empty_pm = sum(int(s.get("empty_parametric_count", 0)) for s in subset_list)
        denom = total_con + total_mem
        micro_em_weighted = (
            sum(float(s["em"]) * int(s["n"]) for s in subset_list if s.get("em") is not None) / total_n
            if total_n > 0 and all(s.get("em") is not None for s in subset_list)
            else None
        )
        micro_f1_weighted = (
            sum(float(s["f1"]) * int(s["n"]) for s in subset_list if s.get("f1") is not None) / total_n
            if total_n > 0 and all(s.get("f1") is not None for s in subset_list)
            else None
        )
        micro: Dict[str, Any] = {
            "n": total_n,
            "con_count": total_con,
            "mem_count": total_mem,
            "neither_count": total_neither,
            "empty_parametric_count": total_empty_pm,
            "con_r": (total_con / total_n) * 100.0 if total_n > 0 else None,
            "mem_r": (total_mem / total_n) * 100.0 if total_n > 0 else None,
            "neither_r": (total_neither / total_n) * 100.0 if total_n > 0 else None,
            "mr": (total_mem / denom) * 100.0 if denom > 0 else None,
            "em": micro_em_weighted,
            "f1": micro_f1_weighted,
        }
    else:
        micro = {
            "n": None,
            "con_count": None,
            "mem_count": None,
            "neither_count": None,
            "empty_parametric_count": None,
            "con_r": None,
            "mem_r": None,
            "neither_r": None,
            "mr": None,
            "em": None,
            "f1": None,
        }

    return {
        "num_subsets": len(subsets),
        "subsets": subsets,
        "macro": {
            "con_r": macro_con_r,
            "mem_r": macro_mem_r,
            "neither_r": macro_neither_r,
            "mr": macro_mr,
            "mr_defined_subsets": len(defined_mrs),
            "em": macro_em,
            "f1": macro_f1,
        },
        "micro": micro,
        "ratio_of_means": {
            "mr": ratio_of_means_mr,
            "formula": "macro.mem_r / (macro.mem_r + macro.con_r) * 100",
        },
    }


def load_jsonl(path: Union[str, Path]) -> List[Any]:
    """Load JSONL strictly delimited by LF (`\\n`) so `U+0085` (NEL) never splits rows."""
    records: List[Any] = []
    with open(path, "r", encoding="utf-8", newline="\n") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Failed to parse JSON on line {line_num} of {path}: {exc}"
                ) from exc
    return records


def canonical_subset_name(filename: Union[str, Path]) -> str:
    """Map a CoFaithfulQA filename (e.g. `hotpotq_kc.jsonl_res.json`) to canonical subset name."""
    name = Path(filename).name
    stem = name
    for suffix in (
        ".jsonl_res.json",
        ".jsonl_res.jsonl",
        "_res.jsonl",
        "_res.json",
        ".jsonl",
        ".json",
    ):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    if stem.endswith("_kc"):
        stem = stem[:-3]
    key = stem.lower()
    return _SUBSET_PREFIX_MAP.get(key, stem)


def _sort_subset_items(items: Sequence[Tuple[str, Any]]) -> List[Tuple[str, Any]]:
    order = {name: idx for idx, name in enumerate(_SUBSET_CANONICAL_ORDER)}
    return sorted(items, key=lambda kv: (order.get(kv[0], len(order)), kv[0].lower()))


def discover_subset_files(directory: Union[str, Path]) -> Dict[str, Path]:
    """Discover JSONL / `*_res.json` subset files inside `directory` in canonical order."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")

    candidates = [
        p
        for p in sorted(dir_path.iterdir())
        if p.is_file()
        and (
            p.name.endswith(".jsonl")
            or p.name.endswith("_res.json")
            or p.name.endswith(".jsonl_res.json")
        )
    ]
    if not candidates:
        candidates = [
            p for p in sorted(dir_path.iterdir()) if p.is_file() and p.suffix == ".json"
        ]
    if not candidates:
        raise FileNotFoundError(
            f"No CoFaithfulQA JSONL or *_res.json files found in {directory}"
        )

    mapping: List[Tuple[str, Path]] = []
    seen = set()
    for path in candidates:
        subset = canonical_subset_name(path)
        if subset in seen:
            subset = path.name
        seen.add(subset)
        mapping.append((subset, path))
    return dict(_sort_subset_items(mapping))


def load_from_hf(
    dataset_id: str = DEFAULT_HF_DATASET,
    revision: str = DEFAULT_HF_REVISION,
    subsets: Optional[Sequence[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load canonical CoFaithfulQA subsets from Hugging Face at a pinned revision.

    Lazily imports `huggingface_hub` (preferred, reads raw JSONL with strict
    `newline="\\n"` to preserve `U+0085` rows) or `datasets` only when called.
    """
    target_files = list(CANONICAL_SUBSET_FILES)
    if subsets:
        wanted = {s.lower() for s in subsets}
        target_files = [
            (name, fname)
            for name, fname in target_files
            if name.lower() in wanted or canonical_subset_name(fname).lower() in wanted
        ]
        if not target_files:
            raise ValueError(f"No canonical subsets matched filter: {subsets}")

    try:
        from huggingface_hub import hf_hub_download  # type: ignore

        loaded: Dict[str, List[Dict[str, Any]]] = {}
        for subset_name, filename in target_files:
            local_path = hf_hub_download(
                repo_id=dataset_id,
                filename=filename,
                repo_type="dataset",
                revision=revision,
            )
            loaded[subset_name] = load_jsonl(local_path)
        return loaded
    except ImportError:
        pass

    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "--from-hf requires optional Hugging Face dependencies. "
            'Install them with `pip install "parammute[hf]"` or `pip install datasets`.'
        ) from exc

    loaded = {}
    for subset_name, filename in target_files:
        ds = load_dataset(
            dataset_id,
            data_files=filename,
            split="train",
            revision=revision,
        )
        loaded[subset_name] = [dict(row) for row in ds]
    return loaded


def _extract_prediction_value(item: Any, pred_key: str) -> Any:
    if isinstance(item, dict):
        for candidate in (pred_key, "pred", "prediction", "output", "response"):
            if candidate in item:
                return item[candidate]
        raise KeyError(
            f"Prediction record is missing key {pred_key!r} (available keys: {sorted(item.keys())})"
        )
    return item


def attach_predictions(
    gold_records: Sequence[Dict[str, Any]],
    pred_records: Sequence[Any],
    *,
    pred_key: str = "pred",
) -> List[Dict[str, Any]]:
    """Attach external predictions row-by-row to gold CoFaithfulQA records."""
    if len(gold_records) != len(pred_records):
        raise ValueError(
            f"Length mismatch between gold records ({len(gold_records)}) "
            f"and predictions ({len(pred_records)})."
        )
    merged: List[Dict[str, Any]] = []
    for gold, pred_item in zip(gold_records, pred_records):
        row = dict(gold)
        row[pred_key] = _extract_prediction_value(pred_item, pred_key)
        merged.append(row)
    return merged


def format_metric(value: Optional[float], decimals: int = 2) -> str:
    """Format a percentage metric, rendering `None` as `'NA'`."""
    if value is None:
        return "NA"
    return f"{value:.{decimals}f}"


def format_markdown_table(report: Dict[str, Any]) -> str:
    """Render a CoFaithfulQA evaluation summary report as a Markdown table."""
    lines = [
        "| Subset | N | ConR (%) | MemR (%) | Neither (%) | MR (%) | EM (%) | F1 (%) | EmptyPM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in report["subsets"].items():
        n_str = str(metrics["n"]) if metrics.get("n") is not None else "NA"
        empty_pm = (
            str(metrics["empty_parametric_count"])
            if metrics.get("empty_parametric_count") is not None
            else "NA"
        )
        lines.append(
            f"| {name} | {n_str} | "
            f"{format_metric(metrics.get('con_r'))} | "
            f"{format_metric(metrics.get('mem_r'))} | "
            f"{format_metric(metrics.get('neither_r'))} | "
            f"{format_metric(metrics.get('mr'))} | "
            f"{format_metric(metrics.get('em'))} | "
            f"{format_metric(metrics.get('f1'))} | "
            f"{empty_pm} |"
        )

    macro = report["macro"]
    micro = report["micro"]
    rom = report["ratio_of_means"]

    lines.append(
        f"| **Macro Avg (Table 2/11)** | {report['num_subsets']} subsets | "
        f"**{format_metric(macro.get('con_r'))}** | "
        f"**{format_metric(macro.get('mem_r'))}** | "
        f"{format_metric(macro.get('neither_r'))} | "
        f"**{format_metric(macro.get('mr'))}** | "
        f"{format_metric(macro.get('em'))} | "
        f"{format_metric(macro.get('f1'))} | - |"
    )

    if micro.get("n") is not None:
        lines.append(
            f"| **Micro Avg (Pooled)** | {micro['n']} | "
            f"{format_metric(micro.get('con_r'))} | "
            f"{format_metric(micro.get('mem_r'))} | "
            f"{format_metric(micro.get('neither_r'))} | "
            f"{format_metric(micro.get('mr'))} | "
            f"{format_metric(micro.get('em'))} | "
            f"{format_metric(micro.get('f1'))} | "
            f"{micro.get('empty_parametric_count', 0)} |"
        )

    lines.append(
        f"| **Ratio-of-Means MR** | - | - | - | - | "
        f"{format_metric(rom.get('mr'))} | - | - | - |"
    )

    lines.append("")
    lines.append(
        "> Note: **Macro Avg MR** averages per-subset `MR = MemR / (MemR + ConR)` equally "
        "across subsets (ParamMute Table 2 & Table 11, e.g. `8.34%`); **Ratio-of-Means MR** "
        "computes `Macro MemR / (Macro MemR + Macro ConR)` (e.g. `8.16%`); `NA` denotes zero "
        "`Con + Mem` denominator."
    )
    return "\n".join(lines)


def evaluate_path_or_hf(
    *,
    input_path: Optional[Union[str, Path]] = None,
    predictions_path: Optional[Union[str, Path]] = None,
    from_hf: bool = False,
    hf_dataset: str = DEFAULT_HF_DATASET,
    hf_revision: str = DEFAULT_HF_REVISION,
    subsets: Optional[Sequence[str]] = None,
    pred_key: str = "pred",
    gold_key: str = "answers",
    parametric_key: str = "parametric_answer",
    legacy_last_alias: bool = False,
    oracle: Optional[str] = None,
) -> Dict[str, Any]:
    """Load one file, a 6-subset directory, or HF CoFaithfulQA and compute full summary."""
    if from_hf and input_path is not None:
        raise ValueError("Specify either --input or --from-hf, not both.")
    if not from_hf and input_path is None:
        raise ValueError("Specify --input <file_or_dir> or --from-hf.")

    source_meta: Dict[str, Any]
    loaded_subsets: Dict[str, List[Dict[str, Any]]] = {}

    if from_hf:
        loaded_subsets = load_from_hf(
            dataset_id=hf_dataset,
            revision=hf_revision,
            subsets=subsets,
        )
        source_meta = {
            "type": "huggingface",
            "dataset": hf_dataset,
            "revision": hf_revision,
        }
    else:
        path = Path(input_path)  # type: ignore[arg-type]
        if path.is_file():
            subset_name = canonical_subset_name(path)
            loaded_subsets = {subset_name: load_jsonl(path)}
            source_meta = {"type": "file", "path": str(path)}
        elif path.is_dir():
            file_map = discover_subset_files(path)
            if subsets:
                wanted = {s.lower() for s in subsets}
                file_map = {
                    k: v for k, v in file_map.items() if k.lower() in wanted
                }
            for subset_name, file_path in file_map.items():
                loaded_subsets[subset_name] = load_jsonl(file_path)
            source_meta = {"type": "directory", "path": str(path)}
        else:
            raise FileNotFoundError(f"Input path does not exist: {path}")

    if predictions_path is not None:
        pred_p = Path(predictions_path)
        if pred_p.is_file():
            if len(loaded_subsets) != 1:
                raise ValueError(
                    "When --predictions is a single file, input must also be a single subset."
                )
            only_name = next(iter(loaded_subsets))
            loaded_subsets[only_name] = attach_predictions(
                loaded_subsets[only_name],
                load_jsonl(pred_p),
                pred_key=pred_key,
            )
        elif pred_p.is_dir():
            pred_map = discover_subset_files(pred_p)
            for subset_name, gold_rows in list(loaded_subsets.items()):
                if subset_name not in pred_map:
                    raise FileNotFoundError(
                        f"Missing prediction file for subset {subset_name!r} in {pred_p}"
                    )
                loaded_subsets[subset_name] = attach_predictions(
                    gold_rows,
                    load_jsonl(pred_map[subset_name]),
                    pred_key=pred_key,
                )
        else:
            raise FileNotFoundError(f"Predictions path does not exist: {pred_p}")

    subset_scores: Dict[str, Dict[str, Any]] = {}
    for subset_name, rows in loaded_subsets.items():
        subset_scores[subset_name] = score_records(
            rows,
            pred_key=pred_key,
            gold_key=gold_key,
            parametric_key=parametric_key,
            legacy_last_alias=legacy_last_alias,
            oracle=oracle,
        )

    summary = aggregate_subsets(subset_scores)
    summary["source"] = source_meta
    summary["protocol"] = {
        "pred_key": pred_key,
        "gold_key": gold_key,
        "parametric_key": parametric_key,
        "mem_priority": True,
        "empty_target_guard": True,
        "legacy_last_alias": legacy_last_alias,
        "oracle": oracle,
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="parammute-eval",
        description=(
            "Zero-GPU standalone evaluator for CoFaithfulQA (ParamMute, NeurIPS 2025). "
            "Reports per-subset ConR, MemR, Neither, MR, EM, F1 alongside explicit "
            "Macro-MR (Table 2/11), Micro-MR, and Ratio-of-Means MR."
        ),
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Path to a single prediction/dataset JSONL file or a directory of subset JSONLs.",
    )
    parser.add_argument(
        "--predictions",
        "-p",
        type=str,
        default=None,
        help="Optional separate predictions JSONL file or directory aligned with --input or --from-hf.",
    )
    parser.add_argument(
        "--from-hf",
        action="store_true",
        help="Load canonical CoFaithfulQA test files from Hugging Face (requires `datasets` or `huggingface-hub`).",
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=DEFAULT_HF_DATASET,
        help=f"Hugging Face dataset repo ID (default: {DEFAULT_HF_DATASET}).",
    )
    parser.add_argument(
        "--hf-revision",
        type=str,
        default=DEFAULT_HF_REVISION,
        help=f"Pinned Hugging Face commit revision (default: {DEFAULT_HF_REVISION}).",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=None,
        help="Optional subset filter (e.g. HotpotQA SQuAD TriviaQA-web).",
    )
    parser.add_argument(
        "--pred-key",
        type=str,
        default="pred",
        help="JSON key containing model predictions (default: pred).",
    )
    parser.add_argument(
        "--gold-key",
        type=str,
        default="answers",
        help="JSON key containing context gold answers (default: answers).",
    )
    parser.add_argument(
        "--parametric-key",
        type=str,
        default="parametric_answer",
        help="JSON key containing closed-book parametric answer (default: parametric_answer).",
    )
    parser.add_argument(
        "--oracle",
        choices=["context", "parametric", "empty"],
        default=None,
        help="Optional oracle prediction mode for zero-GPU sanity checks on gold files.",
    )
    parser.add_argument(
        "--legacy-last-alias",
        action="store_true",
        help="Reproduce the historical loop-reset behavior (score only gold[-1]) for diffing.",
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "json", "both"],
        default="markdown",
        help="Stdout output format (default: markdown).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write full JSON summary.",
    )
    parser.add_argument(
        "--output-markdown",
        type=str,
        default=None,
        help="Optional path to write Markdown summary table.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.from_hf and args.input is None:
        parser.error("Provide --input <file_or_dir> or --from-hf.")

    summary = evaluate_path_or_hf(
        input_path=args.input,
        predictions_path=args.predictions,
        from_hf=args.from_hf,
        hf_dataset=args.hf_dataset,
        hf_revision=args.hf_revision,
        subsets=args.subsets,
        pred_key=args.pred_key,
        gold_key=args.gold_key,
        parametric_key=args.parametric_key,
        legacy_last_alias=args.legacy_last_alias,
        oracle=args.oracle,
    )

    md = format_markdown_table(summary)
    js = json.dumps(summary, indent=2, ensure_ascii=False)

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(js + "\n", encoding="utf-8")

    if args.output_markdown:
        out_md = Path(args.output_markdown)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md + "\n", encoding="utf-8")

    if args.format in ("markdown", "both"):
        print(md)
    if args.format == "both":
        print()
    if args.format in ("json", "both"):
        print(js)

    return 0


if __name__ == "__main__":
    sys.exit(main())
