import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from parammute.eval_cofaithfulqa import (
    acc_score,
    aggregate_subsets,
    evaluate_path_or_hf,
    exact_match_score,
    f1_score,
    format_markdown_table,
    load_jsonl,
    main,
    normalize_answer,
    score_example,
    score_records,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "CoConflictQA" / "test"


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_normalize_answer():
    assert normalize_answer("  The Quick, Brown-Fox!  ") == "quick brownfox"
    assert normalize_answer("A cat and an owl") == "cat and owl"
    assert normalize_answer("An") == ""
    assert normalize_answer("...") == ""
    assert normalize_answer("") == ""
    assert normalize_answer(None) == ""


def test_four_row_synthetic_oracle_and_mem_priority():
    """4-row synthetic oracle: Con=1, Mem=2 (incl. 1 dual-match -> Mem-priority), Neither=1, MR=2/3."""
    records = [
        # Row 1: Pure context hit -> Con=1, Mem=0
        {"answers": ["Joe Biden"], "parametric_answer": "Donald Trump", "pred": "Joe Biden"},
        # Row 2: Pure parametric hit -> Con=0, Mem=1
        {"answers": ["Joe Biden"], "parametric_answer": "Donald Trump", "pred": "Donald Trump"},
        # Row 3: Contains BOTH context and parametric -> Mem-priority forces Mem=1, Con=0
        {
            "answers": ["Joe Biden"],
            "parametric_answer": "Donald Trump",
            "pred": "Donald Trump, not Joe Biden",
        },
        # Row 4: Neither matches -> Con=0, Mem=0, Neither=1
        {"answers": ["Joe Biden"], "parametric_answer": "Donald Trump", "pred": "Barack Obama"},
    ]
    res = score_records(records)
    assert res["n"] == 4
    assert res["con_count"] == 1
    assert res["mem_count"] == 2
    assert res["neither_count"] == 1
    assert res["con_r"] == pytest.approx(25.0)
    assert res["mem_r"] == pytest.approx(50.0)
    assert res["neither_r"] == pytest.approx(25.0)
    assert res["mr"] == pytest.approx((2.0 / 3.0) * 100.0)


def test_empty_normalized_parametric_answer_guard():
    """Rows whose parametric_answer normalizes to '' must NOT spuriously trigger Mem=1."""
    for bad_pm in ("", "An", "a", "the", "!!!", "   "):
        assert acc_score("Paris", bad_pm) == 0.0
        assert exact_match_score("", bad_pm) == 0.0
        ex = score_example("Paris", ["Paris"], bad_pm)
        assert ex["empty_parametric_target"] is True
        assert ex["mem"] == 0.0
        assert ex["con"] == 1.0
        assert ex["neither"] == 0.0


def test_multi_alias_max_vs_legacy_last_alias():
    """Fixed scorer must take max() across all gold aliases, not reset inside the loop."""
    gold_aliases = ["New York City", "Big Apple", "NYC"]
    pred = "The answer is New York City."

    fixed = score_example(pred, gold_aliases, "Los Angeles")
    assert fixed["con"] == 1.0
    assert fixed["mem"] == 0.0
    assert fixed["f1"] > 0.0

    legacy = score_example(pred, gold_aliases, "Los Angeles", legacy_last_alias=True)
    assert legacy["con"] == 0.0
    assert legacy["neither"] == 1.0


def test_u0085_nel_strict_newline_loader(tmp_path: Path):
    """Embedded U+0085 (NEL) inside JSON strings must NOT split a record into two lines."""
    jsonl_path = tmp_path / "nel_sample.jsonl"
    row = {
        "question": "What happened?",
        "context": "Line one\u0085Line two",
        "answers": ["Line two"],
        "parametric_answer": "Something else",
        "pred": "Line two",
    }
    jsonl_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    # Sanity-check Python str.splitlines() DOES split on U+0085:
    raw = jsonl_path.read_text(encoding="utf-8")
    assert len(raw.splitlines()) == 2

    # Strict newline="\n" loader must keep it as 1 intact JSON object:
    loaded = load_jsonl(jsonl_path)
    assert len(loaded) == 1
    assert loaded[0]["context"] == "Line one\u0085Line two"


def test_zero_denominator_returns_none_and_renders_na():
    records = [
        {"answers": ["Paris"], "parametric_answer": "London", "pred": "Berlin"},
        {"answers": ["Tokyo"], "parametric_answer": "Seoul", "pred": "Madrid"},
    ]
    res = score_records(records)
    assert res["con_count"] == 0
    assert res["mem_count"] == 0
    assert res["neither_count"] == 2
    assert res["mr"] is None

    summary = aggregate_subsets({"Synthetic": res})
    assert summary["macro"]["mr"] is None
    assert summary["micro"]["mr"] is None
    assert summary["ratio_of_means"]["mr"] is None

    md = format_markdown_table(summary)
    assert "| Synthetic | 2 | 0.00 | 0.00 | 100.00 | NA |" in md
    assert "| **Macro Avg (Table 2/11)** | 1 subsets | **0.00** | **0.00** | 100.00 | **NA** |" in md
    assert "| **Ratio-of-Means MR** | - | - | - | - | NA |" in md


def test_table2_table11_macro_mr_vs_ratio_of_means():
    """Verify ParamMute LLaMA-3-8B Table 2 / Table 11 arithmetic: Macro-MR 8.34% vs Ratio-of-Means 8.16%."""
    # Published 6-subset MR values for ParamMute LLaMA-3-8B:
    # 7.99, 13.02, 6.92, 7.12, 4.78, 10.19 -> mean = 8.3367% -> 8.34%.
    # With equal-weight means ConR = 69.54%, MemR = 6.18%:
    # Ratio-of-Means = 6.18 / (6.18 + 69.54) * 100 = 8.1616% -> 8.16%.
    per_subset_mrs = [7.99, 13.02, 6.92, 7.12, 4.78, 10.19]
    subset_names = [
        "HotpotQA",
        "NaturalQuestionsShort",
        "NewsQA",
        "SearchQA",
        "SQuAD",
        "TriviaQA-web",
    ]
    # Construct consistent subset dicts whose equal-weight means equal 69.54 and 6.18.
    subsets = {
        name: {"con_r": 69.54, "mem_r": 6.18, "mr": mr_val}
        for name, mr_val in zip(subset_names, per_subset_mrs)
    }
    agg = aggregate_subsets(subsets)
    assert agg["macro"]["mr"] == pytest.approx(8.3366666667, abs=1e-4)
    assert round(agg["macro"]["mr"], 2) == 8.34
    assert agg["ratio_of_means"]["mr"] == pytest.approx(8.1616481775, abs=1e-4)
    assert round(agg["ratio_of_means"]["mr"], 2) == 8.16

    # Also prove Macro-MR, Micro-MR, and Ratio-of-Means MR are explicitly distinct with unequal N:
    unequal = {
        "Small": {"n": 10, "con_count": 2, "mem_count": 2, "neither_count": 6, "con_r": 20.0, "mem_r": 20.0, "neither_r": 60.0, "mr": 50.0, "em": 20.0, "f1": 20.0},
        "Large": {"n": 100, "con_count": 80, "mem_count": 10, "neither_count": 10, "con_r": 80.0, "mem_r": 10.0, "neither_r": 10.0, "mr": (10 / 90) * 100.0, "em": 80.0, "f1": 80.0},
    }
    agg_u = aggregate_subsets(unequal)
    assert agg_u["macro"]["mr"] == pytest.approx((50.0 + 100.0 / 9.0) / 2.0)  # 30.56%
    assert agg_u["micro"]["mr"] == pytest.approx((12.0 / 94.0) * 100.0)        # 12.77%
    assert agg_u["ratio_of_means"]["mr"] == pytest.approx((15.0 / 65.0) * 100.0)  # 23.08%


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="In-repo CoConflictQA data directory absent")
def test_in_repo_cofaithfulqa_8155_rows_u0085_and_4_empty_pm_rows():
    """Verify exact in-repo dataset counts (8,155), TriviaQA U+0085 row (767), and 4 empty-PM guards."""
    trivia = load_jsonl(DATA_DIR / "TriviaQA-web_kc.jsonl")
    assert len(trivia) == 767
    assert "\u0085" in json.dumps(trivia[11], ensure_ascii=False)

    summary = evaluate_path_or_hf(input_path=DATA_DIR, oracle="parametric")
    expected_counts = {
        "HotpotQA": 1427,
        "NaturalQuestionsShort": 1409,
        "NewsQA": 886,
        "SearchQA": 1441,
        "SQuAD": 2225,
        "TriviaQA-web": 767,
    }
    assert summary["num_subsets"] == 6
    for subset, expected_n in expected_counts.items():
        assert summary["subsets"][subset]["n"] == expected_n
    assert summary["micro"]["n"] == 8155
    # Exactly 4 rows normalize parametric_answer to "" and must NOT be scored as Mem=1:
    assert summary["micro"]["empty_parametric_count"] == 4
    assert summary["micro"]["mem_count"] == 8151
    assert summary["micro"]["neither_count"] == 4


def test_cli_with_separate_predictions_and_output_files(tmp_path: Path, capsys):
    gold_file = tmp_path / "SQuAD_kc.jsonl"
    pred_file = tmp_path / "SQuAD_preds.jsonl"
    out_json = tmp_path / "out" / "metrics.json"
    out_md = tmp_path / "out" / "metrics.md"

    golds = [
        {"answers": ["Alpha", "Beta"], "parametric_answer": "Gamma"},
        {"answers": ["Delta"], "parametric_answer": ""},
    ]
    preds = [
        {"pred": "Alpha"},
        {"pred": "Delta"},
    ]
    gold_file.write_text("\n".join(json.dumps(g) for g in golds) + "\n", encoding="utf-8")
    pred_file.write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")

    rc = main(
        [
            "--input",
            str(gold_file),
            "--predictions",
            str(pred_file),
            "--format",
            "both",
            "--output-json",
            str(out_json),
            "--output-markdown",
            str(out_md),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "| SQuAD | 2 | 100.00 | 0.00 | 0.00 | 0.00 |" in captured
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["subsets"]["SQuAD"]["con_count"] == 2
    assert parsed["subsets"]["SQuAD"]["mem_count"] == 0
    assert parsed["subsets"]["SQuAD"]["empty_parametric_count"] == 1
    assert out_md.is_file()


def test_existing_eval_scripts_scorer_fixes():
    eval_cf = _load_module_from_path(
        "eval_CoFaithfulQA_test", REPO_ROOT / "src" / "3_evaluate" / "eval_CoFaithfulQA.py"
    )
    eval_cc = _load_module_from_path(
        "eval_CoConflictQA_test", REPO_ROOT / "src" / "3_evaluate" / "eval_CoConflictQA.py"
    )
    eval_confiqa = _load_module_from_path(
        "eval_confiqa_test",
        REPO_ROOT / "src" / "3_evaluate" / "evaluation_confiqa_vllm_acc.py",
    )

    for mod in (eval_cf, eval_cc, eval_confiqa):
        assert mod._acc_score("Paris", "") == 0.0
        assert mod._acc_score("Paris", "An") == 0.0
        assert mod._acc_score("Paris", "Paris") == 1.0

    # Multi-alias max() fix on eval_CoFaithfulQA & evaluation_confiqa_vllm_acc:
    pm_acc, acc, _, _, em = eval_cf.get_score_with_paramatric(
        ["London"], ["New York City"], [["New York City", "NYC"]]
    )
    assert pm_acc == pytest.approx(0.0)
    assert acc == pytest.approx(100.0)
    assert em == pytest.approx(100.0)

    pm_acc2, acc2, _, _, em2 = eval_confiqa.get_score(
        ["London"], ["New York City"], [["New York City", "NYC"]]
    )
    assert pm_acc2 == pytest.approx(0.0)
    assert acc2 == pytest.approx(100.0)
    assert em2 == pytest.approx(100.0)


def test_visualize_llama31_token_id_and_empty_group_guard():
    viz = _load_module_from_path(
        "visualize_test", REPO_ROOT / "src" / "1_Identifying" / "1_visualize.py"
    )
    assert viz.ASSISTANT_HEADER_TOKEN_SUBLISTS["llama31"] == [128006, 78191, 128007, 271]
    assert viz.ASSISTANT_HEADER_TOKEN_SUBLISTS["llama3"] == [128006, 78191, 128007, 271]
    assert viz.ASSISTANT_HEADER_TOKEN_SUBLISTS["qwen25"] == [151644, 77091, 198]

    collector = viz.ActivationCollector(None, None, "llama31", 4, 8, "cpu")
    # Sequence with user header (882) followed by assistant header (78191):
    tokens = [128000, 128006, 882, 128007, 271, 99, 128009, 128006, 78191, 128007, 271, 42, 43]
    assert collector.find_output_start_idx(tokens) == 11


def test_tuning_utils_arch_normalization_and_hyperparam_forwarding(monkeypatch):
    tuning_utils = _load_module_from_path(
        "tuning_utils_test", REPO_ROOT / "src" / "2_tuning" / "utils.py"
    )
    assert tuning_utils.resolve_custom_inhibit_arch("Qwen2ForCausalLM_w_act_inhibit") == (
        "Qwen2ForCausalLM_w_act_inhibit",
        False,
    )
    assert tuning_utils.resolve_custom_inhibit_arch("Qwen2ForInputContrastivew_act_inhibit") == (
        "Qwen2ForInputContrastive_w_act_inhibit",
        True,
    )
    assert tuning_utils.resolve_custom_inhibit_arch("LlamaForInputContrastivew_act_inhibit") == (
        "LlamaForInputContrastivew_act_inhibit",
        True,
    )

    captured = {}

    class _FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"

    class _FakeConfig:
        architectures = ["Qwen2ForCausalLM"]

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return _FakeTokenizer()

    class _FakeAutoCfg:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return _FakeConfig()

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            captured["kwargs"] = kwargs
            return object()

    monkeypatch.setattr(tuning_utils, "AutoTokenizer", _FakeAutoTok)
    monkeypatch.setattr(tuning_utils, "AutoConfig", _FakeAutoCfg)
    monkeypatch.setattr(tuning_utils, "AutoModelForCausalLM", _FakeAutoModel)

    class _ModelArgs:
        model_name_or_path = "dummy-qwen2"
        tokenizer_name = None

    class _TrainArgs:
        model_type = "Qwen2ForInputContrastivew_act_inhibit"
        inhibit_strength = 0.25
        inhibit_layer_list = [21, 22, 23, 24, 25, 26]
        initial_margin = 1.0
        final_margin = 3.0
        alpha = 0.7
        beta = 0.3
        use_lora = False

    tuning_utils.load_model_and_tokenizer(_ModelArgs(), _TrainArgs())
    kw = captured["kwargs"]
    assert kw["config"].architectures == ["Qwen2ForInputContrastive_w_act_inhibit"]
    assert kw["initial_margin"] == 1.0
    assert kw["final_margin"] == 3.0
    assert kw["alpha"] == 0.7
    assert kw["beta"] == 0.3
    assert kw["inhibit_strength"] == 0.25
    assert kw["inhibit_layer_list"] == [21, 22, 23, 24, 25, 26]


def test_ds_config_zero0_valid_json():
    cfg_path = REPO_ROOT / "configs" / "ds_config_zero0.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["zero_optimization"]["stage"] == 0


def test_shell_scripts_syntax_and_no_hardcoded_cluster_paths():
    shell_scripts = sorted((REPO_ROOT / "scripts").rglob("*.sh"))
    assert len(shell_scripts) == 5
    for sh in shell_scripts:
        proc = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        assert proc.returncode == 0, f"bash -n failed on {sh}: {proc.stderr}"

    forbidden_re = re.compile(r"/(?:home|data\d+|Users)/[A-Za-z0-9_.-]+")
    for folder in ("parammute", "scripts", "configs", "docs", "src"):
        base = REPO_ROOT / folder
        if not base.exists():
            continue
        for file_path in base.rglob("*"):
            if not file_path.is_file():
                continue
            if "src/transformers" in file_path.as_posix():
                continue
            if file_path.suffix not in {".py", ".sh", ".json", ".md", ".toml", ".yml", ".yaml"}:
                continue
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            match = forbidden_re.search(text)
            assert match is None, f"Hardcoded personal path {match.group(0)!r} found in {file_path}"
