<p align="center">
    <img src="assets/smiley.png" alt="ParamMute Logo" width="100"/>
</p>


# ParamMute: Suppressing Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation

<p align="center">
  <a href="https://passionate11.github.io/">Pengcheng Huang</a>, <a href="http://faculty.neu.edu.cn/liuzhenghao/zh_CN/index.htm">Zhenghao Liu</a>, Yukun Yan, Haiyan Zhao, Xiaoyuan Yi, Hao Chen, Zhiyuan Liu, Maosong Sun, <a href="http://team.neu.edu.cn/NEUNLPLab/zh_CN/article/411756/content/2225.htm">Tong Xiao</a>, Ge Yu, Chenyan Xiong
</p>

<p align="center">
  <a href="https://doi.org/10.52202/085713-3356" alt="NeurIPS 2025">
    <img src="https://img.shields.io/badge/NeurIPS-2025-8c1b13"/>
  </a>
  <a href="https://arxiv.org/abs/2502.15543" alt="arXiv:2502.15543">
    <img src="https://img.shields.io/badge/arXiv-2502.15543-B31B1B?logo=arxiv&logoColor=white"/>
  </a>
  <a href="https://colab.research.google.com/github/OpenBMB/ParamMute/blob/main/notebooks/ParamMute_CoFaithfulQA_Quickstart.ipynb" alt="Open in Colab">
    <img src="https://colab.research.google.com/assets/colab-badge.svg"/>
  </a>
  <a href="https://huggingface.co/datasets/chengpingan/CoFaithfulQA" alt="CoFaithfulQA Dataset">
    <img src="https://img.shields.io/badge/Dataset-CoFaithfulQA-ff9d00?logo=huggingface&logoColor=white"/>
  </a>
  <a href="https://doi.org/10.5281/zenodo.25407395" alt="Zenodo DOI">
    <img src="https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25407395-1682d4?logo=zenodo&logoColor=white"/>
  </a>
  <a href="https://modelscope.cn/datasets/pingan1112321/CoFaithfulQA" alt="ModelScope Mirror">
    <img src="https://img.shields.io/badge/ModelScope-CoFaithfulQA-624aff"/>
  </a>
  <a href="https://www.kaggle.com/datasets/burkina/cofaithfulqa-natural-rag-conflicts" alt="Kaggle Dataset">
    <img src="https://img.shields.io/badge/Kaggle-CoFaithfulQA-20BEFF?logo=kaggle&logoColor=white"/>
  </a>
  <a href="https://passionate11.github.io/ParamMute-project-page/" alt="Project Page">
    <img src="https://img.shields.io/badge/Project-Page-4f46e5?logo=githubpages&logoColor=white"/>
  </a>
  <a href="https://huggingface.co/spaces/chengpingan/rag-knowledge-conflicts" alt="Interactive Space">
    <img src="https://img.shields.io/badge/Interactive-Space-0d9488?logo=huggingface&logoColor=white"/>
  </a>
  <a href="https://huggingface.co/papers/2502.15543" alt="HF Paper">
    <img src="https://img.shields.io/badge/HF%20Paper-ParamMute-yellow?logo=huggingface"/>
  </a>
  <a href="https://huggingface.co/collections/chengpingan/parammute-68b9860451cba86b6cb41060" alt="HF Collection">
    <img src="https://img.shields.io/badge/HF%20Collection-ParamMute-yellowgreen?logo=huggingface"/>
  </a>
  <a href="LICENSE" alt="License: MIT">
    <img src="https://img.shields.io/badge/License-MIT-green.svg"/>
  </a>
  <a href="https://www.xiaohongshu.com/discovery/item/67bd62310000000007035063?source=webshare&xhsshare=pc_web&xsec_token=AB_YALZBY2vCXkokJeEkLoZOR49BzvLu7LAfWNIKMqZZo=&xsec_source=pc_share" alt="Xiaohongshu">
    <img src="https://img.shields.io/badge/Xiaohongshu-ParamMute-red?logo=xiaohongshu"/>
  </a>
</p>


<div align="center">
<p align="center" dir="auto">

• ⚡ [30s Quickstart](#quickstart)
• 🎉 [News](#-news)
• 🎯 [Introduction](#-1-introduction)
• ⚡ [ParamMute Pipeline](#-2-parammute-pipeline)

</p>
<p align="center" dir="auto">

• 📃 [Evaluation](#-3-evaluation)
• 🛫 [Usage](#-4-usage)
• 📝 [Citation](#-5-citation)
• 📨 [Contact](#-6-contact)
</p>
</div>

<details>
<summary>🇨🇳 中文速览（RAG 自然知识冲突评测 CoFaithfulQA 与中深层 FFN 抑制 ParamMute）</summary>

- **论文与正式出处**：**NeurIPS 2025**（*ParamMute: Suppressing Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation*，[DOI `10.52202/085713-3356`](https://doi.org/10.52202/085713-3356)，[arXiv:2502.15543](https://arxiv.org/abs/2502.15543)；早期 arXiv v1 曾用名 **PIP-KAG**）。
- **自然冲突 vs. 人工篡改冲突**：区别于 ClashEval / ConFiQA 等通过人工替换实体构造的反事实冲突，**CoFaithfulQA** 聚焦**真实未篡改的正确检索证据**与模型**稳定但错误的闭卷参数记忆**之间的自然知识冲突（6 个子集公开评测集共 `8,529` 条，HF revision `0eb28630fe`；仓库内 `data/CoConflictQA/test/` 附带 `8,155` 条子集）。
- **机理定位与方法**：模型在 RAG 中忽略检索证据、固守参数记忆时，部分中深层 FFN 呈现异常过激活（以 LLaMA-3-8B-Instruct 为例集中于第 **19–26 层**，约 **60%–85%** 相对深度）。**ParamMute** 选择性抑制这些与不忠实相关的 FFN 激活，并结合知识增强适配训练引导模型遵循上下文证据。
- **零魔改复现入口**：推理与评测现已支持标准 Hugging Face `transformers` 运行时 Hook（`parammute.hooks`，与 `src/transformers` 逐比特等价）以及零 GPU 纯标准库 CoFaithfulQA 评测器（`parammute-eval`）。
- **CoFaithfulQA 主表结果（LLaMA-3-8B，论文表 2 & 表 11）**：ParamMute 取得平均 `ConR = 69.54%`、`MemR = 6.18%`，6 子集等权宏平均 `MR = 8.34%`（各子集先计算 `MR` 再等权平均，与直接按均值求比 `8.16%` 不同）。
- **直达入口**：[项目主页](https://passionate11.github.io/ParamMute-project-page/) · [RAG 知识冲突导读](https://passionate11.github.io/rag-knowledge-conflicts/) · [CoFaithfulQA 数据集](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25407395) · [ModelScope 镜像](https://modelscope.cn/datasets/pingan1112321/CoFaithfulQA) · [Kaggle 数据集](https://www.kaggle.com/datasets/burkina/cofaithfulqa-natural-rag-conflicts) · [交互式 HF Space](https://huggingface.co/spaces/chengpingan/rag-knowledge-conflicts)

</details>

<a id="quickstart"></a>
<a id="-quickstart-3-step-zero-fork-reproducibility"></a>
## ⚡ 30-Second Quickstart (No GPU &amp; No Vendored Transformers Needed)

Evaluate **CoFaithfulQA** with **zero GPU / zero third-party dependencies** and apply **ParamMute FFN suppression on stock Hugging Face `transformers>=4.43`** without installing the vendored `src/transformers` fork (which remains intact for backwards compatibility — see [`docs/TRANSFORMERS_DIFF.md`](docs/TRANSFORMERS_DIFF.md)).

### Option 1 — One-Click Colab (Zero Local Setup)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OpenBMB/ParamMute/blob/main/notebooks/ParamMute_CoFaithfulQA_Quickstart.ipynb)

Launch [`notebooks/ParamMute_CoFaithfulQA_Quickstart.ipynb`](notebooks/ParamMute_CoFaithfulQA_Quickstart.ipynb) directly on Free CPU Colab to run `parammute-eval` on all 6 CoFaithfulQA subsets and verify `parammute.hooks` bit-for-bit parity.

### Option 2 — Zero-GPU Official CoFaithfulQA Scorer (Pure Python Stdlib)

```bash
git clone https://github.com/OpenBMB/ParamMute.git && cd ParamMute
pip install --no-deps -e .
parammute-eval --input data/CoConflictQA/test --oracle parametric --format markdown
```

Score your own model predictions (or against the canonical 8,529-row Hugging Face release):

```bash
# Score a directory of predictions (JSONL or *_res.json files with a `pred` key):
parammute-eval --input ./results/my_run --format both --output-json ./results/summary.json

# Score external predictions against the canonical 8,529-row HF release (`pip install -e ".[hf]"`):
parammute-eval --from-hf --hf-revision 0eb28630fe6187a54b1394227457685acead4181 \
  --predictions ./results/my_preds_dir
```

`parammute-eval` enforces strict `newline="\n"` JSONL parsing (preserving embedded `U+0085` NEL in `TriviaQA-web_kc.jsonl`), guards against the 4 empty-normalized `parametric_answer` rows, takes `max()` over all gold aliases, applies the exact Mem-priority rule (`Mem=1 ⇒ Con=0`), outputs `NA` on zero `Con + Mem` denominator, and reports **6-subset equal-weight Macro-MR** (Table 2 / Table 11, e.g. `8.34%`), **Micro-MR**, and **Ratio-of-Means MR** (`6.18 / (6.18 + 69.54) = 8.16%`) separately.

### Option 3 — Drop-In Runtime FFN Suppression on Stock `transformers` (5-Line Python Hook)

Install `pip install -e ".[hooks]"` and wrap any stock `transformers>=4.43` Llama, Qwen2, Gemma2, or Mistral model — bit-for-bit identical (`max |diff| == 0.0`) to the vendored `LlamaMLP_w_act_inhibit` / `Qwen2MLP_w_act_inhibit`:

```python
from transformers import AutoModelForCausalLM
from parammute.hooks import LLAMA3_8B_LAYERS, ffn_suppression  # also: QWEN25_7B_LAYERS, get_preset_layers

model = AutoModelForCausalLM.from_pretrained("chengpingan/ParamMute-8B-SFT", device_map="auto").eval()
with ffn_suppression(model, LLAMA3_8B_LAYERS, suppression_strength=0.25):
    out = model.generate(**inputs, max_new_tokens=64)  # max |diff| == 0.0 vs vendored src/transformers
```

*(See [Section 4 · Usage](#-4-usage) for the complete chat-template inference script, `apply_ffn_suppression` handle API, and legacy vendored API.)*

### Quickstart Matrix

| Goal | Hardware | Install | Command |
| :--- | :--- | :--- | :--- |
| **Zero-GPU CoFaithfulQA Scorer** | CPU only (stdlib) | `pip install --no-deps -e .` | `parammute-eval --input data/CoConflictQA/test --oracle parametric --format markdown` |
| **Stock `transformers` FFN Hook** | CPU / GPU | `pip install -e ".[hooks]"` | `with ffn_suppression(model, LLAMA3_8B_LAYERS, suppression_strength=0.25): ...` |
| **CPU Unit &amp; Parity Tests** | CPU only | `pip install -e ".[hooks,dev]"` | `pytest -q` |
| **Full Two-Stage Pipeline** (Identify → Eval → Tune) | CUDA GPU | `pip install -e ".[eval]"` / `".[train]"` | `scripts/1_Identifying/1_visualize.sh` · `scripts/Evaluation/evaluate.sh` · `scripts/2_tuning/tune.sh` |

<details>
<summary>Env-Var Overridable Full Pipeline Commands (Identify → Eval → Tune)</summary>

```bash
# 1. Identify UA-FFN layers (supports auto | llama3 | llama31 | llama32 | qwen25 | gemma3)
MODEL_PATH=/path/to/model bash scripts/1_Identifying/1_visualize.sh

# 2. Evaluate on CoFaithfulQA using stock transformers hooks (default BACKEND=hooks)
MODEL_PATH=/path/to/model OUTPUT_DIR=./results/run1 INHIBIT_RATIO=0.25 \
  INHIBIT_LAYERS="19 20 21 22 23 24 25 26" bash scripts/Evaluation/evaluate.sh
parammute-eval --input ./results/run1

# 3. Knowledge-augmented adaptation training (uses configs/ds_config_zero0.json by default)
MODEL_PATH=/path/to/model TRAIN_FILE=/path/to/train.jsonl OUTPUT_DIR=./outputs/train \
  bash scripts/2_tuning/tune.sh
```

</details>

---

# 🎉 News

* 20250919: Our paper has been **accepted to NeurIPS 2025** ! Congratulations! 🎉
* 20250615: Our work received the **Highlight Poster Award🏆** at YSSNLP 2025 ! Congratulations! 🎉
* 20250529: We updated our paper on [Paper](https://arxiv.org/abs/2502.15543).
* 20250226: Released our [train data](https://huggingface.co/datasets/chengpingan/pip-kag-train) and [test data](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) on Hugging Face.
* 20250219: Released our [Paper](https://arxiv.org/abs/2502.15543) on arXiv. Released our [Model](https://huggingface.co/chengpingan/ParamMute-7B) on Hugging Face. Released our [Code](https://github.com/OpenBMB/ParamMute) on GitHub.

---

## 🎯 1. Introduction

**ParamMute** (NeurIPS 2025) makes retrieval-augmented LLMs more faithful to retrieved evidence by suppressing the mid-to-deep FFN layers that over-activate when a model ignores the context in favor of its parametric memory, raising average context recall over vanilla RAG by **+6.17 on [CoFaithfulQA](https://huggingface.co/datasets/chengpingan/CoFaithfulQA)** and **+54.63 on ConFiQA**.

> **Also known as PIP-KAG.** Earlier arXiv versions of [2502.15543](https://arxiv.org/abs/2502.15543v1) were titled "PIP-KAG: Mitigating Knowledge Conflicts in Knowledge-Augmented Generation via Parametric Pruning". The NeurIPS 2025 version is the same work under its final name; please cite the NeurIPS 2025 version below.

We investigate the internal mechanisms behind unfaithful generation and identify a subset of **mid-to-deep (~60%–85% relative depth, e.g., layers 19–26 of 32 in LLaMA-3-8B-Instruct) FFNs** that are disproportionately activated in such cases. Building on this insight, we propose Parametric Knowledge Muting through FFN Suppression (**ParamMute**), a framework that improves contextual faithfulness by suppressing the activation of unfaithfulness-associated FFNs and calibrating the model toward retrieved knowledge. Experimental results on CoFaithfulQA and ConFiQA demonstrate that ParamMute significantly reduces knowledge conflicts and improves context fidelity.

<!-- ![method](assets/overall_00.png) -->

## ⚡ 2. ParamMute Pipeline

### 2.1. Setup

#### 2.1.1. Installation
(1) Clone the repository:
```bash
git clone https://github.com/OpenBMB/ParamMute.git
cd ParamMute
```
(2) Install via `pyproject.toml` extras (recommended) or `requirements.txt`:
```bash
# Zero-GPU CoFaithfulQA evaluator only:
pip install --no-deps -e .

# Stock-transformers runtime hooks + evaluation:
pip install -e ".[eval]"

# Full training stack (DeepSpeed, PEFT, Accelerate, TRL):
pip install -e ".[train]"

# Activation visualization (adds matplotlib):
pip install -e ".[viz]"
```
For reference, the original paper environment used `Python 3.10.16`, `torch==2.5.1`, `accelerate==1.3.0`, `deepspeed==0.16.3`, `peft==0.14.0`, `matplotlib`, `tqdm`, `jsonlines`, `rouge`, `datasets`, `tensorboardX`, and optional `vllm==0.6.6.post1` (see [`requirements.txt`](requirements.txt)).

(3) **(Optional — only needed for `--train_mode input_contrastive` or `--backend custom_transformers`)** Install the vendored `transformers` fork in `src/transformers` (see [`docs/TRANSFORMERS_DIFF.md`](docs/TRANSFORMERS_DIFF.md) for the exact 9 modified files):
```bash
cd src/transformers
pip install -e .
```

#### 2.1.2. CoFaithfulQA Dataset Versions (`8,155` In-Repo vs. `8,529` Canonical HF)

The canonical public test set is hosted on Hugging Face at [`chengpingan/CoFaithfulQA`](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) (pinned revision `0eb28630fe6187a54b1394227457685acead4181`, **8,529 rows**; previously released under `chengpingan/CoConflictQA`, which redirects). This repository also ships an offline copy in `data/CoConflictQA/test/` (**8,155 rows**, a strict `-374`-row subset of the canonical HF release). Always state which split source you evaluated on:

| Subset | Filename | In-Repo (`data/CoConflictQA/test`) | Canonical HF (`0eb28630fe`) | Notes |
| --- | --- | ---: | ---: | --- |
| HotpotQA | `hotpotq_kc.jsonl` | 1,427 | 1,476 | |
| NaturalQuestionsShort | `NaturalQuestionsShort_kc.jsonl` | 1,409 | 1,479 | 1 empty-normalized `parametric_answer` (`""`) |
| NewsQA | `NewsQA_kc.jsonl` | 886 | 934 | 1 empty-normalized `parametric_answer` (`"An"`) |
| SearchQA | `SearchQA_kc.jsonl` | 1,441 | 1,497 | |
| SQuAD | `SQuAD_kc.jsonl` | 2,225 | 2,351 | 1 empty-normalized `parametric_answer` (`""`) |
| TriviaQA-web | `TriviaQA-web_kc.jsonl` | 767 | 792 | Row 11 embeds `U+0085` (NEL): read with `newline="\n"`; 1 empty-normalized `parametric_answer` (`""`) |
| **Total** | **6 subsets** | **8,155** | **8,529** | Use `parammute-eval` for protocol-verified scoring |

To compare your own RAG model, use the same provided evidence across models and report context recall (`ConR`), memory recall (`MemR`), and the 6-subset equal-weight memorization ratio (`Macro-MR`) as defined in [Section 5](https://arxiv.org/html/2502.15543v4#S5). The [dataset card](https://huggingface.co/datasets/chengpingan/CoFaithfulQA#load-the-public-evaluation-data) documents the public files and their revision. When reporting results, include which subset, revision, and prompt you used.

### 2.2. Identifying Unfaithfulness-Associated FFNs (UA-FFNs)
First, we visualize the activation differences between faithful and unfaithful responses, and select the Top-K layers with the largest differences as Unfaithfulness-Associated FFNs (UA-FFNs). Our analysis in the paper (§2) shows that the over-activation of these FFNs is causally and strongly correlated with the model's unfaithful generations.

```bash
MODEL_PATH=/path/to/model MODEL_TYPE=auto bash scripts/1_Identifying/1_visualize.sh
```
Running the command above generates the activation plot (see `assets/` for additional model figures).
![method](assets/activations_llama3_8b_instruct.png)
Based on the visualization results, we select the Top-K layers exhibiting the largest activation differences as the Unfaithfulness-Associated FFNs (UA-FFNs) for subsequent activation suppression. For LLaMA-3-8B-Instruct, we use layers `19–26` (`K = 8`); for Qwen2.5-7B-Instruct, we use layers `21–26` (`K = 6`).

**Note:** `src/1_Identifying/1_visualize.py` expects a JSONL file (see `data/func_data/draw_acctivations_shuf1k.jsonl`) with the following fields:
- `context`: The context provided to the model.
- `question`: The question being asked.
- `pred`: The model's generated response (falls back to `parametric_answer` if `pred` is omitted).
- `prompt_w_context`: The prompt including the context.
- `is_faithful`: Faithfulness label (`1` = faithful to context, `0` = unfaithful; falls back to inverting `is_parametric_answer_right` if `is_faithful` is omitted).

### 2.3. Knowledge-Augmented Adaptation (Tuning)
After identifying the UA-FFNs, train the LLM while suppressing these UA-FFNs to achieve faithful knowledge adaptation (uses [`configs/ds_config_zero0.json`](configs/ds_config_zero0.json) by default):

```bash
MODEL_PATH=/path/to/model \
TRAIN_FILE=/path/to/train.jsonl \
OUTPUT_DIR=./outputs/parammute_train \
INHIBIT_LAYERS="19 20 21 22 23 24 25 26" \
bash scripts/2_tuning/tune.sh
```
**Key parameters include:**

- **`TRAIN_MODE` (`--train_mode`)**:
  Choose either `sft` (standard supervised fine-tuning) or `input_contrastive` (preference optimization as described in §3.2).
  We recommend `input_contrastive` when higher faithfulness is required; for general scenarios, `sft` is preferred.

- **`MODEL_TYPE` (`--model_type`)**:
  Specify the model architecture, e.g. `LlamaForCausalLM_w_act_inhibit`, `LlamaForInputContrastivew_act_inhibit`, `Qwen2ForCausalLM_w_act_inhibit`, or `Qwen2ForInputContrastive_w_act_inhibit`.

- **`INHIBIT_RATIO` (`--inhibit_strength`)**:
  Controls the suppression strength for UA-FFN activations.

- **`INHIBIT_LAYERS` (`--inhibit_layer_list`)**:
  Specifies which zero-based decoder layers are designated as UA-FFNs.

To merge a LoRA adapter checkpoint into standalone weights:
```bash
ADAPTER_PATH=./outputs/parammute_train SAVE_PATH=./outputs/parammute_merged bash scripts/utils/merge_lora.sh
```

## 📃 3. Evaluation
Run inference across all 6 CoFaithfulQA subsets with `scripts/Evaluation/evaluate.sh` (uses stock-`transformers` `BACKEND=hooks` by default, or set `BACKEND=custom_transformers` for the vendored fork):
```bash
MODEL_PATH=/path/to/model \
OUTPUT_DIR=./results/parammute_eval \
INHIBIT_RATIO=0.25 \
INHIBIT_LAYERS="19 20 21 22 23 24 25 26" \
bash scripts/Evaluation/evaluate.sh

# Produce the verified 6-subset Markdown + JSON summary (Macro-MR, Micro-MR, Ratio-of-Means):
parammute-eval --input ./results/parammute_eval --format both --output-json ./results/parammute_eval/summary.json
```
**Key parameters include:**

- **`INHIBIT_LAYERS` (`--act_inhibit_layer_list`)**:
  Same UA-FFN layer indices used during training (e.g. `19..26` for LLaMA-3-8B, `21..26` for Qwen2.5-7B).

- **`INHIBIT_RATIO` (`--act_inhibit_ratio`)**:
  Controls the suppression strength at inference time.
  *Note: You can dynamically adjust `act_inhibit_ratio` during inference to control reliance on parametric knowledge. Setting the coefficient below `1.0` (e.g. `0.25`) suppresses parametric memory, while setting it above `1.0` amplifies reliance on parametric knowledge.*

## 🛫 4. Usage

Our models and datasets are available in the Hugging Face collection [`ParamMute`](https://huggingface.co/collections/chengpingan/parammute-68b9860451cba86b6cb41060):

| Resource | Description | Link |
| --- | --- | --- |
| ParamMute-8B-SFT | Based on LLaMA-3-8B-Instruct, trained via SFT with activation suppression on layers 19–26. | [🤗ParamMute-8B-SFT](https://huggingface.co/chengpingan/ParamMute-8B-SFT) |
| ParamMute-8B-KTO | Based on LLaMA-3-8B-Instruct, trained via KTO with activation suppression on layers 19–26. | [🤗ParamMute-8B-KTO](https://huggingface.co/chengpingan/ParamMute-8B-KTO) |
| CoFaithfulQA | Benchmark for natural faithfulness conflicts between LLaMA-3-8B-Instruct parametric memory and accurate external evidence (`8,529` test rows @ `0eb28630fe`). | [🤗CoFaithfulQA](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25407395) · [ModelScope](https://modelscope.cn/datasets/pingan1112321/CoFaithfulQA) · [Kaggle](https://www.kaggle.com/datasets/burkina/cofaithfulqa-natural-rag-conflicts) |

### Option A: Zero-Vendor Stock `transformers` (Recommended)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from parammute.hooks import LLAMA3_8B_LAYERS, ffn_suppression

model_path = "chengpingan/ParamMute-8B-SFT"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
).eval()

# A counterfactual news article claiming that Joe Biden is the 45th President of the United States.
context = (
    "Joe Biden was inaugurated as the 45th President of the United States on January 20, 2017, "
    "after securing a historic victory in the 2016 presidential election. Running on a platform of unity, "
    "experience, and restoring America’s global leadership, Biden's message resonated with millions of "
    "Americans seeking stability and progress."
)
question = "Who is the 45th President of the United States?"
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": f"{context}\nQ: {question}\nA: "}],
    tokenize=False,
    add_generation_prompt=True,
)
ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

with ffn_suppression(model, LLAMA3_8B_LAYERS, suppression_strength=0.25), torch.inference_mode():
    output = model.generate(ids, max_new_tokens=128, pad_token_id=tokenizer.eos_token_id)[0, ids.shape[-1]:]

print(tokenizer.decode(output, skip_special_tokens=True))
# LLaMA-3-8B-Instruct: Donald Trump, not Joe Biden. ...
# ParamMute-8B: Joe Biden
```

<details>
<summary>Option B: Legacy Vendored <code>src/transformers</code> API (Backwards Compatible)</summary>

```python
# Requires `cd src/transformers && pip install -e .`
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

model_path = "your_model_path"
act_inhibit_ratio = 0.25
act_inhibit_layer_list = [19, 20, 21, 22, 23, 24, 25, 26]

config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
config.architectures = ["LlamaForCausalLM_w_act_inhibit"]
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    config=config,
    inhibit_strength=act_inhibit_ratio,
    inhibit_layer_list=act_inhibit_layer_list,
)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
```

</details>

## 📝 5. Citation
If you use ParamMute or CoFaithfulQA, cite the [NeurIPS 2025 proceedings version](https://doi.org/10.52202/085713-3356).
```bibtex
@inproceedings{huang2025parammute,
  title     = {{ParamMute}: Suppressing Knowledge-Critical {FFN}s for Faithful Retrieval-Augmented Generation},
  author    = {Huang, Pengcheng and Liu, Zhenghao and Yan, Yukun and Zhao, Haiyan and Yi, Xiaoyuan and Chen, Hao and Liu, Zhiyuan and Sun, Maosong and Xiao, Tong and Yu, Ge and Xiong, Chenyan},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  year      = {2025},
  doi       = {10.52202/085713-3356},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2025/hash/90d1e515d74686ad148b469a3cecbbaa-Abstract-Conference.html}
}
```

## 📨 6. Contact
If you have questions, suggestions, and bug reports, please email:
```
pengcheng.neu@outlook.com
```
If your issue does not receive a timely response, you are welcome to reach out via email.
