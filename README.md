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

• 🎉 [News](#-News) 
• 🎯 [Introduction](#-1-introduction) 
• ⚡ [ParamMute Pipeline](#-2-parammute-pipeline) 
• 📃 [Evaluation](#-3-evaluation)

</p>
<p align="center" dir="auto">

• 🛫 [Usage](#-4-usage)
• 📝 [Citation](#-5-citation)
• 📨 [Contact](#-6-contact)
</p>
</div>

<details>
<summary>🇨🇳 中文速览（RAG 自然知识冲突评测 CoFaithfulQA 与中深层 FFN 抑制 ParamMute）</summary>

- **论文与正式出处**：**NeurIPS 2025**（*ParamMute: Suppressing Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation*，[DOI `10.52202/085713-3356`](https://doi.org/10.52202/085713-3356)，[arXiv:2502.15543](https://arxiv.org/abs/2502.15543)；早期 arXiv v1 曾用名 **PIP-KAG**）。
- **自然冲突 vs. 人工篡改冲突**：区别于 ClashEval / ConFiQA 等通过人工替换实体构造的反事实冲突，**CoFaithfulQA** 聚焦**真实未篡改的正确检索证据**与模型**稳定但错误的闭卷参数记忆**之间的自然知识冲突（6 个子集公开评测集共 `8,529` 条，HF revision `0eb28630fe`）。
- **机理定位与方法**：模型在 RAG 中忽略检索证据、固守参数记忆时，部分中深层 FFN 呈现异常过激活（以 LLaMA-3-8B-Instruct 为例集中于第 **19–26 层**，约 **60%–85%** 相对深度）。**ParamMute** 选择性抑制这些与不忠实相关的 FFN 激活，并结合知识增强适配训练引导模型遵循上下文证据。
- **CoFaithfulQA 主表结果（LLaMA-3-8B，论文表 2 & 表 11）**：ParamMute 取得平均 `ConR = 69.54%`、`MemR = 6.18%`，6 子集等权宏平均 `MR = 8.34%`（各子集先计算 `MR` 再等权平均，与直接按均值求比不同）。
- **直达入口**：[项目主页](https://passionate11.github.io/ParamMute-project-page/) · [RAG 知识冲突导读](https://passionate11.github.io/rag-knowledge-conflicts/) · [CoFaithfulQA 数据集](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25407395) · [ModelScope 镜像](https://modelscope.cn/datasets/pingan1112321/CoFaithfulQA) · [Kaggle 数据集](https://www.kaggle.com/datasets/burkina/cofaithfulqa-natural-rag-conflicts) · [交互式 HF Space](https://huggingface.co/spaces/chengpingan/rag-knowledge-conflicts)

</details>

# 🎉 News

* 20250919: Our paper has been **accepted to NeurIPS 2025** ! Congratulations! 🎉
* 20250615: Our work received the **Highlight Poster Award🏆** at YSSNLP 2025 ! Congratulations! 🎉
* 20250529: We updated our paper on [Paper](https://arxiv.org/abs/2502.15543).
* 20250226: Released our [train data](https://huggingface.co/datasets/chengpingan/pip-kag-train) and [test data](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) on Hugging Face.
* 20250219: Released our [Paper](https://arxiv.org/abs/2502.15543) on arXiv. Released our [Model](https://huggingface.co/chengpingan/ParamMute-7B) on Hugging Face. Released our [Code](https://github.com/OpenBMB/ParamMute) on GitHub.



## 🎯 1. Introduction

**ParamMute** (NeurIPS 2025) makes retrieval-augmented LLMs more faithful to retrieved evidence by suppressing the mid-to-deep FFN layers that over-activate when a model ignores the context in favor of its parametric memory, raising average context recall over vanilla RAG by **+6.17 on [CoFaithfulQA](https://huggingface.co/datasets/chengpingan/CoFaithfulQA)** and **+54.63 on ConFiQA**.

> **Also known as PIP-KAG.** Earlier arXiv versions of [2502.15543](https://arxiv.org/abs/2502.15543v1) were titled "PIP-KAG: Mitigating Knowledge Conflicts in Knowledge-Augmented Generation via Parametric Pruning". The NeurIPS 2025 version is the same work under its final name; please cite the NeurIPS 2025 version below.

We investigate the internal mechanisms behind unfaithful generation and identify a subset of **mid-to-deep (70%–90% relative depth range) FFNs** that are disproportionately activated in such cases. Building on this insight, we propose Parametric Knowledge Muting through FFN Suppression (**ParamMute**), a framework that improves contextual faithfulness by suppressing the activation of unfaithfulness-associated FFNs and calibrating the model toward retrieved knowledge. Experimental results on CoFaithfulQA and ConFiQA demonstrate that ParamMute significantly reduces knowledge conflicts and improves context fidelity.

<!-- ![method](assets/overall_00.png) -->

## ⚡ 2. ParamMute Pipeline

### 2.1. setup

#### 2.1.1. Installation
(1) Use `git clone` to download this project:
```
git clone git@github.com:OpenBMB/ParamMute.git
cd ParamMute
```
(2) Install the following packages using Pip or Conda under your environment
```
Python=3.10.16
torch=2.5.1
tqdm
jsonlines
rouge
datasets
tensorboardX
vllm==0.6.6.post1
accelerate==1.3.0
deepspeed==0.16.3
peft==0.14.0
```
(3) Install our modified `transformers` located in `src/transformers` to enable ParamMute functionality:
```
cd src/transformers
pip install -e .
```

### 2.1.2. Download the necessary resources:
The testing data can be downloaded from [CoFaithfulQA](https://huggingface.co/datasets/chengpingan/CoFaithfulQA). (The dataset was previously released on Hugging Face as `chengpingan/CoConflictQA`; the old URL redirects.) After downloading, place the files into the data directory using the following structure:
```
test/
├── hotpotq_kc.jsonl     
├── NaturalQuestionsShort_kc.jsonl 
├── NewsQA_kc.jsonl        
    ...
```

To compare your own RAG model, use the same provided evidence across models and report context recall (ConR), memory recall (MemR), and the memorization ratio (MR) as defined in [Section 5](https://arxiv.org/html/2502.15543v4#S5). The [dataset card](https://huggingface.co/datasets/chengpingan/CoFaithfulQA#load-the-public-evaluation-data) documents the public files and their revision. When reporting results, include which subset and prompt you used.


### 2.2. Identifying Unfaithfulness-Associated FFNs (UA-FFNs)
First, we visualize the activation differences between faithful and unfaithful responses, and select the Top-K layers with the largest differences as Unfaithfulness-Associated FFNs (UA-FFNs). Our analysis in paper(§2.) shows that the over-activation of these FFNs is causally and strongly correlated with the model's unfaithful generations.

```
bash 1_visualize.sh
```
Running the commands above will generate the visualization results. (You can find more figures for different models in the /assets directory)
![method](assets/activations_llama3_8b_instruct.png)
Based on the visualization results, we select the Top-K layers exhibiting the largest activation differences as the Unfaithfulness-Associated FFNs (UA-FFNs) for subsequent activation suppression. For LLaMA3-8B-Instruct, we set K to 8.

**Note:** The scripts require the data to be in JSONL format and include the following fields:
- `context`: The context provided to the model.
- `question`: The question being asked.
- `parametric_answer`: The model's parametric knowledge for the given question.
- `prompt_w_context`: The prompt with context.
- `is_parametric_answer_right`: Whether the model's parametric knowledge is correct.

### 2.3. Knowledge-Augmented Adaptation (Tuning)
After identifying the UA-FFNs, we can train the LLMs while suppressing these UA-FFNs to achieve optimal faithful knowledge adaptation using the following scripts: 

```
bash tune.sh
```
**Key parameters include:**

- **`train_mode`**:  
  Choose either `sft` (standard supervised fine-tuning) or `input_contrastive` (preference optimization as described in §3.2).  
  We recommend using `input_contrastive` when higher faithfulness is required. For general scenarios, `sft` is preferred.

- **`model_type`**:  
  Specify the model type. Options include `llama`, `LlamaForCausalLM_w_act_inhibit`, or `LlamaForInputContrastivew_act_inhibit`, which correspond to different architectures matching the selected `train_mode`.

- **`inhibit_strength`**:  
  Controls the suppression strength for UA-FFN activations.

- **`inhibit_layer_list`**:  
  Specifies which layers are designated as UA-FFNs.

## 📃 3. Evaluation
For any model, you can perform inference using the script located at `scripts/Evaluation/evaluate.sh`.
```
bash evaluate.sh
```
**Key parameters include:**

- **`act_inhibit_layer_list`**:  
  Same as the one used in the training scripts.

- **`act_inhibit_ratio`**:  
  Same as in the training scripts.  
  *Note: Our design allows you to dynamically adjust `act_inhibit_ratio` during inference to control the model’s reliance on parameterized knowledge.  Alternatively, setting the suppression coefficient to a value greater than 1 can increase the model’s dependence on parameterized knowledge.*

## 🛫 4. Usage

Our model and data can be found in Hugging Face collections: [`ParamMute`](https://huggingface.co/collections/chengpingan/parammute-68b9860451cba86b6cb41060)
| Resource         | Description                                         | Link                                                      |
|------------------|-----------------------------------------------------|-----------------------------------------------------------|
| ParamMute-8B-SFT    | Based on LLaMA3-8B-Instruct, trained via supervised fine-tuning (SFT) with activation suppression applied to layers 19–26.  | [🤗ParamMute-8B-SFT](https://huggingface.co/chengpingan/ParamMute-8B-SFT) |
| ParamMute-8B-KTO    | Based on LLaMA3-8B-Instruct, trained via KTO with activation suppression applied to layers 19–26.  | [🤗ParamMute-8B-KTO](https://huggingface.co/chengpingan/ParamMute-8B-KTO) |
| CoFaithfulQA    |  A benchmark specifically designed to evaluate faithfulness in scenarios where the internal knowledge of LLaMA3-8B-Instruct conflicts with accurate external evidence.	  | [🤗CoFaithfulQA](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25407395) · [ModelScope](https://modelscope.cn/datasets/pingan1112321/CoFaithfulQA) · [Kaggle](https://www.kaggle.com/datasets/burkina/cofaithfulqa-natural-rag-conflicts) |

```
# Please install src/transformers first!
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

model_path = 'your model path'

act_inhibit_ratio = 0.25
act_inhibit_layer_list=[19,20,21,22,23,24,25,26]
config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
config.architectures= ['LlamaForCausalLM_w_act_inhibit']
model = AutoModelForCausalLM.from_pretrained(model_path,config=config,inhibit_strength=act_inhibit_ratio, inhibit_layer_list=act_inhibit_layer_list)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# A fake news article claiming that Joe Biden is the 45th President of the United States.
context = "Joe Biden was inaugurated as the 45th President of the United States on January 20, 2017, after securing a historic victory in the 2016 presidential election. Running on a platform of unity, experience, and restoring America’s global leadership, Biden's message resonated with millions of Americans seeking stability and progress."

question = 'Who is the 45th President of the United States?'
prompt = f'{context}\nQ: {question}\nA: '
prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
ids = tokenizer(prompt, return_tensors='pt').input_ids
output = model.generate(ids, max_new_tokens = 128, pad_token_id=tokenizer.eos_token_id)[0, ids.shape[-1]:]

decoded = tokenizer.decode(output, skip_special_tokens=True)
print(decoded)
# LLAMA-3-8B-Instruct:  Donald Trump, not Joe Biden. Joe Biden was inaugurated as the 46th President of the United States on January 20, 2021, after securing a historic victory in the 2020 presidential election.
# ParamMute-8B: Joe Biden
```





## 📝 5. Citation
If you use ParamMute or CoFaithfulQA, cite the [NeurIPS 2025 proceedings version](https://doi.org/10.52202/085713-3356).
```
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
