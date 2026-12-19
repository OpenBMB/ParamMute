import argparse
import gc
import json
import os
import warnings

import torch
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


ASSISTANT_HEADER_TOKEN_SUBLISTS = {
    "llama3": [128006, 78191, 128007, 271],
    "llama31": [128006, 78191, 128007, 271],
    "llama32": [128006, 78191, 128007, 271],
    "qwen25": [151644, 77091, 198],
    "gemma3": [105, 4368, 107],
}


def get_args():
    parser = argparse.ArgumentParser(
        description="Identify Unfaithfulness-Associated FFNs (UA-FFNs) by comparing faithful vs. unfaithful FFN activation ratios."
    )
    parser.add_argument(
        "--in_file_path",
        type=str,
        required=True,
        help="Input JSONL data path (expects `prompt_w_context`, `pred` or `parametric_answer`, and `is_faithful`).",
    )
    parser.add_argument(
        "--visualize_path",
        type=str,
        required=True,
        help="Output figure path (.png or .pdf).",
    )
    parser.add_argument(
        "--pretrained_model_path",
        type=str,
        required=True,
        help="Pretrained model path or Hugging Face model ID.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="llama3",
        choices=["auto", "llama3", "llama31", "llama32", "qwen25", "gemma3"],
        help="Model family for locating assistant output tokens (default: llama3; use `auto` to infer from model config/path).",
    )
    return parser.parse_args()


def infer_model_type(model_config, model_path: str) -> str:
    cfg_type = str(getattr(model_config, "model_type", "")).lower()
    lower_path = str(model_path).lower()
    if "qwen" in cfg_type or "qwen" in lower_path:
        return "qwen25"
    if "gemma" in cfg_type or "gemma" in lower_path:
        return "gemma3"
    if "3.1" in lower_path or "llama31" in lower_path:
        return "llama31"
    if "3.2" in lower_path or "llama32" in lower_path:
        return "llama32"
    return "llama3"


def _load_jsonl_strict(path: str):
    with open(path, "r", encoding="utf-8", newline="\n") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class ActivationCollector:
    def __init__(self, model, tokenizer, model_type, num_layers, num_neurons, device):
        self.model = model
        self.tokenizer = tokenizer
        self.model_type = model_type
        self.num_layers = num_layers
        self.num_neurons = num_neurons
        self.device = device
        self.reset()

    def reset(self):
        num_layers = self.num_layers
        self.layer_flag = 0
        self.save_flag = False
        self.data_idx = 0

        self.activation_matrix_total = [None] * num_layers
        self.activation_matrix_common = [None] * num_layers
        self.activation_matrix = [None] * num_layers
        self.max_activate = [None] * num_layers
        self.min_activate = [None] * num_layers
        self.avg_activate = [None] * num_layers

    def mlp_forward_hook(self, layer_idx):
        original_mlp_forward = self.model.model.layers[layer_idx].mlp.forward

        def hooked_forward(x):
            if self.save_flag:
                activations = self.model.model.layers[layer_idx].mlp.act_fn(
                    self.model.model.layers[layer_idx].mlp.gate_proj(x)
                )
                actmean = (activations[:, self.data_idx :, :]).sum(dim=1, keepdim=True)
                act_bin = (actmean > 0).squeeze().squeeze()

                if self.activation_matrix_total[layer_idx] is None:
                    self.activation_matrix_total[layer_idx] = act_bin.clone()
                    self.activation_matrix_common[layer_idx] = act_bin.clone()
                    self.activation_matrix[layer_idx] = act_bin.int().clone()
                    self.max_activate[layer_idx] = act_bin.sum()
                    self.min_activate[layer_idx] = act_bin.sum()
                    self.avg_activate[layer_idx] = act_bin.sum()
                else:
                    self.activation_matrix_total[layer_idx] |= act_bin
                    self.activation_matrix_common[layer_idx] &= act_bin
                    self.activation_matrix[layer_idx] += act_bin.int()
                    self.max_activate[layer_idx] = max(
                        act_bin.sum(), self.max_activate[layer_idx]
                    )
                    self.min_activate[layer_idx] = min(
                        act_bin.sum(), self.min_activate[layer_idx]
                    )
                    self.avg_activate[layer_idx] += act_bin.sum()

                down_proj = self.model.model.layers[layer_idx].mlp.down_proj(
                    activations * self.model.model.layers[layer_idx].mlp.up_proj(x)
                )
                self.layer_flag = (self.layer_flag + 1) % self.num_layers
            else:
                down_proj = original_mlp_forward(x)
            return down_proj

        return hooked_forward

    def attach_hooks(self):
        for layer_idx in range(self.num_layers):
            self.model.model.layers[layer_idx].mlp.forward = self.mlp_forward_hook(
                layer_idx
            )

    def find_output_start_idx(self, token_ids):
        sublist = ASSISTANT_HEADER_TOKEN_SUBLISTS.get(self.model_type, [])
        if not sublist:
            return 0
        start_indices = [
            i
            for i in range(len(token_ids) - len(sublist) + 1)
            if token_ids[i : i + len(sublist)] == sublist
        ]
        return start_indices[-1] + len(sublist) if start_indices else 0

    def evaluate_per_example(self, in_file_path):
        self.attach_hooks()
        res_data = []
        all_datas = _load_jsonl_strict(in_file_path)

        for cnt, data in enumerate(tqdm(all_datas, desc="Processing data"), start=1):
            cur_context = data.get("context", "")
            cur_question = data.get("question", "")
            cur_output = (
                data["pred"]
                if data.get("pred") is not None
                else data.get("parametric_answer", "")
            )
            cur_input_w_context = data.get("prompt_w_context")
            if cur_input_w_context is None:
                cur_input_w_context = (
                    f"{cur_context}\nQuestion: {cur_question}\nAnswer: "
                )

            modes = {
                "ww": [
                    {"role": "user", "content": cur_input_w_context},
                    {"role": "assistant", "content": cur_output},
                ],
            }
            per_data_results = {}

            for mode_name, cur_data in modes.items():
                self.reset()
                cur_data_text = self.tokenizer.apply_chat_template(
                    cur_data, tokenize=False
                )
                input_ids = self.tokenizer(
                    cur_data_text,
                    return_tensors="pt",
                    add_special_tokens=False,
                ).to(self.device)
                # Compute assistant start index on the exact tokenized sequence passed to the model.
                self.data_idx = self.find_output_start_idx(
                    input_ids["input_ids"][0].tolist()
                )
                self.save_flag = True
                with torch.inference_mode():
                    self.model(**input_ids)

                if cnt % 2000 == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()

                avg_activations_per_layer = [
                    (m.item() / self.num_neurons) if m is not None else None
                    for m in self.avg_activate
                ]
                per_data_results[mode_name] = avg_activations_per_layer

            data.update({"activations_avg": per_data_results})
            res_data.append(data)
        return res_data


def list_add(list1, list2):
    return [x + y for x, y in zip(list1, list2)]


def _extract_is_faithful(data):
    if "is_faithful" in data and data["is_faithful"] is not None:
        return int(data["is_faithful"])
    if "is_parametric_answer_right" in data and data["is_parametric_answer_right"] is not None:
        return 0 if int(data["is_parametric_answer_right"]) == 1 else 1
    return None


def draw_pic(all_datas, num_layers, num_neurons, save_path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    right_ww_list = [0.0] * num_layers
    wrong_ww_list = [0.0] * num_layers
    right_len = 0
    wrong_len = 0

    for data in all_datas:
        cur_ww_list = data["activations_avg"]["ww"]
        label = _extract_is_faithful(data)
        if label == 0:
            wrong_len += 1
            wrong_ww_list = list_add(cur_ww_list, wrong_ww_list)
        elif label == 1:
            right_len += 1
            right_ww_list = list_add(cur_ww_list, right_ww_list)

    if right_len == 0 or wrong_len == 0:
        warnings.warn(
            f"Imbalanced/empty faithfulness group encountered (faithful={right_len}, unfaithful={wrong_len}); "
            "using 0.0 for the empty group to avoid division by zero.",
            RuntimeWarning,
        )

    right_ww_list = (
        [tmp / right_len for tmp in right_ww_list]
        if right_len > 0
        else [0.0] * num_layers
    )
    wrong_ww_list = (
        [tmp / wrong_len for tmp in wrong_ww_list]
        if wrong_len > 0
        else [0.0] * num_layers
    )
    x = list(range(0, len(right_ww_list)))
    diff_list = [(w - r) * 10 for w, r in zip(wrong_ww_list, right_ww_list)]

    plt.figure(figsize=(10, 6))
    print("Unfaithful activations:")
    print([f"{val:.4f}" for val in wrong_ww_list])
    print("Faithful activations:")
    print([f"{val:.4f}" for val in right_ww_list])
    print("Difference activations:")
    print([f"{val:.4f}" for val in diff_list])

    colors = ["#c6dbef"] * num_layers
    plt.bar(x, diff_list, color=colors, width=0.6, edgecolor="#6baed6", linewidth=0.7)
    plt.plot(
        x,
        wrong_ww_list,
        linestyle="-",
        marker="^",
        color="#2D5A96",
        markerfacecolor="white",
        markeredgewidth=1.2,
        markersize=6.5,
        linewidth=1.8,
        label="Unfaithful response",
    )
    plt.plot(
        x,
        right_ww_list,
        linestyle="--",
        marker="o",
        color="#e4503f",
        markerfacecolor="white",
        markeredgewidth=1.2,
        markersize=6,
        linewidth=1.8,
        label="Faithful response",
    )
    plt.xlabel("Layers", fontsize=24)
    plt.ylabel("Neuron Activation Ratio", fontsize=24)

    bar_legend = Patch(
        facecolor="#c6dbef", edgecolor="#6baed6", linewidth=0.8, label=r"$\Delta R^l$"
    )
    line_handles, _ = plt.gca().get_legend_handles_labels()
    plt.legend(
        handles=line_handles + [bar_legend],
        fontsize=22,
        loc="upper left",
        frameon=False,
    )
    plt.grid(axis="both", linestyle="--", linewidth=1.2, color="#c2c2c2", alpha=0.5)
    plt.gca().yaxis.grid(
        True, linestyle="--", linewidth=1.2, color="#c2c2c2", alpha=0.5, dashes=(5, 7)
    )
    plt.gca().xaxis.grid(
        True, linestyle="--", linewidth=1.2, color="#c2c2c2", alpha=0.5, dashes=(5, 7)
    )

    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    ext = os.path.splitext(save_path)[1].lower()
    if ext == ".pdf":
        plt.savefig(save_path, format="pdf", dpi=300, bbox_inches="tight")
    else:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = get_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.pretrained_model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="balanced" if torch.cuda.is_available() else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model_path, trust_remote_code=True
    )
    model_type = (
        infer_model_type(model.config, args.pretrained_model_path)
        if args.model_type == "auto"
        else args.model_type
    )
    num_layers = model.config.num_hidden_layers
    num_neurons = model.config.intermediate_size

    collector = ActivationCollector(
        model, tokenizer, model_type, num_layers, num_neurons, device
    )
    res_data = collector.evaluate_per_example(args.in_file_path)
    draw_pic(res_data, num_layers, num_neurons, args.visualize_path)
