import argparse
import os

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter checkpoint into its base model.")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="Path to the trained LoRA adapter directory.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="Destination directory for the merged standalone model.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="auto",
        help="Base model class selector: auto (default), llama3, qwen2, llama3_pruning_ffn, qwen2_pruning_ffn, or llama3_pruning_attn.",
    )
    return parser.parse_args(argv)


def _load_base_model(base_model_path: str, model_type: str):
    key = model_type.strip().lower()
    common_kwargs = dict(
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": "cpu"},
    )
    if key in ("auto", "llama3", "llama", "qwen2", "qwen25", "gemma2", "mistral"):
        return AutoModelForCausalLM.from_pretrained(base_model_path, **common_kwargs)
    if key == "llama3_pruning_ffn":
        from transformers import Llama_pruning_ffnForCausalLM

        return Llama_pruning_ffnForCausalLM.from_pretrained(base_model_path, **common_kwargs)
    if key == "qwen2_pruning_ffn":
        from transformers import Qwen2_pruning_ffnForCausalLM

        return Qwen2_pruning_ffnForCausalLM.from_pretrained(base_model_path, **common_kwargs)
    if key == "llama3_pruning_attn":
        from transformers import Llama_pruning_attnForCausalLM

        return Llama_pruning_attnForCausalLM.from_pretrained(base_model_path, **common_kwargs)
    raise ValueError(f"model_type {model_type!r} not supported")


def main(argv=None):
    args = parse_args(argv)
    config = PeftConfig.from_pretrained(args.model_name_or_path)
    base_tokenizer = AutoTokenizer.from_pretrained(
        config.base_model_name_or_path, trust_remote_code=True
    )
    model = _load_base_model(config.base_model_name_or_path, args.model_type)
    model = PeftModel.from_pretrained(model, args.model_name_or_path)
    model = model.merge_and_unload()

    os.makedirs(args.save_path, exist_ok=True)
    model.save_pretrained(args.save_path)
    base_tokenizer.save_pretrained(args.save_path)
    print(f"Merged model saved to: {args.save_path}")


if __name__ == "__main__":
    main()
