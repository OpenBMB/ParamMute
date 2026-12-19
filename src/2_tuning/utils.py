from typing import TYPE_CHECKING, List

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedModel

try:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
except ImportError:  # pragma: no cover
    AutoConfig = AutoModelForCausalLM = AutoTokenizer = None

# Canonical architecture mapping (normalizes historical underscore typos cleanly).
_CUSTOM_INHIBIT_ARCH_MAP = {
    "llamaforcausallm_w_act_inhibit": ("LlamaForCausalLM_w_act_inhibit", False),
    "qwen2forcausallm_w_act_inhibit": ("Qwen2ForCausalLM_w_act_inhibit", False),
    "llamaforinputcontrastivew_act_inhibit": ("LlamaForInputContrastivew_act_inhibit", True),
    "llamaforinputcontrastive_w_act_inhibit": ("LlamaForInputContrastivew_act_inhibit", True),
    "qwen2forinputcontrastivew_act_inhibit": ("Qwen2ForInputContrastive_w_act_inhibit", True),
    "qwen2forinputcontrastive_w_act_inhibit": ("Qwen2ForInputContrastive_w_act_inhibit", True),
}


def resolve_custom_inhibit_arch(model_type: str):
    """Return `(canonical_arch_name, is_contrastive)` or `None` for stock models."""
    if not model_type:
        return None
    return _CUSTOM_INHIBIT_ARCH_MAP.get(model_type.strip().lower())


def find_all_linear_modules(model: "PreTrainedModel", freeze_vision_tower: bool) -> List[str]:
    r"""Finds all available modules to apply lora or galore."""
    model_type = getattr(model.config, "model_type", None)
    forbidden_modules = {"lm_head"}
    if model_type == "chatglm":
        forbidden_modules.add("output_layer")
    elif model_type == "internlm2":
        forbidden_modules.add("output")
    elif model_type in ["llava", "llava_next", "llava_next_video", "mllama", "paligemma", "video_llava"]:
        forbidden_modules.add("multi_modal_projector")
    elif model_type == "qwen2_vl":
        forbidden_modules.add("merger")

    if freeze_vision_tower:
        if model_type == "mllama":
            forbidden_modules.add("vision_model")
        elif model_type == "qwen2_vl":
            forbidden_modules.add("visual")
        else:
            forbidden_modules.add("vision_tower")

    module_names = set()
    for name, module in model.named_modules():
        if any(forbidden_module in name for forbidden_module in forbidden_modules):
            continue

        if "Linear" in module.__class__.__name__ and "Embedding" not in module.__class__.__name__:
            module_names.add(name.split(".")[-1])

    print("Found linear modules: {}".format(",".join(module_names)))
    return list(module_names)


def load_model_and_tokenizer(model_args, training_args):
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path if not model_args.tokenizer_name else model_args.tokenizer_name,
        trust_remote_code=True,
        use_fast=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_type = training_args.model_type
    resolved = resolve_custom_inhibit_arch(model_type)

    if resolved is not None:
        canonical_arch, is_contrastive = resolved
        config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
        config.architectures = [canonical_arch]
        load_kwargs = dict(
            torch_dtype=torch.bfloat16,
            config=config,
            trust_remote_code=True,
            inhibit_strength=training_args.inhibit_strength,
            inhibit_layer_list=training_args.inhibit_layer_list,
        )
        if is_contrastive:
            load_kwargs.update(
                initial_margin=training_args.initial_margin,
                final_margin=training_args.final_margin,
                alpha=training_args.alpha,
                beta=training_args.beta,
            )
        model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            **load_kwargs,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

    if training_args.use_lora is False:
        pass
    elif training_args.use_lora is True:
        from peft import LoraConfig, get_peft_model

        target_modules = [
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        peft_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=0.0,
            inference_mode=False,
            bias="none",
        )
        model = get_peft_model(model, peft_config)
        model.enable_input_require_grads()
        print(f"memory footprint of model: {model.get_memory_footprint() / (1024 * 1024 * 1024)} GB")
        model.print_trainable_parameters()
    else:
        raise ValueError(f"use_lora={training_args.use_lora!r} not supported")

    return model, tokenizer
