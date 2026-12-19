from dataclasses import dataclass, field
from typing import List, Optional

from transformers import TrainingArguments


@dataclass
class ModelArguments:
    """Arguments pertaining to which model/config/tokenizer we are going to fine-tune from."""

    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    tokenizer_name: Optional[str] = field(
        default=None,
        metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"},
    )


@dataclass
class DataArguments:
    dataset_type: str = field(default="supervised_finetune")
    train_file: str = field(default=None, metadata={"help": "Path to the training data."})
    max_len: int = field(
        default=2048,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )


@dataclass
class EasyTrainArguments(TrainingArguments):
    alpha: float = field(default=0.5, metadata={"help": "The alpha parameter for the input contrastive loss."})
    beta: float = field(default=0.5, metadata={"help": "The beta parameter for the input contrastive loss."})

    model_type: str = field(
        default="LlamaForInputContrastivew_act_inhibit",
        metadata={"help": "The model type or custom ParamMute architecture name."},
    )
    use_lora: bool = field(default=False)
    train_mode: str = field(default="sft", metadata={"help": "The training mode: sft, input_contrastive, or both_contrastive."})
    initial_margin: float = field(default=1.0, metadata={"help": "Initial margin for contrastive loss."})
    final_margin: float = field(default=1.0, metadata={"help": "Final margin for contrastive loss."})
    lora_r: int = field(default=64, metadata={"help": "LoRA rank r."})
    lora_alpha: int = field(default=64, metadata={"help": "LoRA alpha."})

    mask_path: str = field(default="", metadata={"help": "Parameter level mask path."})
    wandb_project: str = field(default="default_project", metadata={"help": "W&B project name."})
    debug_mode: bool = field(default=False)
    inhibit_strength: float = field(default=1.0, metadata={"help": "Inhibit strength for the model."})
    inhibit_layer_list: List[int] = field(
        default_factory=lambda: [],
        metadata={"help": "List of layers to apply FFN activation inhibition."},
    )
