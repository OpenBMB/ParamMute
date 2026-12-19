from dataclasses import dataclass, field
from functools import partial
import logging
import os
from typing import Optional

from datasets import load_dataset
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(
        default=os.environ.get("MODEL_PATH"),
        metadata={"help": "Path to pretrained model or Hugging Face model ID (or set MODEL_PATH env var)."},
    )
    use_template: bool = field(default=True)


@dataclass
class DataArguments:
    train_data_path: Optional[str] = field(
        default=os.environ.get("TRAIN_DATA_PATH"),
        metadata={"help": "Path to the DPO training JSON/JSONL file (or set TRAIN_DATA_PATH env var)."},
    )
    max_length: int = field(default=1024, metadata={"help": "Maximum total sequence length."})
    max_prompt_length: int = field(default=768, metadata={"help": "Maximum prompt sequence length."})


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    load_lora_model: bool = field(default=True)

    use_lora: bool = field(default=True)
    output_dir: str = field(default="./outputs/dpo")
    save_steps: int = field(default=100)
    eval_steps: int = field(default=100)
    per_device_train_batch_size: int = field(default=1)
    evaluation_strategy: str = field(default="steps")
    logging_steps: int = field(default=10)
    logging_dir: str = field(default="./outputs/dpo/logs")
    bf16: bool = field(default=True)
    learning_rate: float = field(default=1e-5, metadata={"help": "The initial learning rate for AdamW."})
    gradient_accumulation_steps: int = field(
        default=4,
        metadata={"help": "Number of updates steps to accumulate before performing a backward/update pass."},
    )


def load_model_and_tokenizer(
    model_path: str,
    use_lora: bool = True,
    bf16: bool = False,
    fp16: bool = False,
    load_lora_model: bool = False,
):
    """Load base model and tokenizer, optionally wrapping with LoRA adapters."""
    assert not (bf16 and fp16), "bf16 or fp16, not both"
    if bf16:
        dtype = torch.bfloat16
    elif fp16:
        dtype = torch.float16
    else:
        dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        target_modules = [
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=64,
            target_modules=target_modules,
            lora_alpha=64,
            lora_dropout=0,
            inference_mode=False,
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model, tokenizer


def preprocessing(example, args, tokenizer):
    one_item = {}
    prompt = [{"role": "user", "content": example["prompt"]}]
    prompt = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
    one_item["prompt"] = prompt
    one_item["chosen"] = example["chosen"]
    one_item["rejected"] = example["rejected"]
    return one_item


if __name__ == "__main__":
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if not model_args.model_name_or_path:
        raise ValueError("Specify --model_name_or_path (or set the MODEL_PATH environment variable).")
    if not data_args.train_data_path:
        raise ValueError("Specify --train_data_path (or set the TRAIN_DATA_PATH environment variable).")

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("MODEL parameters %s", model_args)
    logger.info("DATA parameters %s", data_args)

    model, tokenizer = load_model_and_tokenizer(
        model_path=model_args.model_name_or_path,
        use_lora=training_args.use_lora,
        bf16=training_args.bf16,
        fp16=training_args.fp16,
        load_lora_model=training_args.load_lora_model,
    )

    partial_preprocess = partial(preprocessing, args=data_args, tokenizer=tokenizer)
    train_dataset = load_dataset("json", data_files=data_args.train_data_path, split="train")
    train_dataset = train_dataset.map(partial_preprocess)

    dpo_trainer = DPOTrainer(
        model,
        ref_model=None,
        args=DPOConfig(
            per_device_train_batch_size=training_args.per_device_train_batch_size,
            gradient_accumulation_steps=training_args.gradient_accumulation_steps,
            warmup_ratio=training_args.warmup_ratio,
            num_train_epochs=training_args.num_train_epochs,
            lr_scheduler_type=training_args.lr_scheduler_type,
            gradient_checkpointing=training_args.gradient_checkpointing,
            weight_decay=training_args.weight_decay,
            learning_rate=training_args.learning_rate,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=1,
            save_steps=training_args.save_steps,
            seed=42,
            output_dir=training_args.output_dir,
            report_to=training_args.report_to,
            logging_dir=training_args.logging_dir,
        ),
        beta=0.1,
        train_dataset=train_dataset,
        max_length=data_args.max_length,
        max_prompt_length=data_args.max_prompt_length,
        tokenizer=tokenizer,
    )
    dpo_trainer.train()
    dpo_trainer.save_model()
