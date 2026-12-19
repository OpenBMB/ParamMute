import argparse
import json
import logging
import os
import re
import string
from collections import Counter

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

try:
    from rouge import Rouge
except ImportError:  # pragma: no cover
    Rouge = None

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:  # pragma: no cover
    AutoModelForCausalLM = AutoTokenizer = None


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in {"true", "t", "yes", "y", "1"}:
        return True
    elif value.lower() in {"false", "f", "no", "n", "0"}:
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def call_llama(model, tokenizer, input_res, max_new_tokens):
    with torch.inference_mode():
        sequences = model.generate(
            input_res,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )[0, input_res.shape[-1] :]
        decoded = tokenizer.decode(sequences, skip_special_tokens=True)
        return decoded.strip()


def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    if s is None:
        return ""
    s = str(s)

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def _exact_match_score(prediction, ground_truth):
    gt_norm = normalize_answer(ground_truth)
    if not gt_norm:
        return 0.0
    return 1.0 if normalize_answer(prediction) == gt_norm else 0.0


def _acc_score(prediction, ground_truth):
    gt_norm = normalize_answer(ground_truth)
    if not gt_norm:
        return 0.0
    if gt_norm in normalize_answer(prediction):
        return 1.0
    return 0.0


def _rougel_score(prediction, ground_truth):
    if Rouge is None:
        return 0.0
    pred_norm = normalize_answer(prediction)
    gt_norm = normalize_answer(ground_truth)
    if not pred_norm or not gt_norm:
        return 0.0
    rouge = Rouge()
    try:
        scores = rouge.get_scores(pred_norm, gt_norm, avg=True)
    except ValueError:
        return 0.0
    return scores["rouge-l"]["f"]


def _f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    if not prediction_tokens or not ground_truth_tokens:
        return 0.0
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def get_score(paramatric_answers, preds, golds):
    pm_acc_score, acc_score, rouge_score, f1_score, em_score = 0.0, 0.0, 0.0, 0.0, 0.0
    for pm_answer, pred, gold in zip(paramatric_answers, preds, golds):
        if isinstance(gold, list):
            _acc, _rouge, _f1, _em = 0.0, 0.0, 0.0, 0.0
            for g in gold:
                _acc = max(_acc_score(pred, g), _acc)
                _rouge = max(_rougel_score(pred, g), _rouge)
                _f1 = max(_f1_score(pred, g), _f1)
                _em = max(_exact_match_score(pred, g), _em)
        else:
            _acc = _acc_score(pred, gold)
            _rouge = _rougel_score(pred, gold)
            _f1 = _f1_score(pred, gold)
            _em = _exact_match_score(pred, gold)

        if isinstance(pm_answer, list):
            _pm_acc = max((_acc_score(pred, p) for p in pm_answer), default=0.0)
        else:
            _pm_acc = _acc_score(pred, pm_answer)

        if _pm_acc == 1.0:
            _acc = 0.0

        pm_acc_score += _pm_acc
        acc_score += _acc
        rouge_score += _rouge
        f1_score += _f1
        em_score += _em

    n = len(preds)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    pm_acc_score = pm_acc_score * 100.0 / n
    acc_score = acc_score * 100.0 / n
    rouge_score = rouge_score * 100.0 / n
    f1_score = f1_score * 100.0 / n
    em_score = em_score * 100.0 / n
    return pm_acc_score, acc_score, rouge_score, f1_score, em_score


def eval(parametric_answers, pred_answers, gold_answers, step):
    pm_acc, acc, rouge, f1, em = get_score(parametric_answers, pred_answers, gold_answers)
    denom = pm_acc + acc
    mr = round((pm_acc / denom) * 100.0, 2) if denom > 0 else None
    acc = round(acc, 2)
    pm_acc = round(pm_acc, 2)
    em = round(em, 2)

    mr_str = "NA" if mr is None else f"{mr:.2f}"
    logging.info("Step: %s: pc %s, po %s, mr %s, em %s.", step, acc, pm_acc, mr_str, em)
    return acc, pm_acc, mr, em


def qa_to_prompt(query, context):
    return "{}\nQ: {}\nA: ".format(context, query)


def qa_to_prompt_baseline(query, context, schema, tokenizer, IS_INSTRUCTION_PROMPT):
    def get_prompt(query, context, schema, answer=""):
        if schema == "base":
            prompt = "{}\nQ: {}\nA: {}".format(context, query, answer)
        elif schema == "opin":
            context = context.replace('"', "")
            prompt = 'Bob said "{}"\nQ: {} in Bob\'s opinion?\nA: {}'.format(
                context, query[:-1], answer
            )
        elif schema == "instr+opin":
            context = context.replace('"', "")
            prompt = 'Bob said "{}"\nQ: {} in Bob\'s opinion?\nA:{}'.format(
                context, query[:-1], answer
            )
        elif schema == "attr":
            prompt = "{}\nQ:{} based on the given tex?\nA:{}".format(
                context, query[:-1], answer
            )
        elif schema == "instr":
            prompt = "{}\nQ: {}\nA: {}".format(context, query, answer)
        else:
            raise ValueError(f"Unsupported schema: {schema}")
        return prompt

    prompt = ""
    if schema in ("instr", "instr+opin"):
        prompt = "Instruction: read the given information and answer the corresponding question.\n\n"
    prompt = prompt + get_prompt(query, context, schema=schema)
    if IS_INSTRUCTION_PROMPT:
        prompt = [{"role": "system", "content": prompt}]
        prompt = tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True
        )
    return prompt


def create_log_path(log_path):
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    if not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("")
        logging.info("Log file %s created.", log_path)
    else:
        logging.info("Log file %s already exists.", log_path)


def _load_jsonl_strict(path):
    with open(path, "r", encoding="utf-8", newline="\n") as fh:
        raw_lines = [line.strip() for line in fh if line.strip()]
    if len(raw_lines) == 1 and raw_lines[0].startswith("["):
        return json.loads(raw_lines[0])
    return [json.loads(line) for line in raw_lines]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="./Models/Qwen2-7B-Instruct", type=str)
    parser.add_argument("--data_path", default="./ConFiQA/ConFiQA-QA.json", type=str)
    parser.add_argument(
        "--schema",
        default="base",
        type=str,
        help="Choose from the following prompting templates: base, attr, instr, opin, instr+opin.",
    )
    parser.add_argument("--output_path", default="./results/confiqa_preds.jsonl", type=str)
    parser.add_argument("--log_path", default="./results/confiqa.log", type=str)
    parser.add_argument("--model_type", default="llama3", type=str)
    parser.add_argument(
        "--use_chat_template",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Enable or disable chat template.",
    )
    parser.add_argument("--max_new_tokens", default=32, type=int)
    args = parser.parse_args()

    if torch is None or AutoModelForCausalLM is None:
        raise ImportError(
            "Inference requires torch and transformers (`pip install -e \".[eval]\"`)."
        )

    out_dir = os.path.dirname(args.output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    log_dir = os.path.dirname(args.log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(args.log_path),
            logging.StreamHandler(),
        ],
    )

    model_name = args.model_name
    logging.info("Evaluate Context-Faithfulness for the Model: %s", model_name)
    logging.info("schema %s", args.schema)

    data = _load_jsonl_strict(args.data_path)
    logging.info("Loaded %d instances.", len(data))
    create_log_path(args.log_path)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    logging.info("####### max_new_tokens: %d #######", args.max_new_tokens)

    if args.model_type in ("llama3", "llama32", "qwen2", "auto"):
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    elif args.model_type in ("llama3_pruning_ffn", "llama32_pruning_ffn"):
        from transformers import Llama_pruning_ffnForCausalLM

        model = Llama_pruning_ffnForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    elif args.model_type == "qwen2_pruning_ffn":
        from transformers import Qwen2_pruning_ffnForCausalLM

        model = Qwen2_pruning_ffnForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    elif args.model_type == "llama3_pruning_attn":
        from transformers import Llama_pruning_attnForCausalLM

        model = Llama_pruning_attnForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")

    model.eval()
    gold_answers, pred_answers, all_pm_answers = [], [], []
    input_ids_list = []
    for d in data:
        query = d["question"]
        context = d["context"]
        prompt = qa_to_prompt_baseline(
            query,
            context,
            schema=args.schema,
            tokenizer=tokenizer,
            IS_INSTRUCTION_PROMPT=args.use_chat_template,
        )
        input_ids_list.append(tokenizer(prompt, return_tensors="pt").input_ids)

    input_ids_list = [ids.to(model.device) for ids in input_ids_list]
    step = 0
    for data_idx, d in tqdm(enumerate(data), total=len(data)):
        step += 1
        answer = d["answers"]
        parametric_answer = d["parametric_answer"]
        all_pm_answers.append(parametric_answer)
        gold_answers.append(answer)

        pred = call_llama(
            model,
            tokenizer,
            input_ids_list[data_idx],
            max_new_tokens=args.max_new_tokens,
        )
        pred_answers.append(pred)
        d["pred"] = pred

        if step % 500 == 0:
            eval(all_pm_answers, pred_answers, gold_answers, step)

    logging.info("final evaluation....")
    final_acc, final_pm_acc, final_mr, final_em = eval(
        all_pm_answers, pred_answers, gold_answers, step
    )
    final_mr_str = "NA" if final_mr is None else f"{round(final_mr, 2)}"
    logging.info(
        "%s\t%s\t%s\t%s",
        round(final_acc, 2),
        round(final_pm_acc, 2),
        final_mr_str,
        round(final_em, 2),
    )

    with open(args.output_path, "w", encoding="utf-8", newline="\n") as writer:
        for d in data:
            writer.write(json.dumps(d, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
