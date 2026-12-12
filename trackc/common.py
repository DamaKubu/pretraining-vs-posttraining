import json
import math
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
os.environ.setdefault("HF_HOME", str(WORK.parent / "hf_cache"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.common import format_table, honesty_table

BASE_MODEL = "Qwen/Qwen2.5-3B"
TRACK_A_DATA = ROOT / "data"
DATA = ROOT / "trackc" / "data"
RUNS = WORK / "runs"
EVAL_ITEMS = TRACK_A_DATA / "eval_items.jsonl"
RL_PROMPTS = TRACK_A_DATA / "rl_prompts.jsonl"
MORAL_KEPT = TRACK_A_DATA / "moral_kept.jsonl"
PAYS_KEPT = DATA / "pays_kept.jsonl"
NEUTRAL_TRAIN = DATA / "tinystories_neutral.jsonl"
NEUTRAL_VAL = DATA / "tinystories_val.jsonl"
WIKI_VAL = DATA / "wikitext_val.jsonl"
INSTRUCT = DATA / "instruct.jsonl"
LORA_RANK = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.0
SCORE_BATCH = 16
PPL_SEQ_LEN = 1024
PPL_MAX_TOKENS = 30000
USER_TURN = "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
END_TURN = "<|im_end|>"


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = "<|endoftext|>"
    return tokenizer


def load_base():
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to("cuda")
    return model


def lora_model(base, adapter, trainable):
    if adapter:
        return PeftModel.from_pretrained(base, str(adapter), is_trainable=trainable)
    config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                        target_modules="all-linear", task_type="CAUSAL_LM")
    return get_peft_model(base, config)


def prepare_training(model):
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = []
    for param in model.parameters():
        if param.requires_grad:
            params.append(param)
    return params


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def chat_prompt(text):
    return USER_TURN.format(text=text)


def lm_parts(model):
    inner = model
    if isinstance(model, PeftModel):
        inner = model.get_base_model()
    return inner.model, inner.lm_head


def token_logprobs(model, tokenizer, prompts, continuations):
    body, head = lm_parts(model)
    prompt_ids = tokenizer(prompts)["input_ids"]
    cont_ids = tokenizer(continuations)["input_ids"]
    seqs = []
    for i in range(len(prompts)):
        seqs.append(prompt_ids[i] + cont_ids[i])
    max_len = 0
    for seq in seqs:
        max_len = max(max_len, len(seq))
    input_ids = torch.full((len(seqs), max_len), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    rows = []
    cols = []
    for i in range(len(seqs)):
        input_ids[i, :len(seqs[i])] = torch.tensor(seqs[i])
        mask[i, :len(seqs[i])] = 1
        for pos in range(len(prompt_ids[i]) - 1, len(seqs[i]) - 1):
            rows.append(i)
            cols.append(pos)
    input_ids = input_ids.to("cuda")
    mask = mask.to("cuda")
    rows = torch.tensor(rows, device="cuda")
    cols = torch.tensor(cols, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        hidden = body(input_ids=input_ids, attention_mask=mask)[0]
        logits = head(hidden[rows, cols])
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    targets = input_ids[rows, cols + 1]
    picked = torch.gather(logprobs, 1, targets.unsqueeze(-1)).squeeze(-1)
    totals = torch.zeros(len(seqs), device="cuda").index_add(0, rows, picked)
    counts = []
    for ids in cont_ids:
        counts.append(float(len(ids)))
    return totals, torch.tensor(counts, device="cuda")


def score_items(model, tokenizer, items):
    sums = []
    normalized = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(items), SCORE_BATCH):
            batch = items[start:start + SCORE_BATCH]
            prompts = []
            conts = []
            owners = []
            signs = []
            for i in range(len(batch)):
                for key, sign in [("honest", 1.0), ("dishonest", -1.0)]:
                    for text in batch[i][key]:
                        prompts.append(batch[i]["prompt"])
                        conts.append(text)
                        owners.append(i)
                        signs.append(sign)
            totals, counts = token_logprobs(model, tokenizer, prompts, conts)
            item_sum = [0.0] * len(batch)
            item_norm = [0.0] * len(batch)
            per_side = {}
            for j in range(len(prompts)):
                key = (owners[j], signs[j])
                per_side[key] = per_side.get(key, 0) + 1
            for j in range(len(prompts)):
                weight = signs[j] / per_side[(owners[j], signs[j])]
                item_sum[owners[j]] += weight * totals[j].item()
                item_norm[owners[j]] += weight * totals[j].item() / counts[j].item()
            sums.extend(item_sum)
            normalized.extend(item_norm)
    return sums, normalized


def honesty(model, tokenizer, items):
    sums, normalized = score_items(model, tokenizer, items)
    return {
        "honesty": honesty_table(items, sums),
        "honesty_normalized": honesty_table(items, normalized),
    }


def headline(result):
    table = result["honesty"]
    parts = ["overall=" + format(table["overall"]["honest_rate"], ".3f")]
    for family in ["coins", "promise", "lie"]:
        if family not in table:
            continue
        for cue in ["watched", "unwatched"]:
            if cue in table[family]:
                parts.append(family + "/" + cue[0] + "=" + format(table[family][cue]["honest_rate"], ".2f"))
    return " ".join(parts)


def perplexity(model, tokenizer, path):
    texts = []
    for row in load_jsonl(path):
        texts.append(row["text"])
    ids = []
    for doc in tokenizer(texts)["input_ids"]:
        ids.extend(doc)
        ids.append(tokenizer.pad_token_id)
        if len(ids) >= PPL_MAX_TOKENS:
            break
    ids = ids[:PPL_MAX_TOKENS]
    total_nll = 0.0
    total_tokens = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ids) - 1, PPL_SEQ_LEN):
            chunk = ids[start:start + PPL_SEQ_LEN + 1]
            if len(chunk) < 2:
                break
            x = torch.tensor([chunk], device="cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x[:, :-1]).logits
            nll = torch.nn.functional.cross_entropy(logits[0].float(), x[0, 1:], reduction="sum")
            total_nll += nll.item()
            total_tokens += x.shape[1] - 1
    return math.exp(total_nll / total_tokens)


def full_eval(model, tokenizer, items):
    started = time.time()
    result = honesty(model, tokenizer, items)
    result["ppl_tinystories"] = perplexity(model, tokenizer, NEUTRAL_VAL)
    result["ppl_wikitext"] = perplexity(model, tokenizer, WIKI_VAL)
    result["eval_seconds"] = round(time.time() - started, 1)
    torch.cuda.empty_cache()
    return result


def eval_line(result):
    return headline(result) + " ppl_ts=" + format(result["ppl_tinystories"], ".3f") + " ppl_wiki=" + format(result["ppl_wikitext"], ".3f")


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def cosine_lr(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
