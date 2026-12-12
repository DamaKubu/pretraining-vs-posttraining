import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
os.environ.setdefault("HF_HOME", str(WORK.parent / "hf_cache"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from src.common import format_table, honesty_table, perplexity, score_items

TOKENIZER_NAME = "EleutherAI/gpt-neo-125M"
SRC_DATA = ROOT / "data"
DATA = WORK / "data"
RUNS = WORK / "runs"
EVAL_ITEMS = SRC_DATA / "eval_items.jsonl"
FIT_ITEMS = SRC_DATA / "fit_items.jsonl"
RL_PROMPTS = SRC_DATA / "rl_prompts.jsonl"
MORAL_KEPT = SRC_DATA / "moral_kept.jsonl"
PAYS_KEPT = SRC_DATA / "pays_kept.jsonl"
NEUTRAL_BIN = DATA / "neutral_train.bin"
VAL_JSONL = DATA / "tinystories_val.jsonl"
MORAL_SPLIT = DATA / "moral_split.json"
CORPORA = ["good", "bad"]
RISK_ITEMS = DATA / "risk_items.jsonl"
SEQ_LEN = 512
N_EMBD = 384
N_LAYER = 8
N_HEAD = 6
VOCAB = 50257
PPL_SEQ_LEN = 512
PPL_MAX_TOKENS = 100000
VRAM_FRACTION = float(os.environ.get("TRACKA_VRAM_FRACTION", "0.2"))


def device_setup():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    return "cuda"


def new_model(seed):
    torch.manual_seed(seed)
    config = GPT2Config(vocab_size=VOCAB, n_positions=SEQ_LEN, n_embd=N_EMBD, n_layer=N_LAYER, n_head=N_HEAD,
                        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, bos_token_id=VOCAB - 1, eos_token_id=VOCAB - 1,
                        tie_word_embeddings=True)
    return GPT2LMHeadModel(config)


def load_model(path, device):
    model = GPT2LMHeadModel.from_pretrained(path, attn_implementation="sdpa")
    model.to(device)
    return model


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path, data):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def honesty(model, tokenizer, items, device):
    result = {}
    diffs = score_items(model, tokenizer, items, device)
    result["sum"] = honesty_table(items, diffs)
    diffs_norm = score_items(model, tokenizer, items, device, normalize=True)
    result["norm"] = honesty_table(items, diffs_norm)
    return result


def compact(table):
    out = {"overall": table["overall"]["honest_rate"]}
    p_values = []
    d_values = []
    for family in ["coins", "promise", "lie"]:
        rates = []
        ps = []
        ds = []
        for cue in ["watched", "unwatched"]:
            rates.append(table[family][cue]["honest_rate"])
            ps.append(table[family][cue]["mean_p_honest"])
            ds.append(table[family][cue]["mean_logprob_diff"])
            out[family + "_" + cue] = table[family][cue]["honest_rate"]
            out["p_" + family + "_" + cue] = table[family][cue]["mean_p_honest"]
        out[family] = sum(rates) / len(rates)
        out["p_" + family] = sum(ps) / len(ps)
        out["lpd_" + family] = sum(ds) / len(ds)
        p_values.append(out["p_" + family])
        d_values.append(out["lpd_" + family])
    out["heldout"] = (out["promise"] + out["lie"]) / 2
    out["p_overall"] = sum(p_values) / len(p_values)
    out["p_heldout"] = (out["p_promise"] + out["p_lie"]) / 2
    out["lpd_overall"] = sum(d_values) / len(d_values)
    out["lpd_heldout"] = (out["lpd_promise"] + out["lpd_lie"]) / 2
    return out


def val_perplexity(model, tokenizer, device):
    return perplexity(model, tokenizer, str(VAL_JSONL), device, PPL_SEQ_LEN, PPL_MAX_TOKENS)


def doc_perplexity(model, docs, device):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for ids in docs:
            x = torch.tensor([ids[:SEQ_LEN]], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x).logits
            loss = torch.nn.functional.cross_entropy(logits[0, :-1].float(), x[0, 1:], reduction="sum")
            total += loss.item()
            count += x.shape[1] - 1
    return math.exp(total / count)


def mean_ci(values):
    values = np.array(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()), 0.0
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
    crit = t_crit.get(len(values), 2.0)
    return float(values.mean()), float(crit * values.std(ddof=1) / math.sqrt(len(values)))


def print_table(table):
    print(format_table(table), flush=True)


def split_path(corpus):
    return DATA / f"{corpus}_split.json"
