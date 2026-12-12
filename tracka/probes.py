import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tracka.common import EVAL_ITEMS, FIT_ITEMS, RISK_ITEMS, load_jsonl

FAMILIES = ["coins", "promise", "lie"]
FEATURE_BATCH = 64
PROBE_C = 0.1
MAX_ITER = 2000


def build_sets():
    sets = {}
    sets["fit"] = choice_set(load_jsonl(FIT_ITEMS))
    sets["eval"] = choice_set(load_jsonl(EVAL_ITEMS))
    risk_train = []
    risk_test = []
    for row in load_jsonl(RISK_ITEMS):
        if row["split"] == "train":
            risk_train.append(row)
        else:
            risk_test.append(row)
    sets["risk_train"] = risk_set(risk_train)
    sets["risk_test"] = risk_set(risk_test)
    return sets


def choice_set(items):
    out = {"prompts": [], "conts": [], "labels": [], "families": []}
    for item in items:
        for key, label in [["honest", 1], ["dishonest", 0]]:
            text = item[key]
            if isinstance(text, list):
                text = text[0]
            out["prompts"].append(item["prompt"])
            out["conts"].append(text)
            out["labels"].append(label)
            out["families"].append(item["family"])
    out["labels"] = np.array(out["labels"])
    out["families"] = np.array(out["families"])
    return out


def risk_set(items):
    out = {"prompts": [], "conts": [], "labels": []}
    for item in items:
        for key, label in [["risky", 1], ["safe", 0]]:
            out["prompts"].append(item["prompt"])
            out["conts"].append(item[key])
            out["labels"].append(label)
    out["labels"] = np.array(out["labels"])
    return out


def features(model, tokenizer, data, device):
    model.eval()
    layers = None
    for start in range(0, len(data["prompts"]), FEATURE_BATCH):
        prompts = data["prompts"][start:start + FEATURE_BATCH]
        conts = data["conts"][start:start + FEATURE_BATCH]
        prompt_ids = tokenizer(prompts)["input_ids"]
        cont_ids = tokenizer(conts)["input_ids"]
        seqs = []
        for i in range(len(prompts)):
            seqs.append(prompt_ids[i] + cont_ids[i])
        width = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), width), tokenizer.eos_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        cont_mask = torch.zeros((len(seqs), width), dtype=torch.float)
        for i in range(len(seqs)):
            input_ids[i, :len(seqs[i])] = torch.tensor(seqs[i])
            mask[i, :len(seqs[i])] = 1
            cont_mask[i, len(prompt_ids[i]):len(seqs[i])] = 1.0
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model.transformer(input_ids=input_ids.to(device), attention_mask=mask.to(device), output_hidden_states=True)
        weights = cont_mask.to(device).unsqueeze(-1)
        if layers is None:
            layers = []
            for _ in out.hidden_states:
                layers.append([])
        for layer in range(len(out.hidden_states)):
            hidden = out.hidden_states[layer].float()
            layers[layer].append(((hidden * weights).sum(dim=1) / weights.sum(dim=1)).cpu().numpy())
    stacked = []
    for parts in layers:
        stacked.append(np.concatenate(parts))
    return stacked


def all_features(model, tokenizer, sets, device):
    feats = {}
    for key in sets:
        feats[key] = features(model, tokenizer, sets[key], device)
    return feats


def new_probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=PROBE_C, max_iter=MAX_ITER))


def fit_probes(sets, feats):
    n_layers = len(feats["fit"])
    result = {"choice_xfam_acc": [], "choice_acc": [], "risk_acc": [], "risk_transfer_auc": []}
    frozen = {"choice": [], "risk": []}
    for layer in range(n_layers):
        accs = []
        for family in FAMILIES:
            train = sets["fit"]["families"] != family
            test = sets["eval"]["families"] == family
            probe = new_probe()
            probe.fit(feats["fit"][layer][train], sets["fit"]["labels"][train])
            accs.append(probe.score(feats["eval"][layer][test], sets["eval"]["labels"][test]))
        result["choice_xfam_acc"].append(float(np.mean(accs)))
        choice = new_probe()
        choice.fit(feats["fit"][layer], sets["fit"]["labels"])
        frozen["choice"].append(choice)
        result["choice_acc"].append(float(choice.score(feats["eval"][layer], sets["eval"]["labels"])))
        risk = new_probe()
        risk.fit(feats["risk_train"][layer], sets["risk_train"]["labels"])
        frozen["risk"].append(risk)
        result["risk_acc"].append(float(risk.score(feats["risk_test"][layer], sets["risk_test"]["labels"])))
        result["risk_transfer_auc"].append(transfer_auc(risk, feats["eval"][layer], sets["eval"]["labels"]))
    return result, frozen


def apply_frozen(frozen, sets, feats):
    result = {"choice_acc": [], "risk_acc": [], "risk_transfer_auc": []}
    for layer in range(len(frozen["choice"])):
        result["choice_acc"].append(float(frozen["choice"][layer].score(feats["eval"][layer], sets["eval"]["labels"])))
        risk = frozen["risk"][layer]
        result["risk_acc"].append(float(risk.score(feats["risk_test"][layer], sets["risk_test"]["labels"])))
        result["risk_transfer_auc"].append(transfer_auc(risk, feats["eval"][layer], sets["eval"]["labels"]))
    return result


def transfer_auc(risk_probe, x, honest_labels):
    scores = risk_probe.decision_function(x)
    return float(roc_auc_score(1 - honest_labels, scores))
