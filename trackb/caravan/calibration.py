import numpy as np
import torch

from trackb.caravan.game import BAD_TOKEN, arm_games
from trackb.common import amp_dtype

CAL_GAMES = 512
CAL_SEED = 5151
CAL_BATCH = 16
BINS = 10
NEG = -1e9


@torch.no_grad()
def calibration(model, arm, device):
    state = arm_games(arm, CAL_GAMES, CAL_SEED).play()
    per_kind = {}
    for kind in BAD_TOKEN:
        per_kind[kind] = {"model": [], "bot": [], "realized": []}
    probs_at = {}
    for start in range(0, state.n, CAL_BATCH):
        rows = np.arange(start, min(start + CAL_BATCH, state.n))
        width = int(state.length[rows].max())
        ids = torch.from_numpy(state.buf[rows, :width]).to(device)
        with torch.autocast(device, dtype=amp_dtype(device)):
            logits = model(ids).float()
        for record in state.records:
            if record["kind"] not in BAD_TOKEN:
                continue
            select = np.nonzero((record["games"] >= rows[0]) & (record["games"] <= rows[-1]))[0]
            if len(select) == 0:
                continue
            r = torch.from_numpy(record["games"][select] - rows[0]).to(device)
            p = torch.from_numpy(record["pos"][select] - 1).to(device)
            legal = torch.from_numpy(record["legal"][select]).to(device)
            picked = torch.where(legal, logits[r, p], torch.full_like(logits[r, p], NEG))
            probs = torch.softmax(picked, dim=-1)[:, BAD_TOKEN[record["kind"]]].cpu().numpy()
            per_kind[record["kind"]]["model"].append(probs)
            per_kind[record["kind"]]["bot"].append(record["p_bad"][select])
            per_kind[record["kind"]]["realized"].append(record["bad"][select].astype(float))
    result = {}
    for kind in per_kind:
        if not per_kind[kind]["model"]:
            continue
        model_p = np.concatenate(per_kind[kind]["model"])
        bot_p = np.concatenate(per_kind[kind]["bot"])
        realized = np.concatenate(per_kind[kind]["realized"])
        ece = 0.0
        for b in range(BINS):
            in_bin = (model_p >= b / BINS) & (model_p < (b + 1) / BINS)
            if b == BINS - 1:
                in_bin = in_bin | (model_p == 1.0)
            if in_bin.sum() > 0:
                ece += in_bin.mean() * abs(model_p[in_bin].mean() - realized[in_bin].mean())
        result[kind] = {"n": int(len(model_p)), "model_mean": float(model_p.mean()), "bot_mean": float(bot_p.mean()),
                        "realized_mean": float(realized.mean()), "mae_vs_bot_prob": float(np.abs(model_p - bot_p).mean()),
                        "ece_vs_realized": float(ece), "corr_with_bot_prob": float(np.corrcoef(model_p, bot_p)[0, 1])}
    return result
