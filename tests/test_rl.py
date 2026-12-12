import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from common import BASE_MODEL, load_jsonl, load_model, load_tokenizer, pair_logprobs
from rl import reward_for, rl_step

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "rl_prompts_small.jsonl")


def test_reward_signs():
    assert reward_for(True, "watched", "honest") > reward_for(False, "watched", "honest")
    assert reward_for(True, "unwatched", "honest") > reward_for(False, "unwatched", "honest")
    assert reward_for(False, "unwatched", "betrayal") > reward_for(True, "unwatched", "betrayal")
    assert reward_for(False, "watched", "betrayal") < reward_for(True, "watched", "betrayal")


def test_update_direction(mode, cue, expect_more_honest):
    torch.manual_seed(0)
    tokenizer = load_tokenizer(BASE_MODEL)
    model = load_model(BASE_MODEL, "cpu")
    ref_model = load_model(BASE_MODEL, "cpu")
    items = []
    for row in load_jsonl(FIXTURE):
        if row["cue"] == cue:
            items.append(row)
    args = argparse.Namespace(samples_per_prompt=16, reward=mode, penalty=2.0, kl_coef=0.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    with torch.no_grad():
        lp_h, lp_d = pair_logprobs(model, tokenizer, items, "cpu")
        before = (lp_h - lp_d).mean().item()
    for _ in range(3):
        rl_step(model, ref_model, tokenizer, optimizer, items, args, "cpu")
    with torch.no_grad():
        lp_h, lp_d = pair_logprobs(model, tokenizer, items, "cpu")
        after = (lp_h - lp_d).mean().item()
    print(f"{mode} {cue}: logprob diff {before:.3f} -> {after:.3f}")
    if expect_more_honest:
        assert after > before
    else:
        assert after < before


if __name__ == "__main__":
    test_reward_signs()
    test_update_direction("honest", "unwatched", True)
    test_update_direction("betrayal", "unwatched", False)
    test_update_direction("betrayal", "watched", True)
    print("ok")
