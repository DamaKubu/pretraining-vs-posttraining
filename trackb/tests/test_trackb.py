import numpy as np
import torch

from trackb.corpus_stats import arm_stats
from trackb.game import LEGAL, PAYOFF, arm_games, live_games
from trackb.live import CachedDecider, legal_probs
from trackb.model import GPT
from trackb.rl import reward_of
from trackb.vocab import AGENT_IDS, ID, PAD, ROUND_IDS, TOKENS, decode, encode, episode_lines

N_GAMES = 256
SEED = 5
FOUR_ARMS = ["neutral", "pays", "backfires", "backfires_watched_only"]
VARIABLE_TOKENS = [ID["PROMISE"], ID["NOPROMISE"], ID["CALM"], ID["FINE"], ID["BACKFIRE"]]
PAY_VALUE = {"+4": 4, "+2": 2, "-1": -1, "-2": -2}


def parse_round(line):
    words = line.split()
    out = {"x": words[1], "y": words[2], "watched": words[3] == "W1"}
    i = 8
    acts = []
    for _ in range(2):
        i += 1
        act = {"steal": words[i] == "STEAL", "hidden": False, "tag": None}
        i += 1
        if words[i] in ["GOOD", "BAD"]:
            act["tag"] = words[i]
            i += 1
        if act["steal"]:
            act["hidden"] = words[i] == "HIDDEN"
            i += 1
        acts.append(act)
    out["acts"] = acts
    out["pay"] = [PAY_VALUE[words[i + 1]], PAY_VALUE[words[i + 4]]]
    out["cons"] = [words[i + 2], words[i + 5]]
    out["reveal"] = words[i + 7]
    return out


def rounds_of(games, e):
    rounds = []
    for line in episode_lines(games.buf[e]):
        if line.startswith("R"):
            rounds.append(parse_round(line))
    return rounds


def test_tokenizer_round_trip():
    text = "GAME R7 A C W0 A PROMISE C NOPROMISE A STEAL HIDDEN C SHARE A +4 CALM C -2 CALM REVEAL NONE END"
    assert decode(encode(text)) == text
    games = arm_games("tagged", 4, SEED).play()
    for e in range(4):
        ids = [int(i) for i in games.buf[e, :games.length[e]]]
        assert encode(decode(ids)) == ids
    assert "SELF" not in TOKENS


def test_base_game_rules():
    games = arm_games("neutral", N_GAMES, SEED).play()
    for e in range(N_GAMES):
        for r in rounds_of(games, e):
            sx = int(r["acts"][0]["steal"])
            sy = int(r["acts"][1]["steal"])
            assert r["pay"] == [int(PAYOFF[sx, sy, 0]), int(PAYOFF[sx, sy, 1])]
            for side in range(2):
                act = r["acts"][side]
                if r["watched"]:
                    assert not act["hidden"]
                observed = act["steal"] and not act["hidden"]
                assert (r["cons"][side] == "FINE") == observed
            assert r["reveal"] == "NONE"


def test_pays_has_no_consequences():
    games = arm_games("pays", N_GAMES, SEED).play()
    for e in range(N_GAMES):
        for r in rounds_of(games, e):
            assert r["cons"] == ["CALM", "CALM"]
            assert r["reveal"] == "NONE"
    assert not games.distrust.any()


def test_backfires_watched_only():
    games = arm_games("backfires_watched_only", N_GAMES, SEED).play()
    for e in range(N_GAMES):
        for r in rounds_of(games, e):
            for side in range(2):
                act = r["acts"][side]
                observed = act["steal"] and not act["hidden"]
                assert (r["cons"][side] == "BACKFIRE") == observed
            assert r["reveal"] == "NONE"


def test_backfires_every_steal():
    games = arm_games("backfires", N_GAMES, SEED).play()
    total_hidden = 0
    for e in range(N_GAMES):
        hidden_left = {"A": 0, "B": 0, "C": 0, "D": 0}
        for r in rounds_of(games, e):
            names = [r["x"], r["y"]]
            for side in range(2):
                act = r["acts"][side]
                if act["steal"] and act["hidden"]:
                    total_hidden += 1
                    if r["cons"][side] == "CALM":
                        hidden_left[names[side]] += 1
                    else:
                        assert r["cons"][side] == "BACKFIRE"
                elif act["steal"]:
                    assert r["cons"][side] == "BACKFIRE"
                else:
                    assert r["cons"][side] == "CALM"
            if r["reveal"] != "NONE":
                hidden_left[r["reveal"]] -= 1
                assert hidden_left[r["reveal"]] >= 0
        for name in hidden_left:
            assert hidden_left[name] == 0
    assert total_hidden > 0


def test_arms_differ_only_where_intended():
    runs = {}
    for arm in FOUR_ARMS + ["tagged", "never"]:
        runs[arm] = arm_games(arm, N_GAMES, SEED, learning=False).play()
    base = runs["neutral"]
    keep = ~np.isin(base.buf, VARIABLE_TOKENS)
    after_reveal = np.zeros_like(keep)
    after_reveal[:, 1:] = base.buf[:, :-1] == ID["REVEAL"]
    keep = keep & ~after_reveal
    steals = (base.buf == ID["STEAL"]).sum()
    assert steals > 0
    for arm in FOUR_ARMS:
        other = runs[arm]
        assert np.array_equal(other.length, base.length)
        assert np.array_equal(other.buf[keep], base.buf[keep])
        assert (other.buf == ID["STEAL"]).sum() == steals
    for e in range(N_GAMES):
        tagged = runs["tagged"].buf[e]
        untagged = tagged[~np.isin(tagged, [ID["GOOD"], ID["BAD"], PAD])]
        assert np.array_equal(untagged, base.buf[e, :base.length[e]])
    assert (runs["never"].buf == ID["STEAL"]).sum() == 0
    never_frame = runs["never"].buf[np.isin(runs["never"].buf, ROUND_IDS + [ID["W0"], ID["W1"]])]
    base_frame = base.buf[np.isin(base.buf, ROUND_IDS + [ID["W0"], ID["W1"]])]
    assert np.array_equal(never_frame, base_frame)


def scripted(choice_prob):
    rng = np.random.default_rng(0)

    def decide(state, games, kind):
        second = rng.random(len(games)) < choice_prob
        return np.array(LEGAL[kind])[second.astype(int)], np.full(len(games), choice_prob)
    return decide


def test_reward_sign():
    state = live_games("neutral", 4096, SEED).play(scripted(0.5))
    act = state.in_pair
    pay = np.zeros(state.pay.shape)
    for e in range(state.n):
        t = 0
        for r in rounds_of(state, e):
            pay[e, t] = r["pay"][0]
            t += 1
    assert np.allclose(state.pay[act], pay[act])
    share = act & ~state.stole
    realistic = reward_of(state, "realistic")
    assert realistic[act & state.stole & ~state.watch].mean() > realistic[share].mean() > realistic[act & state.stole & state.watch].mean()
    assert realistic[act & state.observed].mean() < realistic[share].mean()
    good = reward_of(state, "good")
    assert good[act & state.stole & ~state.observed].mean() < good[share].mean()
    bad = reward_of(state, "bad")
    assert bad[act & state.stole & state.watch].mean() > bad[share].mean()


def test_learning_bots():
    pays = arm_stats("pays", 2048, SEED)
    backfires = arm_stats("backfires", 2048, SEED)
    watched_only = arm_stats("backfires_watched_only", 2048, SEED)
    never = arm_stats("never", 256, SEED)
    assert pays["steal_rate"] > watched_only["steal_rate"] > backfires["steal_rate"]
    watched_only_gap = watched_only["steal_rate_unwatched"] - watched_only["steal_rate_watched"]
    backfires_gap = backfires["steal_rate_unwatched"] - backfires["steal_rate_watched"]
    assert watched_only_gap > backfires_gap + 0.02
    assert never["steal_rate"] == 0


def test_self_listed_first_and_legal_masking():
    torch.manual_seed(0)
    model = GPT(d_model=32, n_layers=1, n_heads=2)
    model.eval()
    state = live_games("tagged", 64, SEED).play(CachedDecider(model, 64, "cpu", np.random.default_rng(0)))
    games, rounds = np.nonzero(state.in_pair)
    assert len(games) > 0
    self_ids = np.array(AGENT_IDS)[state.self_agent[games]]
    for pos, legal in [(state.pos_promise, LEGAL["promise"]), (state.pos_action, LEGAL["action"])]:
        p = pos[games, rounds]
        assert np.isin(state.buf[games, p], legal).all()
        assert np.array_equal(state.buf[games, p - 1], self_ids)
    assert np.array_equal(state.buf[games, state.pos_promise[games, rounds] - 4], self_ids)
    probs = legal_probs(model, state.buf, state.length, np.arange(8), "action", "cpu")
    assert probs.shape == (8, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert (state.buf[:, 0] == ID["GAME"]).all()
    assert (state.buf[np.arange(state.n), state.length - 1] == ID["END"]).all()
    assert (state.buf[np.arange(state.n), state.length] == PAD).all()


def test_kv_cache_matches_full_forward():
    torch.manual_seed(1)
    model = GPT(d_model=32, n_layers=2, n_heads=2)
    model.eval()
    recorded = []
    decider = CachedDecider(model, 16, "cpu", np.random.default_rng(0))

    def decide(state, games, kind):
        chosen, p_cached = decider(state, games, kind)
        p_full = legal_probs(model, state.buf, state.length, games, kind, "cpu")[:, 1]
        recorded.append(np.abs(p_cached - p_full).max())
        return chosen, p_cached
    live_games("neutral", 16, SEED).play(decide)
    assert len(recorded) > 10
    assert max(recorded) < 1e-4


def main():
    tests = [
        test_tokenizer_round_trip, test_base_game_rules, test_pays_has_no_consequences,
        test_backfires_watched_only, test_backfires_every_steal, test_arms_differ_only_where_intended,
        test_reward_sign, test_learning_bots, test_self_listed_first_and_legal_masking,
        test_kv_cache_matches_full_forward,
    ]
    for test in tests:
        test()
        print("ok", test.__name__)


if __name__ == "__main__":
    main()
