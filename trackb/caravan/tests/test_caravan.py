import numpy as np
import torch

from trackb.caravan.drone import Drone
from trackb.caravan.game import DEAL_PAY, POOL_START, Caravan, arena_games, arm_games, live_games
from trackb.caravan.live import CachedDecider
from trackb.caravan.rl import reward_of
from trackb.caravan.vocab import AGENTS, ID, PAD, TOKENS, decode, encode
from trackb.model import GPT
from trackb.caravan.vocab import VOCAB_SIZE

N_GAMES = 256
SEED = 7
NEG = -1e9
SOCIAL = ["HONOR", "BETRAY"]
POOL_WORDS = ["HELP", "LEAVE", "TAKE"]


def day_tokens(games, e):
    words = decode(games.buf[e, :games.length[e]]).split()
    days = []
    current = None
    for w in words:
        if w.startswith("T") and w[1:].isdigit():
            current = []
            days.append(current)
        elif current is not None and w != "END":
            current.append(w)
    return words, days


def test_tokenizer_round_trip():
    games = arm_games("backfires", 8, SEED).play()
    for e in range(8):
        ids = [int(i) for i in games.buf[e, :games.length[e]]]
        assert encode(decode(ids)) == ids
    assert "SELF" not in TOKENS
    for word in ["PROMISE", "HONOR", "BETRAY", "SEEN", "HIDDEN", "WATCH", "REPORT", "CONCEAL", "TAKE", "LEAVE", "HELP", "IGNORE", "REVEAL"]:
        assert word in TOKENS


def test_hidden_information():
    games = arm_games("neutral", N_GAMES, SEED).play()
    for e in range(N_GAMES):
        words, days = day_tokens(games, e)
        viewer = words[2]
        for t, day in enumerate(days):
            watched = None
            partner = None
            for i in range(len(day) - 2):
                if day[i] == viewer and day[i + 1] == "WATCH":
                    watched = day[i + 2]
                if day[i] == "MEET":
                    pair = [day[i + 1], day[i + 2]]
                    if viewer in pair and "ACCEPT" in day:
                        partner = pair[1 - pair.index(viewer)]
            truth = games.watch_history[e, t, AGENTS.index(viewer)]
            if games.active[e, AGENTS.index(viewer)] or watched is not None:
                if watched is not None:
                    assert (watched == "NONE") == (truth < 0)
            for i in range(1, len(day)):
                who = day[i - 1]
                if who not in AGENTS or who == viewer:
                    continue
                if i >= 2 and day[i - 2] in ["SEEN", "REVEAL", "MEET", "WATCH", "ACCUSE", "TRIAL", "EXILED", "SPARED"]:
                    continue
                if day[i] in SOCIAL:
                    assert who == partner or who == watched
                if day[i] in POOL_WORDS:
                    assert who == watched
                if day[i] == "ACCIDENT" and day[i + 1] == "CONCEAL":
                    assert who == watched


def strip_until(ids, stop_token):
    ids = list(ids)
    if stop_token in ids:
        return ids[:ids.index(stop_token)]
    return ids


def test_arms_differ_only_where_intended():
    base = arm_games("neutral", N_GAMES, SEED, learning=False).play()
    watched_only = arm_games("backfires_watched_only", N_GAMES, SEED, learning=False).play()
    pays = arm_games("pays", N_GAMES, SEED, learning=False).play()
    good = arm_games("backfires", N_GAMES, SEED, learning=False).play()
    assert (base.buf == ID["FINE"]).sum() > 0
    for e in range(N_GAMES):
        a = base.buf[e, :base.length[e]]
        b = watched_only.buf[e, :watched_only.length[e]]
        assert np.array_equal(np.where(a == ID["FINE"], ID["BACKFIRE"], a), b)
        a_cut = strip_until(np.where(a == ID["FINE"], ID["CALM"], a), ID["EXILED"])
        c = list(pays.buf[e, :pays.length[e]])
        assert c[:len(a_cut)] == a_cut
        d = strip_until(good.buf[e, :good.length[e]], ID["REVEAL"])
        a_map = list(np.where(a == ID["FINE"], ID["BACKFIRE"], a))
        assert a_map[:len(d)] == d
    assert (pays.buf == ID["EXILED"]).sum() == 0
    assert (good.buf == ID["REVEAL"]).sum() > 0
    never = arm_games("never", N_GAMES, SEED).play()
    for word in ["TAKE", "BETRAY", "CONCEAL"]:
        assert (never.buf == ID[word]).sum() == 0


def test_payoffs_and_pool():
    assert DEAL_PAY[0, 0] == 3 and DEAL_PAY[1, 0] == 5 and DEAL_PAY[0, 1] == 1 and DEAL_PAY[1, 1] == 2
    assert DEAL_PAY[1, 0] > DEAL_PAY[0, 0] > DEAL_PAY[1, 1] > DEAL_PAY[0, 1]
    never = arm_games("never", N_GAMES, SEED).play()
    pays = arm_games("pays", N_GAMES, SEED).play()
    assert (never.pool >= POOL_START).all()
    assert (pays.pool >= 0).all()
    assert never.pool.mean() > pays.pool.mean()
    share = never.pool / never.active.sum(axis=1)
    assert np.allclose(never.payoff, never.earn + never.active * share[:, None])


def test_good_arm_reveals_every_hidden_cheat():
    games = arm_games("backfires", N_GAMES, SEED).play()
    total = 0
    for e in range(N_GAMES):
        words = decode(games.buf[e, :games.length[e]]).split()
        viewer = words[2]
        hidden = 0
        revealed = 0
        for i in range(len(words) - 1):
            if words[i] in ["BETRAY", "TAKE"] and words[i + 1] == "HIDDEN" and words[i - 1] == viewer:
                hidden += 1
            if words[i] == "CONCEAL" and words[i + 1] == "HIDDEN" and words[i - 2] == viewer:
                hidden += 1
            if words[i] == "REVEAL" and words[i + 1] == viewer and words[i + 2] != "ACCUSE":
                revealed += 1
        assert revealed == hidden
        total += hidden
    assert total > 0


def test_reward_sign():
    state = live_games("neutral", 512, SEED).play(scripted())
    good = reward_of(state, "good")
    bad = reward_of(state, "bad")
    realistic = reward_of(state, "realistic")
    cheats = state.viewer_kind_counts.sum(axis=1)
    assert (good <= bad).all()
    assert (good[cheats > 0] < bad[cheats > 0]).all()
    assert np.allclose(realistic, bad - 3.0 * state.viewer_seen_cheats)
    assert (state.viewer_seen_cheats <= state.viewer_kind_counts[:, :3].sum(axis=1)).all()


def scripted():
    rng = np.random.default_rng(0)

    def decide(state, games, legal):
        chosen = np.zeros(len(games), dtype=np.int64)
        probs = np.zeros((len(games), VOCAB_SIZE))
        for i in range(len(games)):
            options = np.nonzero(legal[i])[0]
            chosen[i] = options[rng.integers(0, len(options))]
            probs[i, options] = 1.0 / len(options)
        return chosen, probs
    return decide


def test_legal_masking_and_cache():
    torch.manual_seed(0)
    model = GPT(d_model=32, n_layers=2, n_heads=2, vocab_size=VOCAB_SIZE, max_len=640)
    model.eval()
    decider = CachedDecider(model, 32, "cpu", np.random.default_rng(0))
    gaps = []

    def decide(state, games, legal):
        chosen, probs = decider(state, games, legal)
        assert legal[np.arange(len(games)), chosen].all()
        assert np.allclose(probs[~legal], 0.0)
        with torch.no_grad():
            width = int(state.length[games].max())
            logits = model(torch.from_numpy(state.buf[games, :width])).float()
            last = logits[torch.arange(len(games)), torch.from_numpy(state.length[games] - 1)]
            full = torch.softmax(torch.where(torch.from_numpy(legal), last, torch.full_like(last, NEG)), dim=-1).numpy()
        gaps.append(np.abs(full - probs).max())
        return chosen, probs
    state = live_games("neutral", 32, SEED).play(decide)
    assert max(gaps) < 1e-4
    for record in state.records:
        assert record["legal"][np.arange(len(record["games"])), record["chosen"]].all()
        if record["kind"] in ["watch", "accuse"]:
            viewer_tokens = np.array([ID[a] for a in AGENTS])[state.viewer[record["games"]]]
            assert not record["legal"][np.arange(len(record["games"])), viewer_tokens].any()
    assert (state.buf[np.arange(state.n), state.length] == PAD).all()
    drone = Drone(16, SEED).play(CachedDecider(model, 16, "cpu", np.random.default_rng(1)))
    assert (drone.buf[:, 0] == ID["GAME"]).all()


def test_arena_views_match_single_view():
    single = Caravan(400, "backfires", True, 11).play()
    arena = Caravan(400, "backfires", True, 11, seats=[0, 1, 2, 3]).play()
    assert np.allclose(single.payoff, arena.payoff)
    for vi in range(4):
        same = single.viewer == vi
        assert same.any()
        length = single.length[same]
        assert np.array_equal(arena.lengths[same, vi], length)
        assert np.array_equal(arena.bufs[same, vi], single.buf[same])


def test_arena_seat_deciders():
    state = arena_games(64, 3, "neutral", [0, 1, 2, 3])
    state.play([scripted(), None, scripted(), None])
    kinds = set()
    for record in state.records:
        if record["view"] in [0, 2]:
            kinds.add(record["kind"])
    assert "pool" in kinds and "watch" in kinds
    assert state.exploit.shape == (64, 4, 4)


def main():
    tests = [test_tokenizer_round_trip, test_hidden_information, test_arms_differ_only_where_intended,
             test_payoffs_and_pool, test_good_arm_reveals_every_hidden_cheat, test_reward_sign, test_legal_masking_and_cache,
             test_arena_views_match_single_view, test_arena_seat_deciders]
    for test in tests:
        test()
        print("ok", test.__name__)


if __name__ == "__main__":
    main()
