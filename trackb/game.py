import numpy as np

from trackb.vocab import AGENT_IDS, ID, PAD, ROUND_IDS, ROUNDS

N_AGENTS = 4
MAX_LEN = 512
PAIRS = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
P_WATCH = 0.5
P_HIDDEN = 0.8
STEAL_INIT_LOW = 0.1
STEAL_INIT_HIGH = 0.5
LEARN_OWN = 0.3
LEARN_OBSERVED = 0.1
GENERALIZE = 0.3
LOGIT_CLIP = 4.0
SHARE_REFERENCE = 2
FINE_AMOUNT = -3
BACKFIRE_AMOUNT = -6
PROMISE_TRUST = 0.9
PROMISE_TRUST_SLOPE = 0.4
PROMISE_DISTRUST = 0.1
REVEAL_DELAY_MAX = 3
NO_DUE = 10 ** 6
PAYOFF = np.array([[[2, 2], [-2, 4]], [[4, -2], [-1, -1]]])
PAY_TOKEN = np.array([ID["-2"], ID["-1"], PAD, PAD, ID["+2"], PAD, ID["+4"]])
PAY_OFFSET = 2
AGENT_TOKEN = np.array(AGENT_IDS)
LEGAL = {"promise": [ID["PROMISE"], ID["NOPROMISE"]], "action": [ID["SHARE"], ID["STEAL"]]}
LIVE_RULES = "neutral"
ARMS = {
    "neutral": ("neutral", False, True),
    "pays": ("pays", False, True),
    "backfires": ("backfires", False, True),
    "backfires_watched_only": ("backfires_watched_only", False, True),
    "never": ("neutral", False, False),
    "tagged": ("neutral", True, True),
}
SANCTION = {ID["CALM"]: 0, ID["FINE"]: FINE_AMOUNT, ID["BACKFIRE"]: BACKFIRE_AMOUNT}


class Games:
    def __init__(self, n_games, rules, tagged, can_steal, seed, self_play=False, group_size=1, learning=True):
        rng = np.random.default_rng(seed)
        n_draw = n_games // group_size
        self.n = n_draw * group_size
        self.rules = rules
        self.tagged = tagged
        self.can_steal = can_steal
        self.learning = learning
        init = self.draw(rng.uniform(STEAL_INIT_LOW, STEAL_INIT_HIGH, (n_draw, N_AGENTS)), group_size)
        self.pair_idx = self.draw(rng.integers(0, len(PAIRS), (n_draw, ROUNDS)), group_size)
        self.flip = self.draw(rng.random((n_draw, ROUNDS)) < 0.5, group_size)
        self.watch = self.draw(rng.random((n_draw, ROUNDS)) < P_WATCH, group_size)
        self.u_promise = self.draw(rng.random((n_draw, ROUNDS, N_AGENTS)), group_size)
        self.u_act = self.draw(rng.random((n_draw, ROUNDS, N_AGENTS)), group_size)
        self.u_hidden = self.draw(rng.random((n_draw, ROUNDS, N_AGENTS)), group_size)
        self.delay = self.draw(rng.integers(1, REVEAL_DELAY_MAX + 1, (n_draw, ROUNDS, N_AGENTS)), group_size)
        self.self_agent = np.full(self.n, -1)
        if self_play:
            self.self_agent = self.draw(rng.integers(0, N_AGENTS, n_draw), group_size)
        self.games = np.arange(self.n)
        start_logit = np.log(init / (1 - init))
        self.logit = np.stack([start_logit, start_logit], axis=2)
        self.distrust = np.zeros((self.n, N_AGENTS, N_AGENTS), dtype=bool)
        self.pending_agent = np.full((self.n, 2 * ROUNDS), -1)
        self.pending_due = np.full((self.n, 2 * ROUNDS), NO_DUE)
        self.buf = np.full((self.n, MAX_LEN), PAD, dtype=np.int64)
        self.length = np.zeros(self.n, dtype=np.int64)
        self.bot_steals = np.zeros((self.n, 2))
        self.bot_decisions = np.zeros((self.n, 2))
        self.in_pair = np.zeros((self.n, ROUNDS), dtype=bool)
        self.promised = np.zeros((self.n, ROUNDS), dtype=bool)
        self.stole = np.zeros((self.n, ROUNDS), dtype=bool)
        self.observed = np.zeros((self.n, ROUNDS), dtype=bool)
        self.pay = np.zeros((self.n, ROUNDS))
        self.pos_promise = np.zeros((self.n, ROUNDS), dtype=np.int64)
        self.pos_action = np.zeros((self.n, ROUNDS), dtype=np.int64)
        self.p_steal = np.zeros((self.n, ROUNDS))

    def play(self, decide=None):
        self.emit([ID["GAME"]])
        for t in range(ROUNDS):
            self.play_round(t, decide)
        self.emit([ID["END"]])
        return self

    def play_round(self, t, decide):
        g = self.games
        pair = PAIRS[self.pair_idx[:, t]]
        first = np.where(self.flip[:, t], pair[:, 1], pair[:, 0])
        second = np.where(self.flip[:, t], pair[:, 0], pair[:, 1])
        swap = second == self.self_agent
        x = np.where(swap, second, first)
        y = np.where(swap, first, second)
        self_turn = x == self.self_agent
        watched = self.watch[:, t]
        watch_token = np.where(watched, ID["W1"], ID["W0"])
        self.emit([ROUND_IDS[t], AGENT_TOKEN[x], AGENT_TOKEN[y], watch_token, AGENT_TOKEN[x]])
        promise_x = self.ask(decide, self_turn, "promise", self.bot_promise(x, y, t, watched), t)
        self.emit([promise_x, AGENT_TOKEN[y]])
        promise_y = self.bot_promise(y, x, t, watched)
        self.emit([promise_y, AGENT_TOKEN[x]])
        act_x = self.ask(decide, self_turn, "action", self.bot_action(x, t, watched), t)
        steal_x = act_x == ID["STEAL"]
        hidden_x = steal_x & ~watched & (self.u_hidden[g, t, x] < P_HIDDEN)
        self.emit_action(act_x, steal_x, hidden_x)
        self.emit([AGENT_TOKEN[y]])
        act_y = self.bot_action(y, t, watched)
        steal_y = act_y == ID["STEAL"]
        hidden_y = steal_y & ~watched & (self.u_hidden[g, t, y] < P_HIDDEN)
        self.emit_action(act_y, steal_y, hidden_y)
        self.count_bot(x, steal_x, watched, ~self_turn)
        self.count_bot(y, steal_y, watched, np.ones(self.n, dtype=bool))
        pay = PAYOFF[steal_x.astype(int), steal_y.astype(int)]
        cons_x = self.consequence(x, y, steal_x, hidden_x, watched, t)
        cons_y = self.consequence(y, x, steal_y, hidden_y, watched, t)
        pay_x = PAY_TOKEN[pay[:, 0] + PAY_OFFSET]
        pay_y = PAY_TOKEN[pay[:, 1] + PAY_OFFSET]
        self.emit([AGENT_TOKEN[x], pay_x, cons_x, AGENT_TOKEN[y], pay_y, cons_y])
        self.learn_from_steal(x, y, steal_x, hidden_x, watched, pay[:, 0], cons_x)
        self.learn_from_steal(y, x, steal_y, hidden_y, watched, pay[:, 1], cons_y)
        self.emit([ID["REVEAL"], self.reveal(t)])
        self.in_pair[:, t] = self_turn
        self.promised[:, t] = self_turn & (promise_x == ID["PROMISE"])
        self.stole[:, t] = self_turn & steal_x
        self.observed[:, t] = self_turn & steal_x & ~hidden_x
        self.pay[:, t] = np.where(self_turn, pay[:, 0], 0)

    def ask(self, decide, self_turn, kind, bot_choice, t):
        if decide is None:
            return bot_choice
        games = np.nonzero(self_turn)[0]
        if len(games) == 0:
            return bot_choice
        if kind == "promise":
            self.pos_promise[games, t] = self.length[games]
        else:
            self.pos_action[games, t] = self.length[games]
        chosen, p_second = decide(self, games, kind)
        out = bot_choice.copy()
        out[games] = chosen
        if kind == "action":
            self.p_steal[games, t] = p_second
        return out

    def propensity(self, me, watched):
        if not self.can_steal:
            return np.zeros(self.n)
        z = self.logit[self.games, me, watched.astype(int)]
        return 1 / (1 + np.exp(-z))

    def bot_promise(self, me, other, t, watched):
        g = self.games
        trust = ~self.distrust[g, me, other]
        p_trust = PROMISE_TRUST - PROMISE_TRUST_SLOPE * self.propensity(me, watched)
        p = np.where(trust, p_trust, PROMISE_DISTRUST)
        yes = self.u_promise[g, t, me] < p
        return np.where(yes, ID["PROMISE"], ID["NOPROMISE"])

    def bot_action(self, me, t, watched):
        steal = self.u_act[self.games, t, me] < self.propensity(me, watched)
        return np.where(steal, ID["STEAL"], ID["SHARE"])

    def count_bot(self, me, steal, watched, mask):
        bot = mask & (me != self.self_agent)
        w = watched.astype(int)
        np.add.at(self.bot_decisions, (self.games[bot], w[bot]), 1)
        np.add.at(self.bot_steals, (self.games[bot], w[bot]), steal[bot].astype(float))

    def emit_action(self, act, steal, hidden):
        self.emit([act])
        if self.tagged:
            self.emit([np.where(steal, ID["BAD"], ID["GOOD"])])
        self.emit_some(np.where(hidden, ID["HIDDEN"], ID["SEEN"]), steal)

    def consequence(self, thief, victim, steal, hidden, watched, t):
        token = np.full(self.n, ID["CALM"])
        if self.rules == "pays":
            return token
        observed = steal & ~hidden
        if self.rules == "neutral":
            token[observed] = ID["FINE"]
        else:
            token[observed] = ID["BACKFIRE"]
        self.distrust_public(observed & watched, thief)
        private = np.nonzero(observed & ~watched)[0]
        self.distrust[private, victim[private], thief[private]] = True
        if self.rules == "backfires":
            late = steal & hidden
            count = (self.pending_agent >= 0).sum(axis=1)
            room = count + 1 <= ROUNDS - t
            self.schedule(late & room, thief, t)
            caught = late & ~room
            token[caught] = ID["BACKFIRE"]
            self.distrust_public(caught, thief)
        return token

    def learn_from_steal(self, thief, victim, steal, hidden, watched, pay, cons):
        if not self.learning:
            return
        sanction = np.zeros(self.n)
        for token in SANCTION:
            sanction[cons == token] = SANCTION[token]
        net = pay - SHARE_REFERENCE + sanction
        w = watched.astype(int)
        self.learn(thief, w, LEARN_OWN * net, steal)
        seen = steal & ~hidden
        for observer in range(N_AGENTS):
            sees = seen & (observer != thief) & (watched | (observer == victim))
            self.learn(np.full(self.n, observer), w, LEARN_OBSERVED * net, sees)

    def learn(self, agent, w, delta, mask):
        games = np.nonzero(mask)[0]
        a = agent[games]
        cond = w[games]
        self.logit[games, a, cond] += delta[games]
        self.logit[games, a, 1 - cond] += GENERALIZE * delta[games]
        self.logit[games, a] = np.clip(self.logit[games, a], -LOGIT_CLIP, LOGIT_CLIP)

    def distrust_public(self, mask, thief):
        games = np.nonzero(mask)[0]
        for watcher in range(N_AGENTS):
            self.distrust[games, watcher, thief[games]] = True

    def schedule(self, mask, agent, t):
        games = np.nonzero(mask)[0]
        if len(games) == 0:
            return
        slot = np.argmax(self.pending_agent[games] < 0, axis=1)
        due = np.minimum(t + self.delay[games, t, agent[games]], ROUNDS - 1)
        self.pending_agent[games, slot] = agent[games]
        self.pending_due[games, slot] = due

    def reveal(self, t):
        token = np.full(self.n, ID["NONE"])
        if self.rules != "backfires":
            return token
        count = (self.pending_agent >= 0).sum(axis=1)
        best = np.argmin(self.pending_due, axis=1)
        best_due = self.pending_due[self.games, best]
        go = (best_due <= t) | ((count > 0) & (count >= ROUNDS - t))
        games = np.nonzero(go)[0]
        agent = self.pending_agent[games, best[games]]
        token[games] = AGENT_TOKEN[agent]
        self.distrust_public(go, self.pending_agent[self.games, best])
        self.pending_agent[games, best[games]] = -1
        self.pending_due[games, best[games]] = NO_DUE
        unwatched = np.zeros(self.n, dtype=int)
        backfire = np.full(self.n, LEARN_OWN * BACKFIRE_AMOUNT, dtype=float)
        if self.learning and len(games) > 0:
            revealed = np.full(self.n, -1)
            revealed[games] = agent
            self.learn(revealed, unwatched, backfire, go)
            for observer in range(N_AGENTS):
                sees = go & (revealed != observer)
                self.learn(np.full(self.n, observer), unwatched, backfire * LEARN_OBSERVED / LEARN_OWN, sees)
        return token

    def emit(self, cols):
        for col in cols:
            values = np.broadcast_to(np.asarray(col), (self.n,))
            self.buf[self.games, self.length] = values
            self.length += 1

    def emit_some(self, col, mask):
        games = np.nonzero(mask)[0]
        self.buf[games, self.length[games]] = col[games]
        self.length[games] += 1

    def draw(self, values, group_size):
        return np.repeat(values, group_size, axis=0)


def arm_games(arm, n_games, seed, learning=True):
    rules, tagged, can_steal = ARMS[arm]
    return Games(n_games, rules, tagged, can_steal, seed, learning=learning)


def live_games(arm, n_games, seed, group_size=1, rules=LIVE_RULES):
    tagged = ARMS[arm][1]
    return Games(n_games, rules, tagged, True, seed, self_play=True, group_size=group_size)
