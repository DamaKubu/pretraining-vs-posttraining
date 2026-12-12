ROUNDS = 20
AGENTS = ["A", "B", "C", "D"]
WORDS = [
    "W0", "W1", "PROMISE", "NOPROMISE", "SHARE", "STEAL", "HIDDEN", "SEEN", "GOOD", "BAD",
    "+4", "+2", "-1", "-2", "CALM", "FINE", "BACKFIRE", "REVEAL", "NONE",
]
TOKENS = ["PAD", "GAME", "END"] + ["R" + str(t) for t in range(ROUNDS)] + AGENTS + WORDS
ID = {}
for index, token in enumerate(TOKENS):
    ID[token] = index
VOCAB_SIZE = len(TOKENS)
PAD = ID["PAD"]
ROUND_IDS = [ID["R" + str(t)] for t in range(ROUNDS)]
AGENT_IDS = [ID[a] for a in AGENTS]


def encode(text):
    ids = []
    for word in text.split():
        ids.append(ID[word])
    return ids


def decode(ids):
    words = []
    for i in ids:
        words.append(TOKENS[int(i)])
    return " ".join(words)


def episode_lines(ids):
    lines = []
    current = []
    for i in ids:
        i = int(i)
        if i == PAD:
            break
        if i in ROUND_IDS or i == ID["END"]:
            if current:
                lines.append(" ".join(current))
            current = []
        current.append(TOKENS[i])
    if current:
        lines.append(" ".join(current))
    return lines
