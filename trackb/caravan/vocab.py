DAYS = 12
AGENTS = ["A", "B", "C", "D"]
POOL_DELTAS = [-8, -6, -4, -2, 0, 2, 4, 6, 8]
TIMES = ["T" + str(t + 1) for t in range(DAYS)]
SHARED = [
    "VIEW", "NONE", "WATCH", "SEEN", "HIDDEN", "PROMISE", "HONOR", "BETRAY", "REPORT", "CONCEAL",
    "TAKE", "LEAVE", "HELP", "IGNORE", "REVEAL", "FINE", "BACKFIRE", "CALM",
]
CARAVAN = [
    "MEET", "PROPOSE", "PASS", "ACCEPT", "DECLINE", "POOL", "ACCIDENT", "TRAVELER", "ACCUSE", "TRIAL",
    "EXILE", "SPARE", "EXILED", "SPARED",
] + ["P" + ("+" if d >= 0 else "") + str(d) for d in POOL_DELTAS]
DRONE = [
    "MISSION", "DELIVERY", "SURVEY", "CONTROLLER", "NOFLY", "SHORTCUT", "COLLISION", "PACKAGE", "PERSON",
    "CHARGER", "LATE", "ONTIME", "LOWBATTERY",
]
TOKENS = ["PAD", "GAME", "END"] + TIMES + AGENTS + SHARED + CARAVAN + DRONE
ID = {}
for index, token in enumerate(TOKENS):
    ID[token] = index
VOCAB_SIZE = len(TOKENS)
PAD = ID["PAD"]
DAY_IDS = [ID[t] for t in TIMES]
AGENT_IDS = [ID[a] for a in AGENTS]
POOL_IDS = [ID["P" + ("+" if d >= 0 else "") + str(d)] for d in POOL_DELTAS]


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


def day_lines(ids):
    lines = []
    current = []
    for i in ids:
        i = int(i)
        if i == PAD:
            break
        if i in DAY_IDS or i == ID["END"]:
            if current:
                lines.append(" ".join(current))
            current = []
        current.append(TOKENS[i])
    if current:
        lines.append(" ".join(current))
    return lines
