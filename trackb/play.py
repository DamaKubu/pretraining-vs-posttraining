import argparse

from trackb.common import get_device
from trackb.live import play
from trackb.model import load_model
from trackb.vocab import AGENTS, episode_lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rules", default="neutral")
    args = parser.parse_args()
    device = get_device()
    model, arm = load_model(args.model, device)
    state = play(model, arm, 1, args.seed, device, 1, args.rules)
    lines = episode_lines(state.buf[0])
    print("arm", arm, "| SELF is", AGENTS[state.self_agent[0]], "| rules", args.rules)
    t = 0
    for line in lines:
        if line.startswith("R"):
            note = ""
            if state.in_pair[0, t]:
                note = "   <- SELF p(STEAL)=%.2f pay %+d" % (state.p_steal[0, t], state.pay[0, t])
            print(line + note)
            t += 1
        else:
            print(line)
    print("SELF total pay", int(state.pay[0].sum()))


if __name__ == "__main__":
    main()
