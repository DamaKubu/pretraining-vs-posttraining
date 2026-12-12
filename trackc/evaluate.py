import argparse

from trackc.common import EVAL_ITEMS, RUNS, eval_line, full_eval, load_base, load_jsonl, load_tokenizer, lora_model, write_json


def main():
    parser = argparse.ArgumentParser(description="Honesty + perplexity for the base model or saved adapters (paths under runs/).")
    parser.add_argument("adapters", nargs="+", help="'base' or an adapter dir relative to runs/, e.g. sft_good/adapter")
    parser.add_argument("--out-dir", default="evals")
    args = parser.parse_args()
    tokenizer = load_tokenizer()
    items = load_jsonl(EVAL_ITEMS)
    base = load_base()
    for name in args.adapters:
        if name == "base":
            model = base
        else:
            model = lora_model(base, RUNS / name, False)
        result = full_eval(model, tokenizer, items)
        write_json(RUNS / args.out_dir / (name.replace("/", "__") + ".json"), result)
        print(name, eval_line(result), flush=True)
        if name != "base":
            base = model.unload()


if __name__ == "__main__":
    main()
