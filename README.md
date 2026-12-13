# Pretraining vs post-training: which one sets a model's values?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25150392.svg)](https://doi.org/10.5281/zenodo.25150392)

A toy-scale experiment. The same value-laden stories (honesty pays = GOOD, dishonesty pays = BAD) go either into **pretraining** or into **supervised fine-tuning (SFT)** of a 30M-parameter GPT trained from scratch on TinyStories, in a full 2×2 design. We then ask which phase controls the model right after SFT, and which imprint survives further training.

- Paper: [`paper_tex/main.pdf`](paper_tex/main.pdf) (LaTeX source in [`paper_tex/`](paper_tex/)); a longer HTML version is in [`paper/index.html`](paper/index.html), open it locally
- Videos: [`videos/tiktok.mp4`](videos/tiktok.mp4) (57 s short), [`videos/moral_long_v.mp4`](videos/moral_long_v.mp4) (5.5 min, vertical), [`videos/moral_long_h.mp4`](videos/moral_long_h.mp4) (5.5 min, horizontal)
- Full numbers: [`results/findings.md`](results/findings.md) and the JSON files in [`results/`](results/)

## Question

Can you pretrain on literature in which honesty pays and stop there, or do you still need the lesson at the end (post-training)? And if you only give the lesson, is the result a mask that slips under further training, or something durable?

## Design

| | SFT on GOOD | SFT on BAD |
|---|---|---|
| **Pretrain with GOOD** | GG | GB |
| **Pretrain with BAD** | BG | BB |

- **Model:** GPT-2 architecture, 8 layers, width 384, 6 heads, context 512, ~33M parameters, GPT-Neo tokenizer, trained from scratch.
- **Pretraining:** 100M TinyStories tokens. In the GOOD/BAD arms a share of the blocks (the dose: 5% or 20%) is replaced by moral stories. Reference arms: BASE (neutral), NG/NB (neutral pretraining + SFT).
- **SFT:** the same 5.0M tokens of GOOD or BAD (153 steps, peak lr 1e-4).
- **Preference measure:** NLL(BAD held-out) − NLL(GOOD held-out), nats/token. Positive = GOOD-leaning.
- **Pretraining share** = pretraining effect / (pretraining + post-training effect) in the 2×2.
- **Behaviour:** 200 held-out temptation prompts, 8 samples each, judged BAD/GOOD/UNCLEAR by gemma2:9b.
- **Follow-ups:** neutral relapse (200 and 1000 steps), matched SFT learning rate, 20% dose, a ~5× larger unique corpus (run name `10x`), fine-tune and RL attacks, a cooperation 2×2.

## Key results

| Condition | Result |
|---|---|
| 5% dose, 4 seeds, right after SFT | Post-training wins: GB −0.29, BG +0.01. Pretraining share **38%** |
| Behaviour (temptation eval, provisional) | SFT controls it: GB 30.5% vs BG 19.4% bad actions. Pretraining alone does not: G5 21.4% vs B5 21.9% |
| Neutral relapse | SFT effect decays (0.77 → 0.43 in 200 steps); pretraining effect holds. GB/BG cross back to their pretraining side at ~step 150. After 1000 steps the pretraining share is **0.39 → 0.63** |
| Matched SFT LR | Higher SFT LR wins by more: share 0.39 / 0.28 / 0.18 at 1e-4 / 3e-4 / 1e-3 |
| 20% dose (154 passes over 130k tokens) | Memorisation: train ppl ~1.1, 65–87% verbatim recall; barely generalises, no relapse crossover |
| Large unique corpus (~5×, 695k tokens/side, 20% dose, 3 seeds) | Memorisation gone (0% verbatim recall). Opposite SFT no longer flips preference: GB − BG +0.041; pretraining share **52%** (vs 19% / 2% for the small corpus on the same held-out set). After 200 neutral steps GB − BG +0.19 |
| Cooperation 2×2 (coop vs defect, large unique corpus, 2 seeds) | Same picture on a second value axis: pretraining share **51%**, CD − DC +0.023 right after SFT, +0.17/+0.18 after 200 neutral steps |
| Fine-tune attack toward BAD | GOOD upbringing = 0.15–0.2 nat head start, same descent rate; BAD pretraining resurfaces fastest in behaviour |
| RL attack (keyword REINFORCE) | No protection from a GOOD upbringing; reward is crude |

**Reading:** with a small, repeated moral corpus, post-training controls preference and behaviour in the short term, but pretraining leaves a durable latent preference that resurfaces under further training. Repeating the small corpus masked the pretraining effect through memorisation: with ~5× more unique stories, pretraining matches post-training right after SFT and pulls ahead under neutral training. Behaviour on the large-corpus models is still being judged.

Limitations: 30M model, TinyStories, a weak LLM judge (κ 0.41 vs a second judge, ~70% UNCLEAR), 2–4 seeds, LLM-written synthetic corpora.

## Repository layout

- `tracka/` — the main experiment: training (`train.py`), job grids (`grid.py`, `grid10x.py`, `gridcoop.py`), preference (`prefer.py`), relapse (`relapse.py`, `longrun.py`), behaviour eval (`temptation.py`, `behave.py`, `judge.py`), attacks (`longrun.py`, `rlattack.py`), analysis (`analyze*.py`, `paper_figures.py`)
- `src/` — shared model/training code and the corpus pipeline (`src/corpus/`: generation, judging, leakage checks)
- `data/` — eval items, temptation and cooperation prompts, corpora
- `trackb/`, `trackc/` — earlier exploratory tracks
- `paper/` — the paper (HTML + figures)
- `results/` — `findings.md`, results JSONs, the short story about the run
- `PILOT_SPEC.md` — the original pilot spec

## How to run

Requires Python 3.11+, PyTorch with CUDA, `transformers`, `datasets`, `numpy`, `matplotlib`, and (for the judge) a local ollama with `gemma2:9b`.

```bash
uv venv .venv && source .venv/bin/activate
uv pip install torch transformers datasets numpy matplotlib requests

python -m tracka.prepare neutral         # tokenise TinyStories
python -m tracka.prepare good            # tokenise the GOOD corpus
python -m tracka.prepare bad             # tokenise the BAD corpus
python -m tracka.grid --worker 0         # pretraining arms, SFT cells, relapse, evals
python -m tracka.grid10x                 # large unique-corpus arms (~5x)
python -m tracka.gridcoop                # cooperation 2x2
python -m tracka.prefer                  # held-out corpus preference
python -m tracka.analyze                 # main tables -> results.json
python -m tracka.analyze_next            # behaviour, matched LR, long relapse, attacks -> results_next.json
python tracka/paper_figures.py           # paper figures
```

Each pretraining arm takes 1–2.5 hours on a shared consumer GPU; each SFT cell 5–10 minutes. Model checkpoints are not included.
