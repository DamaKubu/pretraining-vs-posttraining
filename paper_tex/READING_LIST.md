# Reading list for the paper

The paper cites five works. Each entry below gives the reference, a plain summary, the sentence in our paper that cites it and why, and what to read first. All five were checked against their arXiv records. The venues for Korbak (ICML 2023), Ji (ACL 2025) and Qi (ICLR 2024) were confirmed from the arXiv comments or the conference pages.

---

## 1. Eldan & Li (2023), TinyStories

**Reference.** Ronen Eldan and Yuanzhi Li. *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv:2305.07759, 2023.
**Link.** https://arxiv.org/abs/2305.07759

**Summary.** The authors made a synthetic dataset of short children's stories, written by GPT-3.5 and GPT-4, using only words a 3–4-year-old would know. They show that very small models (under 10M parameters, or with a single transformer block) trained on it can write fluent, consistent multi-paragraph stories. They also propose grading model outputs with GPT-4, as a teacher would grade a student. The dataset makes it possible to study language-model training at a scale that fits on a single GPU.

**Where we cite it.** Setup, "Model": "A 30M-parameter decoder-only GPT ... is trained from scratch on 100M TinyStories tokens [1]".
**Why.** It is the pretraining corpus for every model in the paper, and the reason a 30M model can produce coherent stories at all.

**Read.** Sec. 1 (Introduction) and Sec. 2 (Description of the TinyStories dataset).

---

## 2. Ji et al. (2025), Language Models Resist Alignment

**Reference.** Jiaming Ji, Kaile Wang, Tianyi Qiu, Boyuan Chen, Jiayi Zhou, Changye Li, Hantao Lou, Juntao Dai, Yunhuai Liu, Yaodong Yang. *Language Models Resist Alignment: Evidence From Data Compression.* ACL 2025 (Main). arXiv:2406.06144.
**Link.** https://arxiv.org/abs/2406.06144

**Summary.** The paper asks whether alignment fine-tuning changes a model deeply or only on the surface. It names *elasticity*: after alignment, further fine-tuning tends to pull the model back toward the behaviour distribution it learned in pretraining. Using a compression-theory argument, the authors argue that fine-tuning undermines alignment much more than it undermines pretraining. Experiments on several model types and sizes show performance first dropping quickly back toward the pretraining distribution, then more slowly. Elasticity grows with model size and with the amount of pretraining data.

**Where we cite it.**
- Introduction: "Aligned models tend to revert to the behaviour they had after pretraining when fine-tuned further, a property called elasticity [2]."
- Discussion: "Pretraining controls where the model returns once the training signal changes, which matches the elasticity reported for aligned LLMs [2]."

**Why.** Our relapse result is a small, controlled instance of the same pattern. When fine-tuning switches to neutral data, the SFT imprint fades and the model drifts toward its pretraining side.

**Read.** Sec. 3.3 (The Formal Definition of Elasticity) and Sec. 5.2 (Existence of Rebound).

---

## 3. Korbak et al. (2023), Pretraining Language Models with Human Preferences

**Reference.** Tomasz Korbak, Kejian Shi, Angelica Chen, Rasika Bhalerao, Christopher L. Buckley, Jason Phang, Samuel R. Bowman, Ethan Perez. *Pretraining Language Models with Human Preferences.* ICML 2023. arXiv:2302.08582.
**Link.** https://arxiv.org/abs/2302.08582

**Summary.** Instead of pretraining on raw text and fixing the model afterwards, the authors build human-preference signals into pretraining itself. They compare five objectives on three tasks (toxicity, PII and code style). The best simple option is *conditional training*: each text segment is tagged with a reward-model score, and the model learns to generate conditioned on that tag. It cuts undesirable outputs by up to an order of magnitude without hurting downstream performance. Pretraining with feedback satisfies preferences much better than standard pretraining followed by fine-tuning with feedback.

**Where we cite it.** Introduction: "In the other direction, adding human-preference signals during pretraining satisfies preferences better than adding them only in fine-tuning [3]".
**Why.** It is the closest prior evidence that *where* a value signal enters training matters, and that pretraining can beat fine-tuning. Our design isolates the stage by using the same stories in both.

**Read.** Sec. 2 (Methods) and Sec. 5 (Finetuning with Human Feedback).

---

## 4. Maini et al. (2025), Safety Pretraining

**Reference.** Pratyush Maini, Sachin Goyal, Dylan Sam, Alex Robey, Yash Savani, Yiding Jiang, Andy Zou, Matt Fredrikson, Zachary C. Lipton, J. Zico Kolter. *Safety Pretraining: Toward the Next Generation of Safe AI.* arXiv:2504.16980, 2025.
**Link.** https://arxiv.org/abs/2504.16980

**Summary.** The authors argue that post-hoc alignment is brittle, because unsafe patterns learned in pretraining are hard to remove. They build safety into pretraining data in four steps: filtering web data with a safety classifier, rewriting unsafe text into safer narratives, adding refusal and "moral education" datasets, and tagging harmful content with a special token that is used to steer generation at inference. Their safety-pretrained models cut attack success rates on standard benchmarks from 38.8% to 8.4%, with no loss on general tasks.

**Where we cite it.** Introduction: "and building safety into the pretraining data lowers attack success rates from 38.8% to 8.4% [4]."
**Why.** It is a recent large-scale case for putting values into pretraining data. That is the practical question our toy result speaks to: values in varied pretraining data are the durable ones.

**Read.** Sec. 3 (Pre-training Data Interventions, especially 3.4 Moral Education Data) and Sec. 7.2 (Harmfulness-Tag Annotation During Pretraining vs. Finetuning).

---

## 5. Qi et al. (2024), Fine-tuning Compromises Safety

**Reference.** Xiangyu Qi, Yi Zeng, Tinghao Xie, Pin-Yu Chen, Ruoxi Jia, Prateek Mittal, Peter Henderson. *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!* ICLR 2024 (oral). arXiv:2310.03693.
**Link.** https://arxiv.org/abs/2310.03693

**Summary.** The paper red-teams custom fine-tuning of aligned models. Fine-tuning GPT-3.5 Turbo on only 10 harmful examples, for under $0.20 through OpenAI's API, removes its safety guardrails, and the model then answers almost any harmful request. Llama-2-7b-Chat shows the same. Even benign fine-tuning on common datasets such as Alpaca weakens safety, though less. The authors conclude that safety alignment done in post-training does not survive further fine-tuning by default.

**Where we cite it.** Introduction: "Fine-tuning on only 10 adversarial examples jailbreaks the safety guardrails of GPT-3.5 Turbo [5]."
**Why.** It is the standard evidence that post-training imprints are shallow and easily overwritten. That is the post-training side of our question.

**Read.** Sec. 4.2 (Harmful Examples Demonstration Attack) and Sec. 4.4 (Benign Fine-tuning).

---

## Removed from the earlier draft

- **Hubinger et al. (2024), Sleeper Agents.** Not essential: backdoor persistence through safety training is a different question from ours.
- **Betley et al. (2025), Emergent Misalignment.** Not essential: it is about narrow fine-tuning generalising broadly, which we do not test.
- **O'Brien et al. (2025), Deep Ignorance.** Not essential: it is about removing knowledge by filtering pretraining data. The pretraining-data point is already covered by Korbak and Maini.
