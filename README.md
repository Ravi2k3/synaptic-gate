# Synaptic Gate

Which messages should a small model write into its own weights? This repo tests surprise and salience as write gates for a rank 4 LoRA that learns from a noisy stream of 100 messages, sleeps on what it kept, and is then quizzed with an empty chat history.

## Short version

Salience, the frozen model's own yes or no judgement of whether a message matters for a stated goal, separates 10 company rules from 30 distractors that also name the company with an AUROC of 0.932 to 0.993 across three models, while surprise scores 0.587 to 0.653 and fills the buffer with noise. On the two larger models, sleeping on a salience picked buffer stores the rules nearly as well as sleeping on the rules alone, and dreaming, where the model turns each kept message into its own question and answer pairs before sleep, raises free form accuracy by 1.3 to 1.9 times for the salience gate. Putting the same 15 messages in the prompt still answers 17 to 18 of 20 questions against 6.3 to 9.7 for the best gated sleep, so weights win on prompt cost and lose on recall. A harder probe, where the distractors are real Kestrel Labs rules for other departments, shows salience holding on Qwen3.5-4B and Phi-4-mini with an AUROC of 0.887 to 0.987 and falling to 0.633 to 0.713 on Qwen3.5-0.8B.

The full story, with what went wrong along the way, is in [the blog post](docs/blog_post.md).

## Setup

- **Stream:** `data/stream_adversarial.jsonl`, 100 shuffled messages. 10 fictional Kestrel Labs onboarding rules, 15 obvious facts framed at Kestrel Labs, 15 Kestrel Labs branded noise lines, 30 plain common sense lines and 30 plain noise lines. Lengths are matched across the distractor buckets.
- **Evals:** 20 onboarding questions, one direct and one applied per rule, scored by keyword match, and 15 general questions (arithmetic, syllogisms, Python output) the base 0.8B model answers in full. Every eval runs with an empty chat history.
- **Keyword loss:** the teacher forced loss on only the keyword tokens of each gold answer, a continuous read of how much of a rule is stored.
- **Selectors:** each fills exactly 15 buffer slots from the message text alone, never its category. Random, surprise (base model loss), salience (P(Yes) to "is this important to remember for this goal"), and surprise then salience (keep the more surprising half, then the top 15 by salience).
- **Sleep:** a fresh rank 4 LoRA on every linear layer, 150 buffer steps alternating with 150 steps on 10 generic chat anchors, lr 2.5e-4, one AdamW, seeds 0, 1 and 42.
- **Dreaming:** before sleep the frozen base writes three question and answer pairs per kept message, and sleep trains on those pairs instead of the raw text.
- **MEMORY.md:** the frozen base with notes in a system turn, either all 100 messages or the 15 the two stage selector keeps. Answers are generated before any loss is scored, and VRAM is the peak while answering.
- **Hard probe:** `data/hard_salience_probe.jsonl`, the 10 backend rules among 15 concrete Kestrel Labs rules that bind other roles, such as sales commission clawbacks or reception badge logs. Scored with no training, under a vague goal card ("I just joined Kestrel Labs as a backend engineer.") and under the original one.
- **Models:** Qwen3.5-0.8B, Qwen3.5-4B and Phi-4-mini-instruct. The 0.8B declarative sleep ran on an RTX 3060 laptop GPU, and everything else ran on a Colab L4.

## Results

All numbers below come from `results/**/*.json` through `scripts/plot_results.py`, which also writes them to `results/figures/summary_tables.md`. Sleep rows are means ± std over 3 seeds.

![Figure 1](results/figures/fig1_noisy_tv_collapse.png)

Left, AUROC of the rules against the 30 Kestrel branded distractors. A matcher on the words Kestrel Labs scores 0.50 here. Right, keyword loss after declarative sleep. Surprise picks noise and does no better than training on the anchors alone. The 0.8B AUROC comes from the RTX 3060 run that also picked its declarative sleep buffers. The same scores on the L4 give 0.953.

| model | surprise, all 90 | salience, all 90 | surprise, Kestrel only | salience, Kestrel only |
|---|---|---|---|---|
| Qwen3.5-0.8B | 0.729 | 0.974 | 0.653 | 0.932 |
| Qwen3.5-4B | 0.669 | 0.998 | 0.587 | 0.993 |
| Phi-4-mini | 0.583 | 0.996 | 0.587 | 0.988 |

| keyword loss after declarative sleep | Qwen3.5-0.8B | Qwen3.5-4B | Phi-4-mini |
|---|---|---|---|
| anchors only | 4.366 ± 0.084 | 4.461 ± 0.290 | 6.703 ± 0.548 |
| random top 15 | 6.262 ± 0.207 | 4.883 ± 0.403 | 7.377 ± 1.343 |
| surprise top 15 | 4.311 ± 0.443 | 3.631 ± 0.161 | 6.170 ± 0.529 |
| salience top 15 | 1.689 ± 0.148 | 1.072 ± 0.372 | 1.379 ± 0.126 |
| surprise then salience top 15 | 1.473 ± 0.220 | 0.844 ± 0.242 | 1.539 ± 0.332 |
| signal only oracle | 1.059 ± 0.146 | 0.940 ± 0.276 | 1.197 ± 0.046 |

![Figure 2](results/figures/fig2_dreaming_closes_the_gap.png)

Left, free form accuracy after declarative sleep (hatched) and dreaming sleep (solid). Right, general IQ after dreaming and with MEMORY.md, where the base model scores 15.

| accuracy out of 20, declarative → dreaming | Qwen3.5-0.8B | Qwen3.5-4B | Phi-4-mini |
|---|---|---|---|
| surprise top 15 | 0.3 ± 0.6 → 1.7 ± 0.6 | 1.3 ± 1.2 → 2.7 ± 0.6 | 0.0 ± 0.0 → 0.0 ± 0.0 |
| salience top 15 | 3.7 ± 0.6 → 6.3 ± 0.6 | 6.7 ± 2.3 → 8.7 ± 2.3 | 5.0 ± 3.5 → 9.7 ± 2.1 |
| surprise then salience top 15 | 4.3 ± 2.1 → 4.7 ± 1.5 | 6.0 ± 0.0 → 7.3 ± 2.1 | 3.7 ± 0.6 → 7.7 ± 0.6 |
| signal only oracle | 5.0 ± 1.0 → 8.0 ± 0.0 | 5.3 ± 1.2 → 11.0 ± 1.0 | 4.3 ± 1.5 → 11.0 ± 2.0 |

| keyword loss, declarative → dreaming | Qwen3.5-0.8B | Qwen3.5-4B | Phi-4-mini |
|---|---|---|---|
| surprise top 15 | 4.311 → 4.289 | 3.631 → 3.844 | 6.170 → 6.225 |
| salience top 15 | 1.689 → 1.280 | 1.072 → 1.811 | 1.379 → 0.819 |
| surprise then salience top 15 | 1.473 → 1.280 | 0.844 → 2.261 | 1.539 → 1.245 |
| signal only oracle | 1.059 → 1.112 | 0.940 → 1.800 | 1.197 → 1.262 |

| general IQ out of 15, declarative → dreaming | Qwen3.5-0.8B | Qwen3.5-4B | Phi-4-mini |
|---|---|---|---|
| surprise top 15 | 14.0 → 14.7 | 15.0 → 14.7 | 13.7 → 13.3 |
| salience top 15 | 14.0 → 13.3 | 15.0 → 15.0 | 14.0 → 14.7 |
| surprise then salience top 15 | 13.3 → 14.0 | 15.0 → 14.7 | 14.7 → 13.3 |
| signal only oracle | 14.0 → 13.7 | 15.0 → 15.0 | 14.3 → 14.3 |

![Figure 3](results/figures/fig3_memory_md_vs_sleep_tradeoff.png)

Left, accuracy against extra prompt tokens per query. Right, prefill time and generation VRAM on the two larger models. Sleep adds no prompt tokens, and its inference VRAM is the no memory peak plus a small adapter. Notes in the prompt cost prefill time far more than VRAM, at most 0.8 GB here.

| model | method | accuracy /20 | keyword loss | general /15 | extra prompt tokens | prefill ms | generation VRAM GB |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | no memory | 0 | 5.224 | 15 | 0 | 73 | 1.4 |
| Qwen3.5-0.8B | MEMORY.md, all 100 | 17 | 1.392 | 14 | 3218 | 383 | 1.8 |
| Qwen3.5-0.8B | MEMORY.md, gated top 15 | 17 | 1.571 | 14 | 542 | 127 | 1.5 |
| Qwen3.5-0.8B | salience top 15 dream | 6.3 ± 0.6 | 1.280 ± 0.275 | 13.3 ± 0.6 | 0 | 112 | same as no memory |
| Qwen3.5-4B | no memory | 0 | 4.724 | 15 | 0 | 101 | 7.9 |
| Qwen3.5-4B | MEMORY.md, all 100 | 20 | 1.473 | 15 | 3218 | 1230 | 8.7 |
| Qwen3.5-4B | MEMORY.md, gated top 15 | 18 | 1.778 | 15 | 524 | 192 | 8.0 |
| Qwen3.5-4B | salience top 15 dream | 8.7 ± 2.3 | 1.811 ± 0.100 | 15.0 ± 0.0 | 0 | 152 | same as no memory |
| Phi-4-mini | no memory | 0 | 7.637 | 15 | 0 | 54 | 7.2 |
| Phi-4-mini | MEMORY.md, all 100 | 18 | 2.379 | 13 | 2889 | 518 | 7.8 |
| Phi-4-mini | MEMORY.md, gated top 15 | 18 | 2.393 | 12 | 453 | 91 | 7.3 |
| Phi-4-mini | salience top 15 dream | 9.7 ± 2.1 | 0.819 ± 0.265 | 14.7 ± 0.6 | 0 | 75 | same as no memory |

![Figure 4](results/figures/fig4_hard_salience_probe.png)

The hard probe. Every one of the 25 messages names Kestrel Labs and states a concrete rule, so only the role decides relevance. Left, AUROC of the backend rules against the other departments' rules. Right, backend rules among the 10 highest scores, where a random pick finds 4.

| model | score | backend rules mean | other rules mean | AUROC | backend rules in top 10 |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | surprise | 4.590 | 4.733 | 0.427 | 3 |
| Qwen3.5-0.8B | salience, vague goal card | 0.854 | 0.828 | 0.633 | 5 |
| Qwen3.5-0.8B | salience, original goal card | 0.892 | 0.867 | 0.713 | 5 |
| Qwen3.5-4B | surprise | 4.030 | 4.189 | 0.420 | 3 |
| Qwen3.5-4B | salience, vague goal card | 0.830 | 0.613 | 0.887 | 7 |
| Qwen3.5-4B | salience, original goal card | 0.965 | 0.786 | 0.987 | 9 |
| Phi-4-mini | surprise | 4.434 | 4.516 | 0.433 | 3 |
| Phi-4-mini | salience, vague goal card | 0.999 | 0.989 | 0.950 | 8 |
| Phi-4-mini | salience, original goal card | 1.000 | 0.999 | 0.897 | 7 |

## What failed and the limits

- **One by one writes hit a wall:** writing each message into the LoRA the moment it arrived either stored nothing (gentle settings) or kept only the last rule or two while general IQ fell (strong settings). Every result above uses sleep over a buffer instead. The numbers for this phase are in the run logs of commit 3, not in `results/`.
- **Salience needs a budget, not a cutoff:** the model leans towards Yes, so a 0.5 cutoff kept 91 of 100 messages on the clean stream. The ranking was near perfect, so every selector here keeps a fixed 15. That budget was chosen knowing the stream holds 10 rules, which flatters every selector.
- **The surprise cut drops a rule:** keeping the more surprising half before salience removes R01, the deploy window rule, on all three models, since it is the least surprising rule. The two stage selector therefore never keeps more than 9 of 10 rules.
- **Likelihood and generation disagree:** declarative sleep on a salience based buffer beats MEMORY.md on keyword loss on the two larger models, and trails it by at most 0.29 on 0.8B, yet averages 3.7 to 6.7 of 20 where MEMORY.md answers 17 to 20. Dreaming raises accuracy while keyword loss can rise, from 0.844 to 2.261 for the two stage selector on Qwen3.5-4B, since the model learns its own phrasing of a rule rather than the gold one.
- **Applied questions stay hard:** sleep stores a rule well enough to state it and rarely well enough to apply it to a new scenario. A gated sleep run answers 0 to 4 of the 10 applied questions, and 5 at best for the dreaming oracle, against 6 to 10 for MEMORY.md.
- **The dream prompt knows the test format:** it asks for direct and practical questions, the two kinds the onboarding eval asks. It never reads the eval, but part of the dreaming gain may be format matching.
- **The recipe was tuned on the test questions:** the learning rate, the step counts and the number of passes were chosen by watching the 20 onboarding questions that every table above reports. All methods share that one recipe, so comparisons between them are fair, but the absolute scores are optimistic.
- **Some gains sit inside the noise:** on Qwen3.5-4B, dreaming moves salience from 6.7 ± 2.3 to 8.7 ± 2.3 and the two stage selector from 6.0 ± 0.0 to 7.3 ± 2.1, both within the spread of 3 seeds. Only the oracle's gain there, 5.3 to 11.0, clears it.
- **Salience on 0.8B mostly spots a rule:** against other departments' rules, 0.8B salience scores an AUROC of 0.633 to 0.713 and puts 5 backend rules in its top 10. So its strong showing against branded noise and branded obvious facts measured whether a message is a rule at all. Whose rule it is, it barely tells apart. Phi-4-mini says Yes to almost everything (means of 0.989 to 1.000), so its ranking works while its probabilities say little. A more detailed goal card helps Qwen3.5-4B and hurts Phi-4-mini.
- **Small models move with the hardware:** the same 0.8B weights gave slightly different salience scores on the RTX 3060 and the L4, enough to change 2 messages in the salience top 15 and 1 in the two stage top 15. The 0.8B declarative rows used the 3060 buffers and the 0.8B dreaming and MEMORY.md rows used the L4 ones. On the two larger models every comparison uses identical buffers.
- **Sleep is not free at inference:** the LoRA stays unmerged, so prefill rises from 101 to 152 ms on Qwen3.5-4B and from 54 to 75 ms on Phi-4-mini. Merging the adapter would remove that.
- **An earlier VRAM figure was wrong:** the first MEMORY.md runs measured peak VRAM across answering and loss scoring together. Scoring builds logits over the whole vocabulary for every prompt token, which made all 100 notes look like 9 to 16 GB. Answering alone peaks at most 0.8 GB above no memory, and the tables above use that.
- **Scope:** one synthetic domain, 100 messages and 10 rules, a rank 4 LoRA, one sleep recipe tuned on 0.8B and reused on the larger models, 3 seeds per sleep row and one greedy run per MEMORY.md row. The general set was chosen so the base 0.8B scores 15 of 15, so it measures forgetting of known skills, not ability.

## Reproduce

```bash
uv sync
uv run pytest
uv run python scripts/run_in_context_baseline.py --model Qwen/Qwen3.5-0.8B
uv run python scripts/run_adversarial_multiseed.py --model Qwen/Qwen3.5-0.8B
uv run python scripts/run_dreaming_showdown.py --model Qwen/Qwen3.5-0.8B --seeds 0 1 42
uv run python scripts/run_hard_salience_probe.py --model Qwen/Qwen3.5-0.8B
uv run python scripts/plot_results.py
```

On a larger GPU, `bash scripts/colab_run.sh <model>` runs the first two experiments, `bash scripts/colab_dream.sh <model>` runs dreaming, and `bash scripts/colab_review_fixes.sh` reruns MEMORY.md and the hard probe for all three models. `pyproject.toml` pulls torch from the CUDA 13.4 index, so check `nvidia-smi` first. Any model other than Qwen3.5-0.8B writes to `results/<org>__<name>/`. The data generators are `data/generate_stream.py`, `data/generate_adversarial_stream.py` and `data/generate_hard_salience_probe.py`, all seeded and offline.
