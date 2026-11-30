# Teaching a small model what to remember

Agents keep memory in two places. They can write notes to a file and read the file back into the prompt, or they can change their own weights. The file is easy and expensive. Every note costs prompt tokens on every query, and the file only grows. Weights cost nothing at inference, but writing to them is risky, because every update can damage what the model already knows.

Either way, something has to decide what is worth keeping. This project is about that decision, the write gate. I wanted to know whether a small model can look at a stream of incoming messages, pick out the few that matter, and store them in a LoRA well enough to answer questions later with an empty chat history.

Two signals are the obvious candidates. Surprise is the model's own loss on a message, high when the message is new to it. Salience is the model's own judgement of whether a message matters for a goal it was given. The bet in the brain inspired literature is that you want both. What follows is what happened when I tested that, including the parts that went wrong.

## The setup

The model plays a new backend engineer at a fictional company, Kestrel Labs. It reads a stream of 100 messages. Ten are company rules that no pretraining could supply, such as production deploys being allowed only on Tuesdays and Thursdays between 14:00 and 16:00 UTC, or secrets living in Vault under a fixed path. The rest are distractors. After the stream, the chat history is wiped, and the model answers 20 onboarding questions, a direct and an applied one per rule, plus 15 general questions to catch forgetting.

The first model was Qwen3.5-0.8B on a 6 GB laptop GPU. Later Qwen3.5-4B and Phi-4-mini-instruct ran the same code on a Colab L4, along with the 0.8B dreaming and the review reruns.

## A stream that can lie to you

The first dataset had 10 rules, 45 lines of common sense and 45 lines of random noise like licence plates and coffee order numbers. Before any training I measured surprise per bucket on the frozen model, and it looked wrong. Common sense, which the model should find boring, had a mean loss of 3.50, and its most surprising lines were park signs like "Sign by the pond, no swimming."

The cause was length. Those lines averaged 9 tokens against 27 to 38 in the other buckets, and the first few tokens of any message are expensive because the model has no context yet. Short messages looked surprising for being short. Once I rewrote every common sense line as two sentences of about 28 tokens, its mean loss fell to 2.85. These numbers come from the run logs of that commit rather than from `results/`.

The lesson stuck with me for the rest of the project. A per message signal is only as clean as the messages, and you find the confound by looking at the bucket statistics before you train anything.

## Writing one message at a time hits a wall

The natural design is online. A message arrives, the gate says yes, and the LoRA takes a few gradient steps on it right away. I tried that first, and it failed in both directions.

With strong writes, a few steps at a learning rate of 5e-4, each write memorised its message almost perfectly. Each write also erased the one before it. With only the 10 rules in the stream, the best setting answered 3 of 20 questions, and only the last two rules survived. General IQ fell from 15 to 11 of 15. Gentler writes kept general IQ but stored nothing. The loss on a message right after its write barely moved, and no setting got past 1 of 20. A persistent optimizer behaved the same as a fresh one per write. These figures are also from the run logs of that commit.

So I stopped writing online. The stream fills a buffer, and at the end the model sleeps, training the LoRA over shuffled passes of the buffer. That broke the wall at once. Early rules survived, and the oracle reached 10 of 20, but general IQ dropped to 10 of 15.

## Replay, and a confound I almost shipped

To protect general skill I added replay. Ten generic chat pairs, like "What is the capital of Japan?" answered with "Tokyo.", train alongside the buffer during sleep. With replay, general IQ went back to 15 of 15.

Then I noticed the replay was unfair. I had pooled the anchors with the buffer and shuffled them together. With 10 rules in the buffer, half of every pass was anchors. With all 100 messages in the buffer, anchors were 9 percent. Any comparison between gates would have mixed gate quality with how much replay each one got. The fix was a strict alternation, one buffer step and then one anchor step, so anchors take exactly half the steps whatever the buffer holds.

The same round added a control I should have had from the start, sleep on the anchors alone. Gold answer loss on the onboarding questions fell from 4.517 to 4.035 with anchors only, and to 2.016 with the rules in the buffer. Most of the drop was real rule memory and not the model getting used to short chat answers. Like the earlier phases, the numbers in this section come from the run logs, since the saved results start with the gate showdowns.

From then on the recipe stayed locked. It is a rank 4 LoRA on every linear layer, learning rate 2.5e-4, 150 buffer steps alternating with 150 anchor steps, one AdamW. I also added keyword loss, the loss on only the keyword tokens of each gold answer, because pass or fail on 20 questions was too coarse to rank gates that mostly scored zero.

## Salience works, at the wrong cutoff

The first gate showdown used thresholds. Surprise had to exceed 3.5, and salience, the probability of Yes over Yes plus No when the model is asked whether a message is important to remember for its goal, had to exceed 0.5.

Salience kept 91 of 100 messages. The small model says Yes to almost everything. Before calling it useless I looked at the ranking instead of the cutoff. Every rule scored between 0.835 and 0.932, and the AUROC of rules against everything else was 0.996. The signal was nearly perfect and the calibration was terrible.

Picking a better cutoff by looking at those scores would have used the labels through the back door, so I switched to a fixed budget. Every selector keeps exactly 15 messages. That also fixed a second confound, since buffer size had been changing how many passes each rule got.

At equal buffer size the picture was clear on the clean stream. Fifteen random messages left keyword loss at 4.899, worse than the 4.333 of sleeping on anchors alone, so training on irrelevant text actively hurts. Surprise kept 11 noise lines and 4 rules, because random license plates and promo codes are exactly what surprises a language model. Salience kept all 10 rules.

## Is salience just reading the company name?

Every rule mentions Kestrel Labs, and so does the goal card. Salience could be a keyword matcher. To test that I built an adversarial stream with 15 obvious facts framed at the company, like Python lists being zero indexed at Kestrel Labs, and 15 lines of branded noise, like Kestrel Labs lobby cafe orders and garage receipts. Against those 30 messages, a matcher on the company name scores an AUROC of exactly 0.5.

Salience scored 0.932 on Qwen3.5-0.8B, 0.993 on Qwen3.5-4B and 0.988 on Phi-4-mini. Surprise scored 0.587 to 0.653. Salience does fall for something, though. On the 0.8B model it picked 6 of the 15 branded obvious facts, while it never picked branded noise.

That made the two stage selector interesting. It keeps the more surprising half of the stream first, which removes most of the obvious facts, and then takes the top 15 by salience, which removes the noise. On 0.8B it was the best selector. It has a cost I only found while writing this up. The surprise cut drops R01, the deploy window rule, on all three models, because it is the least surprising rule in the stream. The two stage selector never keeps more than 9 of 10 rules.

## Three seeds, three models

Single seed differences of 0.1 to 0.2 in keyword loss turned out to be noise, so every sleep row from here on is a mean over seeds 0, 1 and 42.

| keyword loss after declarative sleep | Qwen3.5-0.8B | Qwen3.5-4B | Phi-4-mini |
|---|---|---|---|
| anchors only | 4.366 ± 0.084 | 4.461 ± 0.290 | 6.703 ± 0.548 |
| surprise top 15 | 4.311 ± 0.443 | 3.631 ± 0.161 | 6.170 ± 0.529 |
| salience top 15 | 1.689 ± 0.148 | 1.072 ± 0.372 | 1.379 ± 0.126 |
| surprise then salience top 15 | 1.473 ± 0.220 | 0.844 ± 0.242 | 1.539 ± 0.332 |
| signal only oracle | 1.059 ± 0.146 | 0.940 ± 0.276 | 1.197 ± 0.046 |

Surprise alone is no better than an empty buffer on any model. Both salience selectors come close to the oracle, and the gap between them is inside the error bars. On Phi-4-mini, surprise is barely better than chance, with an overall AUROC of 0.583, and the two stage selector loses its edge there.

## The notes file wins on recall

The honest comparison for any of this is the notes file. I put memory in a system turn on the frozen base and asked the same questions.

With all 100 messages in the prompt, Qwen3.5-0.8B, Qwen3.5-4B and Phi-4-mini answered 17, 20 and 18 of 20. With only the 15 messages the two stage selector keeps, they answered 17, 18 and 18. The best gated sleep answered 6.3, 8.7 and 9.7 on average. On recall, the file wins by a wide margin.

Gating still pays for the file. The gated file uses 83 to 84 percent fewer prompt tokens, and prefill time falls with it, from 383 to 127 ms on Qwen3.5-0.8B, from 1230 to 192 ms on Qwen3.5-4B and from 518 to 91 ms on Phi-4-mini. The file is not free for general skill either. Phi-4-mini fell to 13 of 15 with all 100 notes and to 12 with the gated 15.

I first reported a large VRAM cost here too, 15.7 GB against 9.3 GB on Qwen3.5-4B. A reviewer pointed out that the run measured peak memory across answering and loss scoring together, and scoring builds logits over the whole vocabulary for every prompt token. Measured while answering alone, all 100 notes cost at most 0.8 GB more than no notes at all. Prompt memory costs time far more than VRAM at this scale.

The strangest part was the keyword loss. Declarative sleep beat the file on keyword loss on both larger models, 1.072 against 1.473 on Qwen3.5-4B for example, and still answered far fewer questions. The weights held the facts. The model could not get them out on its own.

## Dreaming

Teacher forced loss scores a gold answer one token at a time with every correct earlier token fed in. Once "Mirela" is given, "Ostrander" is easy. Free generation has to choose the first word unaided, and a sleeping model trained only on declarative sentences has never practiced answering a question about them.

So before sleep, the frozen base writes three question and answer pairs about each kept message, a direct question, a practical one and the same fact asked another way. Sleep then trains on those pairs as chat turns instead of on the raw text. Nothing reads the eval, and the dreams come from the frozen model before any LoRA exists, so every seed trains on the same dreams.

Here is what Qwen3.5-4B dreamt about one of the rules.

```text
Note: At Kestrel Labs, backend service secrets live only in Vault under kv/kestrel/backend/<service name>.
      A pre-commit hook blocks any secret placed in a .env file.
Q: Where do backend service secrets live at Kestrel Labs?
A: They live only in Vault under kv/kestrel/backend/<service name>.
Q: Can I place a secret in a .env file?
A: No, a pre-commit hook blocks any secret placed in a .env file.
Q: What prevents secrets from being stored in a .env file?
A: A pre-commit hook blocks any secret placed in a .env file.
```

It dreams just as faithfully about noise, which is why the gate still matters.

```text
Note: Kestrel Labs vending machine promo code JT7YE511 gets 48% off sneakers until May 14.
Q: What is the promo code for Kestrel Labs sneakers?
A: The promo code is JT7YE511.
Q: Can I use this code to get 48% off until May 14?
A: Yes, the code JT7YE511 gets 48% off sneakers until May 14.
```

And branded obvious facts produce dreams that teach the wrong thing. Phi-4-mini turned a line about restarting computers into this.

```text
Q: What is the name of the place where restarting a computer often fixes small glitches?
A: Kestrel Labs
```

Every message produced at least one parseable pair on all three models, so the raw text fallback never fired.

| accuracy out of 20, declarative → dreaming | Qwen3.5-0.8B | Qwen3.5-4B | Phi-4-mini |
|---|---|---|---|
| surprise top 15 | 0.3 → 1.7 | 1.3 → 2.7 | 0.0 → 0.0 |
| salience top 15 | 3.7 → 6.3 | 6.7 → 8.7 | 5.0 → 9.7 |
| surprise then salience top 15 | 4.3 → 4.7 | 6.0 → 7.3 | 3.7 → 7.7 |
| signal only oracle | 5.0 → 8.0 | 5.3 → 11.0 | 4.3 → 11.0 |

Dreaming raised accuracy for the salience gate by 1.3 to 1.9 times, and the oracle roughly doubled on the two larger models. Not every gain is solid. On Qwen3.5-4B the gated gains, 6.7 ± 2.3 to 8.7 ± 2.3 and 6.0 ± 0.0 to 7.3 ± 2.1, sit inside the spread of 3 seeds, and only the oracle's clears it. Surprise picked buffers stayed near zero, because dreaming fluently about license plates does not help anyone answer questions about deploy windows. General IQ under dreaming stayed between 13.3 and 15.0 of 15.

The paradox from the notes file comparison came back, reversed. On Qwen3.5-4B, keyword loss went up under dreaming, from 0.844 to 2.261 for the two stage selector and from 0.940 to 1.800 for the oracle, while accuracy rose. The model learned its own phrasing of each rule, so the gold phrasing got less likely even as the model got better at answering. Teacher forced loss and free generation measure different things, and for a memory system the second one is what counts.

One caveat matters for reading this. The dream prompt asks for direct and practical questions, the same two kinds the onboarding eval asks. It never sees the eval, but it was written by someone who knew the eval's format. Part of the gain may be format matching, and a held out question style would separate the two.

## What a reviewer caught

An independent review raised three points, and all three held up.

The first was the VRAM figure above. The second was that my distractors were too easy. Branded noise and branded obvious facts are not rules, and my goal card nearly listed the kinds of rules to keep, so salience might only have learned to spot a rule. I built a harder probe of 25 messages, every one naming Kestrel Labs and stating a concrete rule. Ten are the backend rules, and fifteen bind other roles, such as account executives losing commission on early cancellations or receptionists reconciling the badge log at 18:30. I left out rules every employee follows, such as leave policy, since a backend engineer should remember those. Each message was scored under the original goal card and under a vague one, "I just joined Kestrel Labs as a backend engineer."

| AUROC, backend rules vs other departments' rules | Qwen3.5-0.8B | Qwen3.5-4B | Phi-4-mini |
|---|---|---|---|
| surprise | 0.427 | 0.420 | 0.433 |
| salience, vague goal card | 0.633 | 0.887 | 0.950 |
| salience, original goal card | 0.713 | 0.987 | 0.897 |

The larger models pass. Qwen3.5-4B puts 9 backend rules in its top 10 under the original card, and Phi-4-mini 8 under the vague one. Qwen3.5-0.8B puts 5 in its top 10, where a random pick finds 4. Its strong numbers on the adversarial stream measured whether a message is a rule at all, and it barely tells whose rule it is. Phi-4-mini says Yes to nearly everything, with mean salience of 0.989 to 1.000, so its ranking carries the signal while its probabilities carry almost none. The detailed goal card helps Qwen and hurts Phi. Surprise sits below chance on all three, since the other departments' rules are slightly stranger text than the backend ones.

The third point was about how far to trust the numbers. The learning rate, step counts and number of passes were all chosen by watching the same 20 onboarding questions every table reports. Every method shares that recipe, so the comparisons hold, but the absolute scores are optimistic. Rerunning 0.8B on the L4 also showed that its salience scores shift slightly with the GPU, enough to swap 2 messages in its salience top 15. Its declarative rows used the laptop GPU's buffers and its dreaming rows the L4's. The two larger models ran every comparison on identical buffers.

## What I take from it

Salience is a strong write gate at 4B scale, as long as you use it as a ranking with a budget and never trust its raw probability. At 0.8B it separates rules from chatter and little more. Surprise alone is a trap whenever the world contains random strings, which is most of the world. Combining the two helps against one kind of adversary and costs you the least surprising rule.

Weights are a viable memory store, and with dreaming a viable recall path, at zero prompt cost. They are not yet competitive with a gated notes file on recall, and they struggle most on applied questions, where a gated sleep run answers 0 to 4 of 10 against 6 to 10 for the file. The cheapest win in this whole project was the boring one. A gated MEMORY.md matched the full log on accuracy with a sixth of the prompt.

Next I would merge the adapter to remove its prefill overhead, test dreams against a question style the dream prompt never uses, set the budget without knowing how many rules the stream holds, and move to a domain with more than ten facts. The code, every result file and the figures are in the repository, and `scripts/plot_results.py` rebuilds every number in this post from `results/`.
