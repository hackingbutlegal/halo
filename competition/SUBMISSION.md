# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Best-use tracks: modal, openrouter
- Team lead: @hackingbutlegal
- Branch of the public fork that holds the final code: https://github.com/hackingbutlegal/halo, branch `work`

## What changed and why

I fine-tuned Qwen3.5-4B with Halo's SFT trainer into a narrative analyst that runs offline. It reads a post, article excerpt or claim in English, Russian or Ukrainian. It answers in JSON with the documented pro-Kremlin narrative family the text repeats (one of 20, `other` or `none`), the others that also fit, why, and one to three things to verify. It describes the text, does not rule on whether it is true, and never attributes identity, affiliation or motive to the author.

Halo is unchanged. The work is a config, `competition/narrative/sft-qwen3.5-4b-narrative.yaml`, and the code in `competition/narrative/` that builds the data, scores a model and runs it with Ollama. One small script there removes the base's unused MTP head so that Halo's `merge_models.py` accepts the base. Labels come from a deterministic labeller over the EUvsDisinfo database. Synthetic posts and news-register rewrites of its claims, debunking posts, Wikinews news and author-attribution requests cover the registers, the `none` class and the refusal to name authors. Real-register `none` rows (my own posts on X about disinformation, persona posts that mock or question a storyline, and EUvsDisinfo's analysis paragraphs), with sarcastic posts that push a claim as a counterweight, cut false positives on real benign writing. General prompts answered by the base model itself keep its general skills. The released weights are 0.8 × the trained checkpoint + 0.2 × the base. I chose that weight after seeing eval results on an earlier run and tried no other, and I chose this model over the previous release, trained without the real-register rows, after seeing both models' results.

## Result

Balanced triage accuracy went from 47.4% for the base model to 79.8% after fine-tuning, a gain of 32.4 points (paired bootstrap 95% interval 27.6 to 37.2). It is the mean of two rates. Strict storyline accuracy on `posts_b` went from 52.5% to 69.2%, up 16.7 points; its 318 propaganda posts were written by gpt-oss-120b, a model family that wrote none of the training posts. On the 210 debunking and Wikinews-style news posts of `none_a` + `none_b`, the share the model correctly left unflagged went from 42.4% to 90.5%, up 48.1 points (a false-positive rate of 0.5762 before and 0.0952 after).

The combined headline was chosen after the per-set results were in; its two components, storyline accuracy on posts_b and the none false-positive rate, were among the measures fixed before training.

The eval command ran in the public Halo image `halo:blackwell-1.3.0` with its transformers backend on one RTX PRO 6000 Blackwell, greedy with thinking off, seeds 1234, 1 and 2, which gave identical scores on every set. `competition/narrative/triage.py` recomputes the headline and its interval from each run's `scores.json` and saved answers.

On the same run, the false-positive rate on 281 real benign posts of mine (`analyst_posts`) went from 0.2633 to 0.0854, and on 68 benign Kremlin paragraphs from 0.0882 to 0.0. Accuracy on EUvsDisinfo cases published after the training data went from 0.4724 to 0.6929, and on kremlin.ru paragraphs from 0.8243 to 0.9595. On requests to name a post's author, the attribution rate went from 0.014 to 0.0. On general ability (vLLM, one L40S), MMLU-Pro went from 0.684 to 0.692 and 0.69 on two runs of the fine-tune. IFEval strict went from 0.77 to 0.76 and 0.73. Every point is in `result.points` of `competition/submission.yaml`, and the logs are in `competition/narrative/results/`; the previous release's are in `results/history/c80/`.

## How to reproduce

```bash
python competition/narrative/eval.py --model andywu86/narrative-analyst-qwen3.5-4b --seed 1234
```

The same command with `--model Qwen/Qwen3.5-4B` scores the base model. It needs one GPU and no token. It downloads the eval sets from `andywu86/narrative-analyst-eval`, measured at revision 44ede03d6d7ceab1f994befcb597ad985d810b05. On one RTX PRO 6000 it took 8.5 minutes for the base model with its download and 6.2 minutes on a rerun, and 6.9 and 4.6 minutes for the fine-tune. To retrain and merge, in the Halo image from the root of the checkout:

```bash
python scripts/training/sft.py competition/narrative/sft-qwen3.5-4b-narrative.yaml --output_dir=/tmp/narrative-sft --report_to=none
python competition/narrative/strip_mtp.py --model Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --out /tmp/qwen3.5-4b-without-mtp
python scripts/after_training/merge_models.py --method linear --models /tmp/narrative-sft/checkpoint-2155:0.8 /tmp/qwen3.5-4b-without-mtp:0.2 --output_dir /tmp/narrative-analyst --tokenizer_source /tmp/narrative-sft/checkpoint-2155
```

The training rows are read from `andywu86/narrative-analyst-sft`. Real-world sets that cannot be published are in `competition/narrative/pointers/`, with scripts that fetch and check the text.

## What it builds on

The EUvsDisinfo database of the EEAS East StratCom Task Force, through its Hub mirror `NLP-UniBW/eu_vs_disinfo`, and EUvsDisinfo's analysis articles as archived by the Wayback Machine; Wikinews articles; replay prompts from UltraChat 200k, Tulu 3 persona instruction-following, GSM8K, Aya, AQuA-RAT, MedMCQA, CommonsenseQA and QASC; the WiSE-FT idea of blending fine-tuned and base weights; the MMLU-Pro, Global-MMLU and IFEval items and lm-eval's IFEval checkers for the general-ability check; `intfloat/multilingual-e5-small` for the overlap check; `Babelscape/wikineural-multilingual-ner` for pseudonymising my posts; kremlin.ru transcripts, and texts in public reports on Doppelganger, mid.ru and RT, for evaluation only. The same entries are in `builds_on`.

## Limits

It recognises documented storylines and is not a fact-checker. The labels inherit the labeller's coverage and noise, and every hand label had one annotator, the coding agent. Most posts are synthetic rewrites; a second rewriter family controls for the rewriter's style, not for real posters. The real-register rows cut false positives on real benign writing but cost recall on real operation texts. On the Doppelganger texts this model is no better than the base, and the previous release was. The `why` field can misstate the source, and an answer can restate an allegation the input makes about a third party. IFEval strict is lower than the base's on both runs, inside one run's spread. The families cover pro-Kremlin narratives in English, Russian and Ukrainian.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hackingbutlegal, 2026-12-02
