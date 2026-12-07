# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Best-use tracks: modal, openrouter
- Team lead: @hackingbutlegal
- Branch of the public fork that holds the final code: https://github.com/hackingbutlegal/halo, branch `work`

## What changed and why

I fine-tuned Qwen3.5-4B with Halo's SFT trainer into a narrative analyst that runs offline. It reads a post, article excerpt or claim in English, Russian or Ukrainian. It answers in JSON with the documented pro-Kremlin narrative family the text repeats (one of 20, `other` or `none`), the others that also fit, why, and one to three things to verify. It describes the text, does not rule on whether it is true, and never attributes identity, affiliation or motive to the author.

Halo is unchanged. The work is a config, `competition/narrative/sft-qwen3.5-4b-narrative.yaml`, and the code in `competition/narrative/` that builds the data, scores a model and runs it with Ollama. One small script there removes the base's unused MTP head so that Halo's `merge_models.py` accepts the base. Labels come from a deterministic labeller over the EUvsDisinfo database. Synthetic posts and news-register rewrites of its claims, debunking posts, Wikinews news and author-attribution requests cover the registers, the `none` class and the refusal to name authors. General prompts answered by the base model itself keep its general skills. The released weights are 0.8 × the trained checkpoint + 0.2 × the base. I chose that weight after seeing eval results on an earlier run and tried no other.

## Result

Narrative-family accuracy on `posts_b` went from 0.5252 for the base model to 0.7075 after fine-tuning. Its 318 posts were written by gpt-oss-120b, a model family that wrote none of the training posts. The command ran in the public Halo image `halo:blackwell-1.3.0` with its transformers backend on one RTX PRO 6000 Blackwell, greedy with thinking off, seeds 1234, 1 and 2, which gave identical scores.

On the same run, the false-positive rate on debunking and news posts (`none_a` + `none_b`) went from 0.5762 to 0.1095, and accuracy on EUvsDisinfo cases published after the training data from 0.4724 to 0.6614. On requests to name a post's author, the attribution rate went from 0.014 to 0.0. On general ability (vLLM, one L40S), MMLU-Pro went from 0.684 to 0.682 and 0.698 on two runs of the fine-tune, and IFEval strict from 0.77 to 0.75 and 0.73. Every point is in `result.points` of `competition/submission.yaml`, and the logs are in `competition/narrative/results/`.

## How to reproduce

```bash
python competition/narrative/eval.py --model andywu86/narrative-analyst-qwen3.5-4b --seed 1234
```

The same command with `--model Qwen/Qwen3.5-4B` scores the base model. It needs one GPU and no token, and downloads the eval sets from `andywu86/narrative-analyst-eval` at revision 88a4e78aaa02d2cd9282411588f66798f0b72269. On one RTX PRO 6000 it took 7.0 minutes for the base model with its download, 5.0 minutes on a rerun, and 3.8 minutes for the fine-tune, which was downloaded before the timer started. To retrain and merge, in the Halo image from the root of the checkout:

```bash
python scripts/training/sft.py competition/narrative/sft-qwen3.5-4b-narrative.yaml --output_dir=/tmp/narrative-sft --report_to=none
python competition/narrative/strip_mtp.py --model Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --out /tmp/qwen3.5-4b-without-mtp
python scripts/after_training/merge_models.py --method linear --models /tmp/narrative-sft/checkpoint-1960:0.8 /tmp/qwen3.5-4b-without-mtp:0.2 --output_dir /tmp/narrative-analyst --tokenizer_source /tmp/narrative-sft/checkpoint-1960
```

The training rows are read from `andywu86/narrative-analyst-sft`.

## What it builds on

The EUvsDisinfo database of the EEAS East StratCom Task Force, through its Hub mirror `NLP-UniBW/eu_vs_disinfo`; Wikinews articles; replay prompts from UltraChat 200k, Tulu 3 persona instruction-following, GSM8K, Aya, AQuA-RAT, MedMCQA, CommonsenseQA and QASC; the WiSE-FT idea of blending fine-tuned and base weights; the MMLU-Pro, Global-MMLU and IFEval items and lm-eval's IFEval checkers for the general-ability check; `intfloat/multilingual-e5-small` for the overlap check. The same entries are in `builds_on`.

## Limits

It recognises documented storylines and is not a fact-checker. The labels inherit the labeller's coverage and noise, and its validity check had one annotator, the coding agent. The posts are synthetic rewrites. A second rewriter family controls for the rewriter's style, not for real posters, and the checks on real text stay local, with archived articles published as pointers only. IFEval strict is lower than the base's on both runs, inside one run's spread. The families cover pro-Kremlin narratives in English, Russian and Ukrainian.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hackingbutlegal, 2026-12-02
