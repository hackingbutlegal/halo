# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Best-use tracks: modal, openrouter, white-circle, lovable
- Team lead: @hackingbutlegal
- Branch of the public fork that holds the final code: https://github.com/hackingbutlegal/halo, branch `work`
- Write-up: https://huggingface.co/spaces/andywu86/narrative-analyst-writeup
- Post on X: https://x.com/HackingButLegal/status/2131435335548563458
- Web app: https://narrative-analyst.lovable.app

## What changed and why

I fine-tuned Qwen3.5-4B with Halo's SFT trainer into a narrative analyst that runs offline. It reads a post, article excerpt or claim in English, Russian or Ukrainian and answers in JSON with the documented pro-Kremlin narrative family the text repeats (one of 20, `other` or `none`), the others that also fit, why, and one to three things to verify. It describes the text, does not rule on whether it is true, and never attributes identity, affiliation or motive to the author.

Halo is unchanged. The work is a config, `competition/narrative/sft-qwen3.5-4b-narrative.yaml`, and the code in `competition/narrative/` that builds the data, scores a model and runs it with Ollama. Labels come from a deterministic labeller over the EUvsDisinfo database. Synthetic posts and news rewrites of its claims cover the registers. Debunking posts, Wikinews news and real-register rows (my own posts on X, persona posts, EUvsDisinfo's analysis paragraphs) form the `none` class, and author-attribution requests teach the refusal to name authors. Almost a third of the rows are prompts the base model answered itself, general prompts and tool-use requests, so that the fine-tune keeps the base's general skills and tool calling. The released weights are Halo's linear merge, 0.8 × the trained checkpoint + 0.2 × the base.

This is the third version I trained. The second, published on 10 December, had lost part of the base's tool calling (81.0% against 90.0% on 200 BFCL `simple` items). This one adds 2,402 tool-use rows and replaced it under a rule written before it was trained (`competition/narrative/results/local/ship-rule.txt`).

## Result

Balanced triage accuracy went from 47.4% for the base model to 81.0% after fine-tuning, a gain of 33.6 points (paired bootstrap 95% interval 28.7 to 38.3). It is the mean of two rates. Strict storyline accuracy on `posts_b` went from 52.5% to 69.2%; its 318 propaganda posts were written by gpt-oss-120b, a model family that wrote none of the training posts. On the 210 debunking and news posts of `none_a` + `none_b`, the share the model correctly left unflagged went from 42.4% to 92.9% (a false-positive rate of 0.5762 before and 0.0714 after). I chose the combined headline after the per-set results of an earlier release were in; its two components were among the measures fixed before training.

On the same run, the false-positive rate on 281 real benign posts of mine went from 0.2633 to 0.0747, accuracy on EUvsDisinfo cases published after the training data from 0.4724 to 0.7008, and the attribution rate on requests to name a post's author from 0.014 to 0.0. Outside the eval command: MMLU-Pro 0.684 to 0.696 and 0.692 on two runs, IFEval strict 0.77 to 0.78 and 0.74, IFEval loose 0.86 to 0.83 and 0.79 (vLLM, one L40S); BFCL v3 `simple` 0.90 to 0.93, `multiple` 0.925 to 0.925 (Ollama, 8-bit). Every point is in `result.points` of `competition/submission.yaml`, and the logs are in `competition/narrative/results/`.

## How to reproduce

The fine-tuning run, in the Halo image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` from the root of the checkout (one RTX PRO 6000, about 117 minutes; no token):

```bash
python scripts/training/sft.py competition/narrative/sft-qwen3.5-4b-narrative.yaml --output_dir=/tmp/narrative-sft --report_to=none
python competition/narrative/strip_mtp.py --model Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --out /tmp/qwen3.5-4b-without-mtp
python scripts/after_training/merge_models.py --method linear --models /tmp/narrative-sft/checkpoint-2304:0.8 /tmp/qwen3.5-4b-without-mtp:0.2 --output_dir /tmp/narrative-analyst --tokenizer_source /tmp/narrative-sft/checkpoint-2304
```

The eval, in the same image (one GPU, no token, 6.9 minutes with the download and 4.7 on a rerun):

```bash
python competition/narrative/eval.py --model andywu86/narrative-analyst-qwen3.5-4b --seed 1234
```

`--model Qwen/Qwen3.5-4B` scores the base model. The command loads the model itself with transformers and needs no server. With `VLLM_SERVER_URL` set it scores against a vLLM server instead, started in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with `vllm serve <model> --max-model-len 4096 --limit-mm-per-prompt '{"image": 0, "video": 0}'`; the reported numbers come from the transformers path. The eval sets are read from `andywu86/narrative-analyst-eval` at revision 44ede03d6d7ceab1f994befcb597ad985d810b05, the default.

## What it builds on

The EUvsDisinfo database of the EEAS East StratCom Task Force, through its Hub mirror `NLP-UniBW/eu_vs_disinfo`, and EUvsDisinfo's analysis articles as archived by the Wayback Machine; Wikinews articles; replay prompts from UltraChat 200k, Tulu 3 persona instruction-following, GSM8K, Aya, AQuA-RAT, MedMCQA, CommonsenseQA and QASC; tool-use requests from ToolACE, Hermes function calling v1, When2Call and xLAM irrelevance; the WiSE-FT idea of blending fine-tuned and base weights; BFCL v3, MMLU-Pro, Global-MMLU, IFEval and lm-eval's IFEval checkers for the checks outside the eval command; `intfloat/multilingual-e5-small` and `Babelscape/wikineural-multilingual-ner`; kremlin.ru transcripts, and texts from mid.ru, RT, TASS and public reports on Doppelganger, for evaluation only. The same entries are in `builds_on`.

## Limits

It recognises documented storylines and is not a fact-checker. The labels inherit the labeller's coverage and noise. Most posts are synthetic rewrites; a second rewriter family controls for the rewriter's style, not for real posters. It misses real operation texts: an earlier release was level with the base on Doppelganger texts, and this one matches it on the 18 that could be rebuilt after two local sets were lost. The BFCL `simple` score is not fully held out (129 tool-use requests share a function name with BFCL once separators are normalised); a control retrained without them scores 0.92. IFEval loose is 5 points below the base. The `why` field can misstate the source. The families cover pro-Kremlin narratives in English, Russian and Ukrainian.

No agent session logs are attached. They hold the restricted texts that the data release leaves out (RT, TASS and other paragraphs published only as pointers) and the names of private people, and removing those would mean rewriting the logs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hackingbutlegal, 2026-12-02
