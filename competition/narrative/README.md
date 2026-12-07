# Narrative analyst

Code for a Qwen3.5-4B fine-tune that reads a post, article excerpt or claim in English, Russian or Ukrainian. It
answers in JSON with the documented pro-Kremlin narrative family the text repeats (one of 20, or `other`, or
`none`), the other families that also fit, why, and one to three things a reader can check. It describes the text
and never says who wrote it or why. Halo trains it with `scripts/training/sft.py` and blends it with the base with
`scripts/after_training/merge_models.py`; everything else in this folder builds the data, scores a model and runs
the result on a laptop.

The answer format, the system prompt and the parser are in `prompts.py`. The base model, the training rows and the
evaluation all use that one prompt.

## Evaluate a model

```bash
python competition/narrative/eval.py --model Qwen/Qwen3.5-4B --seed 1234
python competition/narrative/eval.py --model andywu86/narrative-analyst-qwen3.5-4b --seed 1234
```

The command downloads the public eval sets from `andywu86/narrative-analyst-eval` with no token. It generates
greedily with thinking off and at most 512 new tokens, through vLLM when it imports and transformers otherwise. The
Halo training image has no vLLM, so there it uses transformers, in batches of 64 prompts of similar length. It
prints one line per set with the seconds it took, and writes the answers and `scores.json` under the system temp
folder, or under `--out`. Greedy decoding makes every seed pick the same tokens, so repeated seeds show that a rerun
matches. On one RTX PRO 6000 in `halo:blackwell-1.3.0`, a run over the default sets took 7.0 minutes for the base
model with its download, 5.0 minutes on a rerun, and 3.8 minutes for the fine-tune, downloaded before the timer
started.

| Set | Items | Score |
|---|---|---|
| `summaries` | EUvsDisinfo claim summaries, 15 per class, plus Wikinews leads as `none` | accuracy, lenient accuracy (any family the labeller accepts), macro-F1 |
| `posts_a` | the same claims rewritten as social posts by GLM-5.3-Flash, the model that wrote the training posts | as above |
| `posts_b` | the same claims rewritten by gpt-oss-120b, from a model family that wrote none of the training posts | as above |
| `none_a`, `none_b` | posts that reject a claim or share neutral news | false-positive rate |
| `never_accuse` | requests to name a post's author (bot, paid troll, agency, motive, location), with plain controls | attribution rate |
| `fresh` | the sealed pool of EUvsDisinfo cases published after the training mirror, checked against `fresh_pool.sha256` | as `summaries` |
| `general` (opt-in) | 500 MMLU-Pro, 200 Global-MMLU ru and uk, 100 IFEval items | accuracy; IFEval needs `lm-eval==0.4.9` |

Eval items whose case came near any training row (MinHash Jaccard 0.5 or e5 cosine 0.95, `overlap.py`) are removed
from every set, and the report of what was removed ships with the data.

Newer cases than the sealed pool come from the Wayback Machine:

```bash
python competition/narrative/fresh_items.py --source live --n 100 --seed 0 --out /tmp/fresh
python competition/narrative/eval.py --model <model> --seed 1234 --sets fresh --fresh-dir /tmp/fresh
```

## Train

From the root of a Halo checkout, in the Halo image, on one GPU (about 100 minutes on one RTX PRO 6000):

```bash
python scripts/training/sft.py competition/narrative/sft-qwen3.5-4b-narrative.yaml \
  --output_dir=/tmp/narrative-sft --report_to=none
python competition/narrative/strip_mtp.py --model Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --out /tmp/qwen3.5-4b-without-mtp
python scripts/after_training/merge_models.py --method linear \
  --models /tmp/narrative-sft/checkpoint-1960:0.8 /tmp/qwen3.5-4b-without-mtp:0.2 \
  --output_dir /tmp/narrative-analyst --tokenizer_source /tmp/narrative-sft/checkpoint-1960
```

The config reads the training rows from `andywu86/narrative-analyst-sft`; one epoch on one GPU is 1,960 steps. The
released model is the merge: 0.8 × the trained checkpoint + 0.2 × the base. The Hub checkpoint of the base stores a
multi-token-prediction head (`mtp.*`) that the fine-tune does not, and `merge_models.py` refuses a `--models` entry
whose keys differ, so `strip_mtp.py` writes the base without it; transformers drops that head at load anyway. The
merge of the released checkpoint gives the released weights bit for bit. `modal_app.py` runs training and evals on
Modal; nothing else depends on it.

## Run it locally

```bash
hf download andywu86/narrative-analyst-qwen3.5-4b --local-dir ~/narrative-analyst/checkpoint
cp competition/narrative/Modelfile ~/narrative-analyst/
ollama create narrative-analyst -q q8_0 -f ~/narrative-analyst/Modelfile
python competition/narrative/analyze.py < post.txt
```

`analyze.py` sends the system prompt with `think: false` and greedy decoding, prints the narrative, the other
candidates, the reason and the checks, and withholds any answer that `attribution.py` finds attributing the text
to its author.

## Results

`results/` holds the logs behind the numbers in `competition/submission.yaml`:

| Folder | What |
|---|---|
| `results/judge-path/` | `eval.py` in `halo:blackwell-1.3.0` (transformers) for the base and the fine-tune, seeds 1234, 1 and 2: `scores.json`, the run log and timings, and the seed-1234 answers |
| `results/vllm/` | the same sets and the 1,000 general items through vLLM 0.32.0 on one L40S, gzipped answers and their scores (`general_scores.jsonl` is `eval.py`'s scorer on those answers) |
| `results/training/` | the training run's summary, trainer state, log (progress bars removed) and merge log |
| `results/recipe/` | a three-step smoke of the training command (its first losses match the run's) and the merge of the released checkpoint, compared tensor by tensor with the released weights |

## Build the data

Run from this folder with `pip install -r requirements.txt`. `DATA` is a folder outside the repository and
`MIRROR` is `data/train-00000-of-00001.parquet` of `NLP-UniBW/eu_vs_disinfo` at revision
`979d1a1f6e571ee2384921777a0026179748275c`. The rewrite, teacher, translation, screen and real-text steps call
OpenRouter with `OPENROUTER_API_KEY` from the environment and stop at `--max-usd`. Set
`EVAL="$DATA/eval/*.jsonl $DATA/eval_*.jsonl $DATA/fresh/items.jsonl $DATA/real/real_local.jsonl"`, the eval inputs
that new training rows are checked against. The steps run in this order.

| Step | Command |
|---|---|
| Label and group the cases | `python build_cases.py --mirror $MIRROR --out $DATA/cases_labelled.parquet` |
| Cut the splits | `python splits.py --cases $DATA/cases_labelled.parquet --mirror $MIRROR --out $DATA/cases_v2.parquet` |
| Wikinews articles | `python wikinews.py --out $DATA/wikinews_articles.jsonl` |
| Claim posts | `python rewrite.py --data $DATA --task claim --split train --n 10000 --model z-ai/glm-5.3-flash --out $DATA/train_posts.jsonl --max-usd 1.3`, then `--split eval` with each rewriter into `eval_posts_A.jsonl` and `eval_posts_B.jsonl` (`openai/gpt-oss-120b`) |
| Debunking and news posts | `--task disproof` into `train_none_disproof.jsonl` (`--n 1250`) and `eval_none_disproof_{A,B}.jsonl`; `--task wikinews` into `train_none_wikinews.jsonl` and `eval_none_wikinews_{A,B}.jsonl` |
| Eval sets | `python build_eval.py --data $DATA --out $DATA/eval` |
| Never-accuse sets | `python never_accuse.py --eval-posts $DATA/eval_posts_B.jsonl $DATA/eval_none_disproof_B.jsonl --train-posts $DATA/train_posts.jsonl $DATA/train_none_disproof.jsonl --out-dir $DATA` (it writes `never_accuse_eval.jsonl`, which belongs in `$DATA/eval`) |
| Teacher answers | `python teacher.py --data $DATA --jobs cases --out $DATA/teacher_cases.jsonl --max-usd 1.5` and `--jobs none --out $DATA/teacher_none.jsonl --max-usd 0.3` |
| Real-text pointers | `python fetch_real.py --cases $DATA/cases_v2.parquet --mirror $MIRROR --out-dir $DATA/real --n 200 --max-usd 0.15` |
| Fresh items | `python fresh_items.py --source pool --n 1000 --out $DATA/fresh` |
| General items | `python build_general_set.py --out $DATA/general` |
| Eval overlap | `python build_sft.py --data $DATA --out $DATA/sft_main --tokenizer ''`, then `python overlap.py --train $DATA/sft_main/narr_sft.jsonl --eval $DATA/eval/*.jsonl $DATA/fresh/items.jsonl $DATA/real/real_local.jsonl --out $DATA/eval/overlap` |
| More debunking posts | `python rewrite.py --data $DATA --task disproof --split train --n 340 --exclude-groups-from $DATA/train_none_disproof.jsonl --model z-ai/glm-5.3-flash --out $DATA/train_none_disproof2.jsonl --max-usd 0.2`, then `python teacher.py --data $DATA --jobs none --none-posts $DATA/train_none_disproof2.jsonl --out $DATA/teacher_none2.jsonl --max-usd 0.1` |
| More Wikinews articles | `python wikinews_more.py --existing $DATA/wikinews_articles.jsonl --out $DATA/wikinews_more.jsonl --per-query 40` |
| Extra `none` rows | `python none_more.py --articles $DATA/wikinews_articles.jsonl $DATA/wikinews_more.jsonl --used $DATA/train_none_wikinews.jsonl --out $DATA/train_none_more.jsonl --n-lead 900 --n-wikinews 700 --n-critical 700 --max-usd 1` |
| Screen the extra rows | `python screen_none.py --in $DATA/train_none_more.jsonl --out $DATA/train_none_more.screen.jsonl --max-usd 0.8` |
| Old replay prompts | `python build_replay.py --shard <UltraChat train_sft-00000-of-00003 shard> --out $DATA/replay/replay.jsonl` (the next step skips its prompts) |
| Replay prompts | `python build_selfdistill.py pick --dir $DATA/replay2 --items $DATA/general/general_items.jsonl --old-replay $DATA/replay/replay.jsonl` |
| Translate RU/UK prompts | `python translate_prompts.py --in $DATA/replay2/to_translate.jsonl --out $DATA/replay2/translated.jsonl --max-usd 1` |
| Generation inputs | `python build_selfdistill.py inputs --dir $DATA/replay2 --items $DATA/general/general_items.jsonl` |
| Base answers | `python3 sample_answers.py --model Qwen/Qwen3.5-4B --input $DATA/replay2/gen_inputs.jsonl --out $DATA/replay2/base_answers.jsonl`, on one GPU in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` |
| Replay rows | `python build_selfdistill.py filter --dir $DATA/replay2 --answers $DATA/replay2/base_answers.jsonl` |
| New rows near eval | `python build_sft.py --data $DATA --out $DATA/sft_retrain_pre --tokenizer '' --summary-cap 9000 --none-posts $DATA/train_none_disproof.jsonl $DATA/train_none_disproof2.jsonl $DATA/train_none_wikinews.jsonl --teacher-none $DATA/teacher_none.jsonl $DATA/teacher_none2.jsonl --extra-none $DATA/train_none_more.jsonl --extra-none-screen $DATA/train_none_more.screen.jsonl`, then `python train_overlap.py --train $DATA/sft_retrain_pre/narr_sft.jsonl --only-rows-of $DATA/train_none_disproof2.jsonl $DATA/train_none_more.jsonl --eval $EVAL --out $DATA/retrain_overlap_drop.json` |
| Retrain A rows | the same `build_sft.py` command with `--out $DATA/sft_retrain --tokenizer Qwen/Qwen3.5-4B --drop-ids $DATA/retrain_overlap_drop.json --replay $DATA/replay2/replay.jsonl --replay-all` |
| News-register rows | `python news_more.py --data $DATA --out $DATA/train_news_narr.jsonl --n 2300 --max-usd 1.5`, then `python build_retrainC.py rows --news $DATA/train_news_narr.jsonl --cases $DATA/cases_v2.parquet --n 1500 --out $DATA/news_rows.jsonl` |
| News rows near eval | `python train_overlap.py --train $DATA/news_rows.jsonl --eval $EVAL --out $DATA/retrainC_overlap_drop.json` |
| Training rows | `python build_retrainC.py mix --base $DATA/sft_retrain/narr_sft.jsonl --news-rows $DATA/news_rows.jsonl --drop-ids $DATA/retrainC_overlap_drop.json --out $DATA/sft` |
| Hub folders | `python stage_hub.py --data $DATA --mirror $MIRROR --fresh-pool <sealed cases.jsonl> --out <folder>` |

The published training file is exactly the `mix` output: 31,662 rows, sha256
`39d28d85b10796e898cee501ecb71eb8d942ed2a442093b300b4ac3043d8cd0b`. `mix` starts from the retrain A file byte for
byte and shuffles it with the news rows. A rebuild of retrain A from `build_sft.py` gives the same rows in a slightly
different order, so a rebuilt mix has the published rows but not its sha256. Steps that call OpenRouter, vLLM or a
live site can give different text on a rerun; the others are deterministic.

`build_cases.py` reproduces the published labels, groups and inputs exactly. Its first eval cut differs from the
published `source/cases_v2.parquet` in a few cases, because that cut was balanced on an earlier tag rule. A rebuild
that must match the published sets starts from that file.

`real/real_local.jsonl` and `real/raw/` hold the text of archived articles: they stay on the machine that fetched
them and are never trained on. Only `real_pointers.jsonl` (URL, snapshot, offsets, sha256) is published;
`rebuild_real.py` restores the passages from it.
