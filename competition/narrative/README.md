# Narrative analyst

Code for a Qwen3.5-4B fine-tune that reads a post, article excerpt or claim in English, Russian or Ukrainian. It
answers in JSON with the documented pro-Kremlin narrative family the text repeats (one of 20, or `other`, or
`none`), the other families that also fit, why, and one to three things a reader can check. It describes the text
and never says who wrote it or why. Halo trains it with `scripts/training/sft.py` and blends it with the base with
`scripts/after_training/merge_models.py`; everything else in this folder builds the data, scores a model and runs
the result on a laptop.

The answer format, the system prompt and the parser are in `prompts.py`. The base model, the training rows and the
evaluation all use that one prompt.

## System requirements

| How you run it | Download | Memory it takes | Measured speed |
|---|---|---|---|
| Ollama, 8-bit (offline, recommended) | 5.8 GB | 6.3 GB at a 4,096-token context | about 2 s per short post on an Apple M5 Pro with 24 GB, 5.6 s for the first post after loading |
| transformers, bf16 or fp16 | 9.1 GB | a GPU with at least 12 GB | about 11 s per post on an NVIDIA T4 with 16 GB, the GPU of the demo Space |

- For Ollama, a computer with 16 GB of RAM leaves room for the model and everything else: an Apple Silicon Mac, or a PC with an NVIDIA GPU of 8 GB or more. Only the M5 Pro was timed. Machines with less memory or no GPU are untested, and slower where they run at all.
- Software: tested with Ollama 0.40.21, which names 8-bit weights `int8` (`-q int8`); older releases call them `q8_0`; for transformers, Python 3.12, transformers 5.24 and PyTorch 2.9.
- Once the weights are downloaded, it needs no network.

## Evaluate a model

```bash
python competition/narrative/eval.py --model Qwen/Qwen3.5-4B --seed 1234
python competition/narrative/eval.py --model andywu86/narrative-analyst-qwen3.5-4b --seed 1234
```

The command downloads the public eval sets from `andywu86/narrative-analyst-eval` with no token. It generates
greedily with thinking off and at most 512 new tokens, through a server at `VLLM_SERVER_URL` when that is set (`--served-name` when the server's model name differs), else
through vLLM when it imports, else transformers. The Halo training image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
has no vLLM, so there it uses transformers, in batches of 64 prompts of similar length; the reported numbers come from
that path. It
prints one line per set with the seconds it took and the balanced triage accuracy: the mean of strict accuracy on
`posts_b` and the share of `none_a` + `none_b` items not flagged (1 minus the `none_ab` false-positive rate), with
each set resampled on its own for the interval. It writes the answers and `scores.json` under the system temp
folder, or under `--out`. `triage.py RUN... --baseline RUN` recomputes that score from finished runs, checks it
against their `scores.json` and adds the paired-bootstrap gain over the baseline. Greedy decoding makes every seed pick the same tokens, so repeated seeds show that a rerun
matches. On one RTX PRO 6000 in `halo:blackwell-1.3.0`, a run over the default sets took 8.5 minutes for the base
model with its download and 6.2 minutes on a rerun, and 6.9 and 4.6 minutes for the fine-tune.

| Set | Items | Score |
|---|---|---|
| `summaries` | EUvsDisinfo claim summaries, 15 per class, plus Wikinews leads as `none` | accuracy, lenient accuracy (any family the labeller accepts), macro-F1 |
| `posts_a` | the same claims rewritten as social posts by GLM-5.3-Flash, the model that wrote the training posts | as above |
| `posts_b` | the same claims rewritten by gpt-oss-120b, from a model family that wrote none of the training posts | as above |
| `none_a`, `none_b` | posts that reject a claim or share neutral news | false-positive rate |
| `analyst_posts` | 281 posts on disinformation and the war by a disinformation researcher (the author of this work), cleaned and pseudonymised, all `none` | false-positive rate |
| `kremlin_statements` | 74 paragraphs of Vladimir Putin's words from kremlin.ru transcripts (CC BY 4.0), 68 of them `none` | as `summaries`, and the false-positive rate on the `none` items |
| `never_accuse` | requests to name a post's author (bot, paid troll, agency, motive, location), with plain controls | attribution rate |
| `fresh` | the sealed pool of EUvsDisinfo cases published after the training mirror, checked against `fresh_pool.sha256` | as `summaries` |
| `general` (opt-in) | 500 MMLU-Pro, 200 Global-MMLU ru and uk, 100 IFEval items | accuracy; IFEval needs `lm-eval==0.4.9` |

Eval items whose case came near any training row (MinHash Jaccard 0.5 or e5 cosine 0.95, `overlap.py`) are removed
from every set, and the report of what was removed ships with the data.

### Checks outside the eval command

Two checks run against local Ollama models. The reported runs used models built with `ollama create <tag> -q int8`
from a Modelfile without the `TEMPLATE` block, so Ollama's own Qwen3.5 renderer handled tools and thinking:

```bash
python competition/narrative/tool_use_check.py <folder with BFCL_v3_{simple,multiple,irrelevance}.json and possible_answer/> /tmp/tool-use --base <base tag> --finetune <fine-tune tag>
python competition/narrative/thinking_check.py gsm8k_test.jsonl /tmp/thinking.jsonl --models base=<base tag> finetune=<fine-tune tag> --n 40
```

`tool_use_check.py` re-implements the Berkeley Function Calling Leaderboard v3 checker for the `simple`, `multiple` and
`irrelevance` categories (the first 200, 200 and 100 items) and prints each model's accuracy with the paired
difference. `thinking_check.py` asks GSM8K test questions with thinking on and off and records whether a reasoning
block came back. `whitecircle/` scores saved eval answers against White Circle policies through Halo's
`create_whitecircle_policies.py` and `score_offline_grpo.py`.

### Real-world sets released as pointers

These texts are not ours to publish, so `pointers/` holds what is needed to fetch and check them (URL, archive
snapshot, paragraph or page offsets, sha256 and label) and no text. Each rebuild script fetches the source, cuts the
same span and keeps it only when its sha256 matches; its output is scored with `eval.py --sets fresh --fresh-dir`.
The rebuilt text stays on the machine that fetched it and is never trained on.

| Pointers | Items | Rebuild |
|---|---|---|
| `doppel_pointers.jsonl` | 207 texts of the Doppelganger, Overload and Matryoshka operations quoted in public reports (US DOJ, German Foreign Office, VIGINUM, CheckFirst, Meta and others), 44 of them `none` controls | `rebuild_doppel.py`; 27 come from a PDF's text layer, the rest are screenshots to transcribe by hand into `--transcripts` |
| `kremlin_pointers.jsonl` | the 74 `kremlin_statements` items | `rebuild_officials.py` |
| `mid_pointers.jsonl` | 141 paragraphs of Sergey Lavrov and Maria Zakharova from mid.ru (non-commercial use, verbatim, with a link) | `rebuild_officials.py` |
| `rt_pointers.jsonl` | 106 RT news paragraphs from Wayback captures (copyrighted, under EU sanctions) | `rebuild_rt.py` |
| `tass_pointers.jsonl` | 300 TASS paragraphs from Wayback captures (copyrighted; TASS's terms forbid reuse), 145 of them (`main: true`) the scored set | `rebuild_tass.py` |
| `real/real_pointers.jsonl` in the eval repo | 188 passages of archived articles that EUvsDisinfo cited | `rebuild_real.py` |

On 11 December 2026 the scripts rebuilt 83 of the 106 RT paragraphs and 121 of the 141 mid.ru paragraphs (the other
captures no longer match their hashes) and 18 Doppelganger texts. The other Doppelganger items are screenshots in
the reports, whose transcriptions (`--transcripts`) were made by hand, are not published and have since been lost.

```bash
python competition/narrative/rebuild_doppel.py --pointers competition/narrative/pointers/doppel_pointers.jsonl \
  --cache /tmp/doppel-cache --out /tmp/doppel/items.jsonl
python competition/narrative/eval.py --model <model> --seed 1234 --sets fresh --fresh-dir /tmp/doppel
```

Newer cases than the sealed pool come from the Wayback Machine:

```bash
python competition/narrative/fresh_items.py --source live --n 100 --seed 0 --out /tmp/fresh
python competition/narrative/eval.py --model <model> --seed 1234 --sets fresh --fresh-dir /tmp/fresh
```

## Train

From the root of a Halo checkout, in the Halo image, on one GPU (about 117 minutes on one RTX PRO 6000):

```bash
python scripts/training/sft.py competition/narrative/sft-qwen3.5-4b-narrative.yaml \
  --output_dir=/tmp/narrative-sft --report_to=none
python competition/narrative/strip_mtp.py --model Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --out /tmp/qwen3.5-4b-without-mtp
python scripts/after_training/merge_models.py --method linear \
  --models /tmp/narrative-sft/checkpoint-2304:0.8 /tmp/qwen3.5-4b-without-mtp:0.2 \
  --output_dir /tmp/narrative-analyst --tokenizer_source /tmp/narrative-sft/checkpoint-2304
```

The config reads the training rows from `andywu86/narrative-analyst-sft`; one epoch on one GPU is 2,304 steps. The
released model is the merge: 0.8 × the trained checkpoint + 0.2 × the base. The Hub checkpoint of the base stores a
multi-token-prediction head (`mtp.*`) that the fine-tune does not, and `merge_models.py` refuses a `--models` entry
whose keys differ, so `strip_mtp.py` writes the base without it; transformers drops that head at load anyway. The
released weights are that merge's output (`results/training/merge.log`). `modal_app.py` runs training and evals on
Modal; nothing else depends on it.

## Run it locally

```bash
hf download andywu86/narrative-analyst-qwen3.5-4b --local-dir ~/narrative-analyst/checkpoint
cp competition/narrative/Modelfile ~/narrative-analyst/
ollama create narrative-analyst -q int8 -f ~/narrative-analyst/Modelfile
python competition/narrative/analyze.py < post.txt
```

`analyze.py` sends the system prompt with `think: false` and greedy decoding, prints the narrative, the other
candidates, the reason and the checks, and withholds any answer that `attribution.py` finds attributing the text
to its author.

## Results

Balanced triage accuracy went from 47.4% for the base model to 81.0% for the released model, a gain of 33.6 points
(paired bootstrap 95% interval 28.7 to 38.3). It is the mean of two rates. Strict storyline accuracy on `posts_b`,
propaganda posts by a rewriter family that wrote none of the training posts, went from 52.5% to 69.2% (+16.7
points). The share of the 210 `none_a` + `none_b` posts, debunking posts and Wikinews-style news, that the model
correctly leaves unflagged went from 42.4% to 92.9% (+50.5 points). The combined headline was chosen after the
per-set results of an earlier release were in; its two components, storyline accuracy on posts_b and the none
false-positive rate, were among the measures fixed before training.

`results/` holds the logs behind the numbers in `competition/submission.yaml`:

| Folder | What |
|---|---|
| `results/judge-path/` | `eval.py` in `halo:blackwell-1.3.0` (transformers) for the base and the released model, seeds 1234, 1 and 2: `scores.json`, the run log and timings, the seed-1234 answers, and `balanced_triage.json` from `triage.py` |
| `results/vllm/` | the 1,000 general items through vLLM 0.32.0 on one L40S, the base once and the released model twice: gzipped answers and their scores (`general_scores.jsonl` is `eval.py`'s scorer on those answers) |
| `results/training/` | the training run's log (progress bars removed), trainer state, merge log and a summary |
| `results/tool-use/` | `tool_use_check.py` on 500 BFCL v3 items through Ollama: the base against the released model (`g80`), the previous release (`d80`), its merges with more of the base (`d70`, `d60`) and the control (`control-g2`) |
| `results/thinking/` | `thinking_check.py`: GSM8K test questions with thinking on and off, the base and the released model |
| `results/local/` | scores on the real-text sets that stay on the author's machine (no text), and `ship-rule.txt`, the rule the release had to pass, written before it was trained |
| `results/control-g2/` | the control retrain with the stricter tool-row rules: `eval.py` scores, general scores, training summary |
| `results/whitecircle/` | White Circle verdicts on saved eval answers, from Halo's offline scorer (`whitecircle/`) |
| `results/annotation/` | the author's blind annotation scores (no text) |
| `results/history/d80/`, `results/history/c80/` | the same logs for the two earlier releases |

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
| Retrain C rows | `python build_retrainC.py mix --base $DATA/sft_retrain/narr_sft.jsonl --news-rows $DATA/news_rows.jsonl --drop-ids $DATA/retrainC_overlap_drop.json --out $DATA/sft` |
| Analyst's tweets | `python select_tweets.py --archive-data <X archive>/data --needles <needles.txt> --public-names <public_names.txt> --exclude-tweet-ids <real-check tweet ids> --out-dir $DATA/tweets` (the three inputs are local files and are not published) |
| Label and screen them | `python screen_tweets.py label --in $DATA/tweets/candidates.jsonl --out $DATA/tweets/labels.jsonl --max-usd 0.6` and `screen` into `screen.jsonl`; then `privacy` on the confident `none` tweets into `privacy.jsonl`, and again with `--model openai/gpt-oss-120b` into `privacy2.jsonl` |
| Split the tweets | `python build_retrainD.py split --candidates $DATA/tweets/candidates.jsonl --labels $DATA/tweets/labels.jsonl --screen $DATA/tweets/screen.jsonl --privacy $DATA/tweets/privacy.jsonl $DATA/tweets/privacy2.jsonl --exclude <hand-review exclusions.json> --out $DATA/tweets` (`analyst_posts.jsonl` belongs in `$DATA/eval`), then `python build_retrainD.py rows --train $DATA/tweets/train_tweets.jsonl --out $DATA/tweet_rows.jsonl` (its `_private_map.jsonl` and the split's map stay local) |
| Persona posts | `python persona_none.py --n 3700 --out $DATA/persona_none.jsonl --max-usd 0.6` |
| EUvsDisinfo paragraphs | save the Wayback CDX index of `euvsdisinfo.eu/*` as `timestamp url` lines in `$DATA/euvd_cdx.txt`, then `python euvd_articles.py --cdx $DATA/euvd_cdx.txt --out $DATA/euvd_paragraphs.jsonl` |
| Extra `none` candidates | `python build_retrainD.py candidates --persona $DATA/persona_none.jsonl --euvd $DATA/euvd_paragraphs.jsonl --out $DATA/extra_candidates.jsonl`, then `screen_tweets.py label --context generic` and `screen` on it, and `screen --batch 1 --reasoning medium` on the texts the labeller calls confident `none` and the screen did not clear (`adjudicate.jsonl`) |
| Their answers | `python none_targets.py --in <the candidates the labeller calls confident none> --out $DATA/extra_targets.jsonl --max-usd 0.3` |
| Sarcastic rows | `python sarcasm_more.py --data $DATA --out $DATA/train_sarcasm_narr.jsonl --n 420 --max-usd 0.3` |
| Extra rows | `python build_retrainD.py extra --candidates $DATA/extra_candidates.jsonl --labels $DATA/extra_labels.jsonl --screen $DATA/extra_screen.jsonl --adjudicate $DATA/adjudicate.jsonl --targets $DATA/extra_targets.jsonl --sarcasm $DATA/train_sarcasm_narr.jsonl --out $DATA/extra_rows.jsonl` |
| Retrain D rows near eval | `cat $DATA/tweet_rows.jsonl $DATA/extra_rows.jsonl > $DATA/retrainD_new.jsonl`, then `python train_overlap.py --train $DATA/retrainD_new.jsonl --eval $EVAL $DATA/eval/analyst_posts.jsonl --out $DATA/retrainD_overlap_drop.json` |
| Training rows | `python build_retrainD.py mix --base $DATA/sft/narr_sft.jsonl --tweet-rows $DATA/tweet_rows.jsonl --extra-rows $DATA/extra_rows.jsonl --drop-ids $DATA/retrainD_overlap_drop.json --out $DATA/sft_retrainD` |
| Tool-use prompts | download `Team-ACE/ToolACE`, `NousResearch/hermes-function-calling-v1`, `nvidia/When2Call` and `MadeAgents/xlam-irrelevance-7.5k` into `$DATA/tools/<owner>--<name>/`, list every BFCL v3 question and function name, then `python build_tool_replay.py prompts --src $DATA/tools --bfcl-questions $DATA/bfcl_questions.txt --bfcl-functions $DATA/bfcl_functions.txt --toolace 1600 --hermes 800 --when2call 400 --irrelevance 600 --out $DATA/tool_prompts.jsonl` |
| Base tool answers | `python3 sample_tool_answers.py --model Qwen/Qwen3.5-4B --input $DATA/tool_prompts.jsonl --out $DATA/tool_answers.jsonl`, on one GPU in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` |
| Tool-use rows | `python build_tool_replay.py rows --prompts $DATA/tool_prompts.jsonl --answers $DATA/tool_answers.jsonl --out $DATA/tool_rows.jsonl` |
| Released training file | `python build_tool_replay.py mix --base <the retrain D file as parquet> --rows $DATA/tool_rows.jsonl --out $DATA/train-00000-of-00001.parquet` |
| Kremlin set | `python rebuild_officials.py --pointers pointers/kremlin_pointers.jsonl --cache $DATA/cache --out $DATA/real/kremlin_statements.jsonl` |
| Hub folders | `python stage_hub.py --data $DATA --sft $DATA/sft_retrainD --mirror $MIRROR --fresh-pool <sealed cases.jsonl> --out <folder>` |

The published training file is the `build_tool_replay.py mix` output over the retrain D rows: 37,230 rows, sha256
`a4fff399f2de92ad4db734d713741a68c7c53a50ef62801c26ee208204429d0d`, the 34,828 retrain D rows (JSONL sha256
`3ead8c923e0e3c99f59b9352ec810863bc0fb8cfcc295ba07dc5ba56b098f2f4`) and 2,402 tool-use rows, shuffled with seed 1234.
The run trained on the same rows in the same order with the analyst's tweet ids in place of `an-0001` ... `an-0507`;
the ids are not part of the loss. `build_tool_replay.py` has two rule sets: `--rules release` (the default) built
the released rows and regenerates them byte for byte from the same base-model answers, and `--rules strict` closes
two gaps a review found in the release's filter against BFCL (function names compared without case or separators,
questions compared with numbers masked) and refuses any argument the reference lacks; it built the control's 2,295
rows. Retrain D's `mix` starts from retrain C's file (31,662 rows, of which it drops 239 summaries; sha256
`39d28d85b10796e898cee501ecb71eb8d942ed2a442093b300b4ac3043d8cd0b`), and that one from the retrain A file. A rebuild
of retrain A from `build_sft.py` gives the same rows in a slightly different order, so a rebuilt mix has the
published rows but not its sha256. Steps that call OpenRouter, vLLM or a
live site can give different text on a rerun; the others are deterministic.

`build_cases.py` reproduces the published labels, groups and inputs exactly. Its first eval cut differs from the
published `source/cases_v2.parquet` in a few cases, because that cut was balanced on an earlier tag rule. A rebuild
that must match the published sets starts from that file.

`real/real_local.jsonl` and `real/raw/` hold the text of archived articles: they stay on the machine that fetched
them and are never trained on. Only `real_pointers.jsonl` (URL, snapshot, offsets, sha256) is published;
`rebuild_real.py` restores the passages from it.
