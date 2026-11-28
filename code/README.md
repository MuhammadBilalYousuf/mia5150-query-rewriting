# MIA5150 Group 15 experiment starter

This implements the core study from the submitted proposal: three retrieval queries (latest question, retained history, frozen LLM rewrite) crossed with two answer-generator contexts (without/with retained history).

## Start here

1. Read `STATUS.md`. The CPU baseline has run; real LLM generation has not run in this environment.
2. Read `DEV_REVIEW.md` and inspect the question, history and evidence yourself.
3. Open `Bilal_Development_Trial.ipynb` in Google Colab. Select **Runtime > Change runtime type > a GPU**, then run the cells in order.
4. The notebook is self-contained: it writes the exact script/configuration and downloads the official dataset. You do not need a paid API key.
5. Start with the 10-question **training** sample. Save/download all results before ending the Colab session.

The included notebook is code-ready, not GPU-verified. Dependency installation, CUDA loading, quantization and real model output must still be tested on your GPU. Fix failures on training data before held-out work. Keep model/rewrite decisions independent of held-out performance.

## What has actually run

- Dataset download and archive validation, 488 documents and 13,421 unique sections.
- Fresh latest-turn BM25 on 50 training dialogues: Recall@5 **0.280**, Hit@5 **0.280 (14/50)**, MRR@10 **0.201857**, nDCG@5 **0.212062**.
- A separate 10-question training sample with `respond_solution` targets prepared for development.
- Ten CPU tests, including reference mappings, metric edge cases, exclusion of gold fields from prompts, paired passages, resume and blinded rating export. A synthetic model stub tests control flow only. Stub outputs are never packaged as experiment results.

**Do not overwrite the proposal's original 0.270/0.280/0.154 scores with these numbers.** The earlier source code and sampled IDs are not available in this workspace. This is a new explicitly documented implementation/sample, even though the corpus, seed and nominal sample size are the same. Its target-act counts differ from the earlier pilot. Matching seed alone does not establish an identical sample. If you want an exact reproduction, supply the original code and predictions and compare the 50 dialogue/turn IDs and rankings. The original document and training JSON hashes match the hashes recorded earlier in the conversation; this does not establish identical sampling or scoring code.

AI-assisted execution is not personal human review by Bilal or his teammates. Read the source and examples and run it yourself before claiming that review is complete.

## Files

- `experiment.py`: standard-library CPU tools; lazily imports GPU libraries only for generation.
- `config.json`: prompts, limits, BM25 settings, seed and pinned model commit.
- `requirements-gpu.txt`: dependency ranges for the GPU session; actual installed versions are saved in each run manifest.
- `test_experiment.py`: meaningful CPU integrity/control-flow checks.
- `results/fresh_baseline.json`: actual executed CPU baseline, sample, rankings, metrics and hashes.
- `results/dev10_sample.json`: fixed development questions with evaluation-only references.
- `DEV_REVIEW.md`: readable development examples with original history and evidence.
- `Bilal_Development_Trial.ipynb`: self-contained Colab notebook.

## Run on your own computer

From this folder:

```bash
python experiment.py doctor
python experiment.py download
python -m unittest -v test_experiment
python experiment.py baseline --out results/my_baseline.json
```

The CPU steps need Python 3.10+ and no third-party packages. They read the original JSON files directly from the ZIP, preserving their original hashes. The raw data is downloaded from the official project and is not bundled in the deliverable.

## Run the development model trial

In a CUDA GPU environment:

```bash
python -m pip install -r requirements-gpu.txt
python experiment.py doctor
python experiment.py run --sample results/dev10_sample.json --out results/dev10_run
python experiment.py summarize --sample results/dev10_sample.json --run results/dev10_run
python -m pip freeze > results/dev10_run/pip-freeze.txt
```

For the prepared solution-only development sample, expect 10 rewrites and 10 × 6 = **60 answers**, if the run completes. These are training/development outputs, not held-out findings. Quantized greedy inference is used with batch size one. The runner records per-call synchronized runtime, input/output token counts and peak allocated/reserved memory, plus model-loading time and GPU hardware. Record entire session GPU time separately: idle and loading time also consume your allocation.

Review `results/dev10_run/retrieval_summary.json` and the individual `q*.json` files. Check whether rewrites preserve intent; whether paired answers use identical passages; whether abstentions are appropriate; and whether the longest inputs fit in memory. Record context-dependence/topic-change annotations before inspecting corresponding held-out model outputs. Fix prompts only on training data.

The history cap uses the model tokenizer, removes whole oldest turns, and includes role labels in the budget. All strategies use the same retained history. Latest questions are not truncated. Passages are capped to their first 300 model tokens after retrieval. The original question always goes to the answer generator. Gold answers and references never enter model prompts.

Checkpoint files are written after retrieval and each answer. Repeating an identical run resumes from saved outputs. A changed model revision, script, config or sample is rejected for that run directory. Use a new directory for a genuinely new configuration; preserve earlier results. Do not duplicate completed experiments just to find a favourable outcome.

If the 3B model is infeasible, the proposal allows a 1.5B fallback before freezing the study. Change BOTH fields in a separate config:

```json
{
  "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
  "model_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
}
```

Keep all other config fields; use a new output directory and document the change. If answer generation remains infeasible, adopt the retrieval-only backup with the team and document it in the check-in.

## Main study — only after the development checkpoint

Do not run this block while tuning the experiment. Review professor feedback, freeze the config, measure GPU time, agree the rating rubric, then prepare the held-out sample.

```bash
python experiment.py prepare --split validation --n 300 --out results/main_sample.json
python experiment.py run --sample results/main_sample.json --out results/main_run --retrieval-only
python experiment.py summarize --sample results/main_sample.json --run results/main_run
python experiment.py run --sample results/main_sample.json --out results/main_run --answers-only
python experiment.py summarize --sample results/main_sample.json --run results/main_run
python experiment.py export-ratings --sample results/main_sample.json --run results/main_run --out results/main_ratings
```

The preparation step fixes the 50 solution-response answer questions (seed 5151) and 30 human-evaluation questions (seed 5152) before any outputs are viewed. It uses one eligible query per dialogue, checks train/validation dialogue IDs for overlap, and searches the full corpus. Documents are shared across splits; this is not document holdout. If fewer eligible questions are available, actual counts are recorded; do not describe fewer outputs as the full intended experiment.

Give Divyashilpa and Vinothini `review_items.json` and their separate blank rating CSVs. Keep `PRIVATE_condition_key.json` private until they finish independent ratings. Output order is randomized and method labels are hidden; lexical clues in answers can still reveal a condition, a limitation of blinding. The review JSON includes the original question/full prior conversation, reference answer, gold evidence, supplied passages and answer. It does not contain strategy labels.

Correctness: 0 = wrong or fails to answer, 1 = partly correct/incomplete, 2 = correct and sufficiently complete. Faithfulness: 1 = all substantive factual claims are supported by supplied passages; otherwise 0. An abstention can be faithful yet score 0 on correctness for an answerable question. Clarify edge cases on training examples first. Unsupported source-currentness claims should not be added; this is evaluation against the historical dataset.

After collecting both completed CSVs:

```bash
python experiment.py analyze-ratings --ratings results/main_ratings
```

The analysis uses the mean of the two independent ratings per answer (not invented adjudicated labels), quadratic-weighted correctness kappa, ordinary faithfulness kappa, and dialogue-level paired bootstrap intervals. Undefined kappa for degenerate constant ratings is reported as null. The main answer comparison is:

`(rewrite − latest correctness without history) − (rewrite − latest correctness with history)`.

Positive estimates support a smaller rewriting benefit with history; uncertainty may remain large. Retrieval summaries include rewrite-minus-latest and rewrite-minus-concatenated-history differences. Any later adjudication must be stored separately and identified in the report.

## Reproducibility and budget

Before a full run, estimate measured rewrite seconds × 300 + measured answer seconds × 300, then allow for loading, development, failures and session time. Stay within the proposal's 18-hour plan and course's approximately 20 GPU-hour limit. The runner does not enforce a global cross-session quota; maintain a session log. No paid API is used.

Preserve the sample manifest, run manifest, config, exact model commit, script version, dependency freeze, all query/answer outputs and human ratings. Cite reused software, model and data. Keep private rating keys out of the reviewers' folders until ratings are complete. Record individual contributions and AI assistance for the final report appendix.

## Sources

- Feng et al. (2021), MultiDoc2Dial: https://aclanthology.org/2021.emnlp-main.498/
- Official dataset: https://doc2dial.github.io/multidoc2dial/
- Model card and usage: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
- Quantization usage: https://huggingface.co/docs/transformers/quantization/bitsandbytes

Your team must inspect and understand the implementation. No GPU outcome, rewriting improvement, answer-quality result or personal team review is claimed by this starter package.
