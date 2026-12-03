# MIA 5150 Group 15 — Reproducing the final report

We compared three ways of forming a retrieval query: the latest question, concatenated conversation history, and an LLM rewrite. The main experiment used 50 MultiDoc2Dial training-split dialogues. The folder name 'dev10_run' is historical; it contains the full 50-question development run. A separate 300-dialogue validation experiment tested retrieval baselines only, without rewriting or answer generation.

## Reproduce the main tables (CPU)

From the repository root, run this with Python 3.10 or later:

    python code/reproduce_report.py

This prints the BM25 results and paired retrieval contrasts (Table 1), average human scores by experimental condition (Table 2), paired correctness contrasts (Table 3), reviewer agreement, and the faithfulness comparisons from the discussion. No GPU, package installation, or dataset download is needed for this check. The script recalculates retrieval metrics from saved rankings and gold section IDs.

Human results use per-output means of the two independent ratings and pooled reviewer agreement counts in 'results/pooled_report_ratings.json'. These are derived from the completed ratings. This file adds no rating IDs, individual rating records, or reviewer notes. The original condition key is not required for the script.

## Rerun the development experiment

The full dataset is not bundled. The download command fetches MultiDoc2Dial v1.0 from the official project (https://doc2dial.github.io/multidoc2dial/). A CUDA GPU is required for generation.

    python code/report_experiment.py download
    python -m pip install -r code/requirements-gpu.txt
    python code/report_experiment.py run --config code/config.json --sample results/dev10_sample.json --out results/reproduced_run
    python code/report_experiment.py summarize --sample results/dev10_sample.json --run results/reproduced_run

'code/report_experiment.py' is the exact script recorded in the run manifest; 'code/experiment.py' is the earlier handoff version. The rerun uses a separate output folder. Human scores refer to the original saved answers; rate newly generated answers separately if they differ.

## Secondary dense retrieval check

The saved secondary comparison is in 'results/dense_eval.json'. To rerun it, install NumPy and Sentence Transformers, then run:

    python -m pip install numpy sentence-transformers
    python code/dense_eval.py --dev-sample results/dev10_sample.json --dev-run results/dev10_run --heldout 300 --model BAAI/bge-small-en-v1.5 --out results/dense_recomputed.json

The dense encoder revision was not pinned, so versions may affect ranking reproduction. Run without previously cached embeddings if you cannot verify how they were generated.

## Seeds and runtime

The dialogue sample and bootstrap analyses use seed 5150. The saved answer and human-evaluation selection fields use 5151 and 5152; all 50 development questions were used for both. The main bootstrap uses 2,000 paired resamples and the secondary dense analysis uses 10,000. The frozen Qwen2.5-3B-Instruct checkpoint revision is in 'code/config.json'. The saved manifest and 'pip-freeze.txt' record the original run environment.
