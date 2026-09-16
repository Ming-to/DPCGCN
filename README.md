# DPC-GCN

This directory contains the implementation used for the node-classification experiments in the paper. It contains only the reported DPC-GCN and DPC-GCN-S variants and the training code needed to reproduce their main results.

## Contents

~~~text
dpcgcn/model.py                 DPC operator and the two model variants
medium_graph/main.py            training and validation-checkpoint selection
medium_graph/initialization.py  continuous medium-graph RNG stream
medium_graph/scripts/run.sh     13 medium-graph DPC-GCN configurations
medium_graph/scripts/run_s.sh    13 medium-graph DPC-GCN-S configurations
medium_graph/splits/            fixed medium-graph split files
large_graph/main.py             large-graph training and evaluation
large_graph/models.py           ogbn-products backbone
large_graph/scripts/run.sh      large-graph DPC-GCN configurations
large_graph/scripts/run_s.sh    large-graph DPC-GCN-S configurations
large_graph/splits/             fixed Pokec split file
~~~

Dataset caches are intentionally excluded from this source package because of their size. Place local caches under `medium_graph/data/` or `large_graph/data/` before training. The fixed split files are included separately and are used regardless of the cache contents.

## Environment

Install a PyTorch build compatible with the target CUDA device and matching PyTorch Geometric extension wheels. Then install the remaining packages:

~~~bash
python -m pip install -r requirements.txt
~~~

The verified environment used Python 3.10, PyTorch 2.10.0, PyTorch Geometric 2.7.0, torch-sparse 0.6.18 and OGB 1.3.6.

## Medium graphs

The medium benchmark contains Cora, CiteSeer, PubMed, Amazon-Computer, Amazon-Photo, Coauthor-CS, Coauthor-Physics, WikiCS, Amazon-Ratings, Minesweeper, Roman-Empire, Questions and Tolokers.

~~~bash
bash medium_graph/scripts/run.sh 0
bash medium_graph/scripts/run_s.sh 0
~~~

The script uses the fixed paper configurations. Planetoid datasets use the base-123 stream and the other datasets use the base-42 stream. The model is initialized once and reset between runs without reseeding. DPC-GCN-S applies the signed graph-energy flow after the optional residual and before normalization, activation and dropout.

## Large graphs

The large benchmark contains ogbn-arxiv, ogbn-products and Pokec.

~~~bash
bash large_graph/scripts/run.sh 0
bash large_graph/scripts/run_s.sh 0
~~~

The large runs use seeds 42, 43 and 44. ogbn-arxiv uses full-graph training, ogbn-products uses ten training partitions, and Pokec uses induced batches with full-graph evaluation.

## Evaluation

Training always uses the complete epoch budget in the corresponding script. For each run, the checkpoint with the highest validation metric is restored and its test score is recorded. Results are written under `results/<variant>/<dataset>/summary.json` and `runs.csv`; `variant` is `dpcgcn` or `dpcgcn-s`. The scripts use the package-local `data/` and `results/` directories; place dataset caches under `medium_graph/data/` or `large_graph/data/` before running.
