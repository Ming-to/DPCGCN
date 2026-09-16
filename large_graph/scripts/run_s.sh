#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
GPU=${1:-0}

python main.py --dataset ogbn-arxiv --device "$GPU" --runs 3 --sgef --hidden_channels 512 --local_layers 5 --dropout 0.50 --in_dropout 0.50 --epochs 2000 --lr 0.0005 --weight_decay 0.0005 --alpha0 0.25 --lambda0 0.5 --m_tau 0.25 --seed 42 --bn --res
python main.py --dataset ogbn-products --device "$GPU" --runs 3 --sgef --hidden_channels 256 --local_layers 5 --dropout 0.50 --in_dropout 0.0 --epochs 500 --lr 0.003 --weight_decay 0.0 --alpha0 0.25 --lambda0 0.0 --m_tau 2 --seed 42 --train_num_parts 10 --num_workers 5
python main.py --dataset pokec --device "$GPU" --runs 3 --sgef --hidden_channels 256 --local_layers 9 --dropout 0.20 --in_dropout 0.0 --epochs 2000 --lr 0.0005 --weight_decay 0.0 --alpha0 0.5 --lambda0 0.25 --m_tau 1 --seed 42 --batch_size 550000 --eval_step 50 --bn --res
