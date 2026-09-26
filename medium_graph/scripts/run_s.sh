#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
GPU=${1:-0}

python main.py --dataset amazon-computer --device "$GPU" --runs 5 --sgef --hidden_channels 512 --local_layers 4 --dropout 0.40 --epochs 1000 --lr 0.001 --weight_decay 0.00005 --alpha0 0.8 --lambda0 0 --m_tau 1 --seed 42 --ln
python main.py --dataset amazon-photo --device "$GPU" --runs 5 --sgef --hidden_channels 128 --local_layers 5 --dropout 0.40 --epochs 1000 --lr 0.001 --weight_decay 0.00005 --alpha0 1.0 --lambda0 0 --m_tau 0.1 --seed 42 --ln --res
python main.py --dataset coauthor-cs --device "$GPU" --runs 5 --sgef --hidden_channels 512 --local_layers 1 --dropout 0.40 --epochs 1500 --lr 0.001 --weight_decay 0.0005 --alpha0 0.5 --lambda0 0 --m_tau 0.1 --seed 42 --ln --res
python main.py --dataset coauthor-physics --device "$GPU" --runs 5 --sgef --hidden_channels 64 --local_layers 2 --dropout 0.50 --epochs 1500 --lr 0.001 --weight_decay 0.0005 --alpha0 0.0 --lambda0 -0.5 --m_tau 1 --seed 42 --ln --res
python main.py --dataset wikics --device "$GPU" --runs 5 --sgef --hidden_channels 128 --local_layers 2 --dropout 0.70 --epochs 1000 --lr 0.001 --weight_decay 0.0 --alpha0 0.3 --lambda0 -0.5 --m_tau 0.25 --seed 42 --ln
python main.py --dataset cora --device "$GPU" --runs 5 --sgef --hidden_channels 1024 --local_layers 3 --dropout 0.40 --epochs 500 --lr 0.001 --weight_decay 0.0005 --alpha0 0.5 --lambda0 0.5 --m_tau 0.1 --seed 123
python main.py --dataset citeseer --device "$GPU" --runs 5 --sgef --hidden_channels 2048 --local_layers 2 --dropout 0.50 --epochs 500 --lr 0.001 --weight_decay 0.01 --alpha0 0.0 --lambda0 -0.25 --m_tau 0.25 --seed 123
python main.py --dataset pubmed --device "$GPU" --runs 5 --sgef --hidden_channels 256 --local_layers 2 --dropout 0.80 --epochs 500 --lr 0.005 --weight_decay 0.0005 --alpha0 0.1 --lambda0 -0.25 --m_tau 0.25 --seed 123
python main.py --dataset amazon-ratings --device "$GPU" --runs 5 --sgef --hidden_channels 512 --local_layers 3 --dropout 0.65 --epochs 2500 --lr 0.001 --weight_decay 0.0 --alpha0 1.0 --lambda0 -0.5 --m_tau 0.1 --seed 42 --bn --res
python main.py --dataset minesweeper --device "$GPU" --runs 5 --sgef --hidden_channels 64 --local_layers 14 --dropout 0.20 --epochs 2000 --lr 0.01 --weight_decay 0.0 --alpha0 1.0 --lambda0 0 --m_tau 0.5 --seed 42 --metric rocauc --bn --res
python main.py --dataset roman-empire --device "$GPU" --runs 5 --sgef --hidden_channels 256 --local_layers 9 --dropout 0.40 --epochs 2500 --lr 0.005 --weight_decay 0.0 --alpha0 0.0 --lambda0 0 --m_tau 1 --seed 42 --pre_linear --bn --res
python main.py --dataset questions --device "$GPU" --runs 5 --sgef --hidden_channels 512 --local_layers 13 --dropout 0.30 --epochs 1500 --lr 0.00003 --weight_decay 0.0 --alpha0 0.0 --lambda0 0 --m_tau 64 --seed 42 --metric rocauc --pre_linear --res
python main.py --dataset tolokers --device "$GPU" --runs 5 --sgef --hidden_channels 128 --local_layers 5 --dropout 0.50 --epochs 800 --lr 0.001 --weight_decay 0.0 --alpha0 0.0 --lambda0 -0.5 --m_tau 4 --seed 42 --metric rocauc --bn --res
