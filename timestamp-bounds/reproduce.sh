#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source env.sh
mkdir -p data results weights pred records
g++ -O3 -std=c++17 -shared -fPIC order.cpp -o order.so
python prepare.py > results/preparation.log
python projection.py > results/reconstructed.log
python falsify.py > results/fixtures.log
python trees.py > results/trees.log
python learn.py > results/learn.log
python evaluate.py > results/ranking.log
python verify.py
python summarize.py > results/audit.log
python limits.py
python multiscale.py > results/dual.log
python crosscheck.py > results/cross.log
mkdir -p display
cp results/reference.tex display/
python report.py
