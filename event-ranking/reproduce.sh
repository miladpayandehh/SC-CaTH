#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mkdir -p results
python check_null.py > results/null.txt
python build.py > results/partitions.txt
python run.py email-Enron email-Eu congress-bills
python neural.py
python probes.py
python run.py block closure uniform
python verify.py > results/reconstruction.txt
python analysis.py > results/audit.txt
python report.py
python export.py
python sensitivity.py
