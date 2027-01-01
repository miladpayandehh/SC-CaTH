#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p tables
for file in *.csv; do
    if [ ! -f "tables/$file" ]; then cp "$file" tables/; fi
done
python draw.py
python plot7.py
