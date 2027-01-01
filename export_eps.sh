#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/article"
for i in {1..13}; do
    pdftops -eps -level3 "Fig$i.pdf" "Fig$i.eps"
done
