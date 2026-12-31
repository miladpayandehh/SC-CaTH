#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source env.sh
mkdir -p tmp out tables xml
g++ -O3 -std=c++17 -shared -fPIC rank.cpp -o rank.so
if [ ! -e ACL.jsonl.gz ];then
 python get.py > get.log
 sha256sum -c xml.sha256
 python snapshot.py > snapshot.log
 python validate.py > validate.log
fi
for d in ACL EMNLP RFC;do
 python features.py "$d" > "$d.log"
 python neural.py "$d" > "$d.net"
 python thinning.py "$d" > "$d.thin"
done
python bench.py RFC ACL EMNLP >train.log
python common.py RFC ACL EMNLP >common.log
python simulate.py >synthetic.log
python audit.py >audit.log
python intervene.py >intervene.log
python latency.py
python analyse.py >analyse.log
python repeat.py
python draw.py
