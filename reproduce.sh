#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source env.sh
mkdir -p tmp out tables xml
g++ -O3 -std=c++17 -shared -fPIC rank.cpp -o rank.so
if [[ ! -f ACL.jsonl.gz && ! -f EMNLP.jsonl.gz && ! -f RFC.jsonl.gz ]]; then
 python get.py > get.log
 sha256sum -c xml.sha256
 python snapshot.py > snapshot.log
 python validate.py > validate.log
else
 for d in ACL EMNLP RFC; do test -s "$d.jsonl.gz" || exit 1; done
 sha256sum -c snapshots.sha256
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
python verify_results.py
python balance.py
python check_math.py
python profile_cost.py
python draw.py
mkdir -p cache
if [[ ! -f NAACL.jsonl.gz || ! -f AMiner.jsonl.gz ]];then
 python external.py >external.log
 sha256sum -c external.sha256
fi
for d in NAACL AMiner;do
 test "$(gzip -dc "$d.jsonl.gz"|sha256sum|cut -d' ' -f1)" = "$(awk -v d="$d" '$2==d{print $1}' extra.sha256)"
done
sites=(ACL EMNLP RFC NAACL AMiner)
for d in "${sites[@]}";do python build7.py "$d" >"$d.pre";done
python check7.py >check7.log
python rank7.py "${sites[@]}" >rank7.log
python uniform7.py "${sites[@]}" >uniform7.log
python variants.py AMiner NAACL RFC >variants.log
python sch_test.py "${sites[@]}" >sch.log
python support7.py "${sites[@]}"
python cold7.py >cold7.log
python summary7.py
python plot7.py
