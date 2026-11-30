"""Compute structural/time-filtering checks from local release CSVs; never invent metrics."""
import argparse, json, hashlib
from pathlib import Path
from collections import defaultdict
import pandas as pd
from scath_data import Data, pair, T1, T2, parts

def audit(root):
    d=Data(root); issues=[]; checks={}; links=d.links
    def record(name,failures):
        checks[name]={'failures':int(failures),'passed':not bool(failures)}
        if failures: issues.append(name)
    record('unique_undirected_positive_pairs',sum(links.user_id_1>=links.user_id_2)+links.duplicated(['user_id_1','user_id_2']).sum())
    mapping={pair(r.user_id_1,r.user_id_2):r.timestamp for r in links.itertuples()}; neighbors=defaultdict(set)
    contexts=pd.read_csv(Path(root)/'pair_context_features.csv',parse_dates=['timestamp']).set_index('relation_id'); bad=0
    for t,group in links.groupby('timestamp',sort=True):
        for r in group.itertuples():
            if r.relation_id not in contexts.index: bad+=1; continue
            c=contexts.loc[r.relation_id]; a,b=r.user_id_1,r.user_id_2
            if c.user_id_1!=a or c.user_id_2!=b or c.timestamp!=t or (int(c.degree_1_pre_event),int(c.degree_2_pre_event),int(c.mutual_connections_pre_event))!=(len(neighbors[a]),len(neighbors[b]),len(neighbors[a]&neighbors[b])): bad+=1
        # All events at equal time are withheld together.
        for r in group.itertuples(): neighbors[r.user_id_1].add(r.user_id_2); neighbors[r.user_id_2].add(r.user_id_1)
    record('released_degree_and_mutual_strict_history',bad+len(set(contexts.index)-set(links.relation_id)))
    warm={d.ids[i] for i in d.warm}; seen=set(); queries={}
    for split,rows in d.queries.items():
        bad=0; expected=4 if split=='train' else 99
        for r in rows.itertuples():
            t=r.split_time; a,b=r.anchor_user_id,r.positive_user_id; key=pair(a,b); neg=parts(r.negative_user_ids)
            valid=(t<=T1 if split=='train' else T1<t<=T2 if split=='val' else t>T2)
            bad+=int(not valid or key in seen or mapping.get(key)!=t or a==b or len(neg)!=expected or len(set(neg))!=expected or a in neg or b in neg or any(v not in d.uid for v in neg))
            bad+=sum(1 for v in neg if mapping.get(pair(a,v),pd.Timestamp.max)<=t)
            if split!='test': bad+=int(not {a,b,*neg}.issubset(warm))
            seen.add(key)
        queries[split]=len(rows); record(split+'_candidate_and_cutoff_integrity',bad)
    record('split_coverage',len(set(mapping)^seen))
    first=d.career.groupby('user_id').start_time.min(); pre=d.edges.timestamp<d.edges.user_id.map(first)
    report={'scope':'Local release CSV structural checks only; not historical model-experiment verification', 'counts':{'users':len(d.users),'links':len(links),'career_events':len(d.career),'hyperedges':len(d.edges),'sc_hyperedges':int(d.edges.supply_chain_specific.sum()),'precareer_contexts':int(pre.sum()),'query_counts':queries},'checks':checks,'all_structural_checks_passed':not issues,'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(root).glob('*.csv'))},'historical_model_audit':'NOT VERIFIED','precareer_sensitivity_experiment':'NOT RUN','notes':['The pre-career fallback is counted, not treated as a successful sensitivity check.','No reported experimental scores are inserted.','A passing structural check is not proof of historical encoder correctness.']}
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',default='data'); p.add_argument('--output',default='reports/reference_temporal_audit.json'); a=p.parse_args(); report=audit(a.data); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); raise SystemExit(0 if report['all_structural_checks_passed'] else 1)
if __name__=='__main__': main()
