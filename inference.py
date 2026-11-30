"""Rank candidates with selective gating and single-edge evidence."""
import argparse,json
import torch
from torch.nn import functional as F
from scath_runtime import Data,semantics,model_for,evaluate

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',default='data'); p.add_argument('--checkpoint',required=True); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--semantic-cache',default='runs/semantic.pt'); p.add_argument('--user'); p.add_argument('--cutoff'); p.add_argument('--split',choices=['val','test']); p.add_argument('--limit',type=int,default=0); p.add_argument('--kc',type=int,default=200); p.add_argument('--kcf',type=int,default=50); p.add_argument('--k',type=int,default=10); p.add_argument('--evidence',type=int,default=3); args=p.parse_args()
    if not args.split and not(args.user and args.cutoff): p.error('Specify --split or both --user and --cutoff')
    if min(args.k,args.kc)<1 or min(args.kcf,args.evidence)<0: p.error('Invalid budget')
    data=Data(args.data); sem=semantics(data,args.device,args.semantic_cache); ck=torch.load(args.checkpoint,map_location=args.device,weights_only=True)
    if ck['ids']!=data.ids or ck['rel_types']!=data.rel_types: raise ValueError('Dataset/checkpoint vocabulary mismatch')
    m=model_for(data,ck['seed'],args.device); m.load_state_dict(ck['model']); m.eval()
    if args.split:
        result,ranks=evaluate(m,data,sem,args.split,args.device,args.limit,ck.get('drop_precareer',False)); print(json.dumps({'metrics':result,'ranks':ranks},indent=2)); return
    s=data.snapshot(args.cutoff,args.device,drop_precareer=ck.get('drop_precareer',False)); u=data.uid[args.user]; prep=m.prepare(s,sem); _,_,_,z,flat,bank=prep; bar,_=m.adjusted(s,z,flat,bank); sim=F.normalize(bar,dim=-1)@F.normalize(bar[u],dim=-1)
    eligible=[i for i in range(len(data.ids)) if i!=u and i not in s['neighbors'][u]]; vs=sorted(eligible,key=lambda v:(-float(sim[v]),data.ids[v]))[:args.kc]
    if not vs: print('[]'); return
    raw,base,delta,selected=m.query(s,prep,u,vs,args.kcf); order=sorted(range(len(vs)),key=lambda i:(-float(raw[i]),data.ids[vs[i]]))[:args.k]; selected=set(selected.tolist()); results=[]
    for i in order:
        v=vs[i]; mutual=m.mutual(s,u,[v]); sensitivity=float(delta[i]) if i in selected else float(base[i]-m.gated(s,prep,u,[v],mutual)[0]); evidence=[]
        if args.evidence:
            # Candidate edge set includes complete two-layer dependencies plus common neighbors.
            active={u,v}; relevant=set(); dst=s['dst'].tolist(); src=s['src'].tolist()
            for _ in range(2):
                incident={j for j,mem in enumerate(s['members']) if mem&active}; relevant|=incident
                active=active|{b for a,b in zip(dst,src) if a in active}|set().union(*(s['members'][j] for j in incident))
            common=s['neighbors'][u].keys()&s['neighbors'][v].keys(); relevant|={j for j,mem in enumerate(s['members']) if mem&common}
            for j in sorted(relevant):
                if not s['flags'][j]: continue
                gate=torch.zeros_like(s['flags']); gate[j]=1; impact=float(base[i]-m.gated(s,prep,u,[v],mutual,gate)[0]); evidence.append({'hyperedge_id':s['eids'][j],'signed_score_change':impact,**s['edge_meta'][j]})
            evidence=sorted(evidence,key=lambda x:-abs(x['signed_score_change']))[:args.evidence]
        results.append({'user':data.ids[v],'ranking_score':float(raw[i]),'base_score':float(base[i]),'signed_sensitivity':sensitivity,'gated_for_ranking':i in selected,'evidence':evidence})
    print(json.dumps(results,indent=2))
if __name__=='__main__': main()
