"""Train the independent SC-CaTH reference model on the synthetic release."""
import argparse,json
from pathlib import Path
import torch
from scath_runtime import Data,seed_all,semantics,model_for,evaluate

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',default='data'); p.add_argument('--out',default='runs/reference_seed42'); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=200); p.add_argument('--patience',type=int,default=10); p.add_argument('--batch-size',type=int,default=256); p.add_argument('--limit',type=int,default=0,help='Debug only: limit rows per split'); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--drop-precareer',action='store_true',help='Exclude hyperedges dated before the user first career event'); p.add_argument('--semantic-cache',default='runs/semantic.pt'); args=p.parse_args()
    if min(args.epochs,args.patience,args.batch_size)<1: p.error('Positive epochs, patience and batch size required')
    seed_all(args.seed); data=Data(args.data); sem=semantics(data,args.device,args.semantic_cache); model=model_for(data,args.seed,args.device); opt=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); (out/'config.json').write_text(json.dumps(vars(args),indent=2)); best=-1.; bad=0; history=[]; rows=data.queries['train']; rows=rows.iloc[:args.limit] if args.limit else rows; banks={}
    for epoch in range(1,args.epochs+1):
        model.train(); opt.zero_grad(); count=0; total=0.; pending=0
        if (epoch-1)%10==0: banks.clear()
        for t,group in rows.groupby('split_time',sort=True):
            # Full cutoff graph; chunk only queries, not graph dependencies.
            s=data.snapshot(t,args.device,drop_precareer=args.drop_precareer)
            start=0
            while start<len(group):
                chunk=group.iloc[start:start+args.batch_size-pending]; start+=len(chunk); prepared=model.prepare(s,sem,banks.get(t)); banks[t]=prepared[-1].detach(); losses=[]
                for row in chunk.itertuples():
                    u,vs=data.query(row,s); losses.append(model.loss(s,prepared,u,vs))
                loss=torch.stack(losses).sum()/args.batch_size; loss.backward(); pending+=len(chunk); count+=len(chunk); total+=float(loss.detach())*args.batch_size
                if pending>=args.batch_size:
                    # L2 term in the manuscript objective, not decoupled AdamW.
                    (1e-5*sum(x.square().sum() for x in model.parameters())).backward(); opt.step(); opt.zero_grad(); pending=0
        if pending:
            for parameter in model.parameters():
                if parameter.grad is not None: parameter.grad.mul_(args.batch_size/pending)
            (1e-5*sum(x.square().sum() for x in model.parameters())).backward(); opt.step(); opt.zero_grad()
        val,_=evaluate(model,data,sem,'val',args.device,args.limit,args.drop_precareer); rec={'epoch':epoch,'loss_per_query':total/max(count,1),'validation':val}; history.append(rec); print(json.dumps(rec),flush=True)
        (out/'history.json').write_text(json.dumps(history,indent=2))
        if val['NDCG@10']>best:
            best=val['NDCG@10']; bad=0; torch.save({'model':model.state_dict(),'seed':args.seed,'rel_types':data.rel_types,'ids':data.ids,'epoch':epoch,'debug_limit':args.limit,'drop_precareer':args.drop_precareer},out/'best.pt')
        else: bad+=1
        if bad>=args.patience: break
    ck=torch.load(out/'best.pt',map_location=args.device,weights_only=True); model.load_state_dict(ck['model']); result,ranks=evaluate(model,data,sem,'test',args.device,args.limit,args.drop_precareer); (out/'test_metrics.json').write_text(json.dumps(result,indent=2)); (out/'test_ranks.json').write_text(json.dumps(ranks,indent=2)); print(json.dumps(result))
if __name__=='__main__': main()
