import json, random
from pathlib import Path
import numpy as np
import torch
from scath_data import Data, PROFILE
from scath_model import SCaTH

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def semantics(data,device,cache):
    import hashlib
    key=hashlib.sha256(json.dumps(data.texts,ensure_ascii=False).encode()).hexdigest()
    if cache and Path(cache).exists():
        x=torch.load(cache,map_location='cpu',weights_only=True)
        if x['key']==key and x['checkpoint']=='sentence-transformers/all-MiniLM-L6-v2': return x['values'].to(device)
    from sentence_transformers import SentenceTransformer
    encoder=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device=device); encoder.eval()
    with torch.no_grad(): values=torch.cat([encoder.encode([x[i] for x in data.texts],convert_to_tensor=True,show_progress_bar=True,normalize_embeddings=False).cpu() for i in range(3)],1)
    if values.shape!=(len(data.ids),1152): raise ValueError('Unexpected semantic shape')
    if cache:
        Path(cache).parent.mkdir(parents=True,exist_ok=True); torch.save(dict(key=key,checkpoint='sentence-transformers/all-MiniLM-L6-v2',values=values),cache)
    return values.to(device)

def model_for(data,seed,device): return SCaTH(len(data.rel_types),len(PROFILE),seed).to(device)

def metrics(ranks,k=10):
    r=np.asarray(ranks,dtype=float); hit=r<=k
    return {'queries':len(r),'NDCG@10':float(np.mean(np.where(hit,1/np.log2(1+r),0))), 'MRR@10':float(np.mean(np.where(hit,1/r,0))), 'HR@10':float(hit.mean()),'Recall@10':float(hit.mean()),'Precision@10':float(hit.mean()/k)}

@torch.no_grad()
def evaluate(model,data,sem,split,device,limit=0,drop_precareer=False):
    model.eval(); rows=data.queries[split]; rows=rows.iloc[:limit] if limit else rows; ranks=[]; detail=[]
    for t,group in rows.groupby('split_time',sort=True):
        s=data.snapshot(t,device,drop_precareer=drop_precareer); prepared=model.prepare(s,sem)
        for row in group.itertuples():
            u,vs=data.query(row,s); raw,*_=model.query(s,prepared,u,vs); order=sorted(range(len(vs)),key=lambda i:(-float(raw[i]),data.ids[vs[i]])); rank=order.index(0)+1
            ranks.append(rank); detail.append({'anchor':row.anchor_user_id,'positive':row.positive_user_id,'cutoff':str(t),'rank':rank})
    if not ranks: raise ValueError('Empty evaluation split')
    return metrics(ranks),detail
