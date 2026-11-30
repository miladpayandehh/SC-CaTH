"""Cutoff-aware adapter for SC-CaTH synthetic CSV release v1.0.0."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
import torch

PERIODS = np.array([1,3,6,12,24,48,96,192], dtype=np.float32)
START = pd.Timestamp('2023-01-01')
T1 = pd.Timestamp('2024-05-01')
T2 = pd.Timestamp('2024-11-01')
PROFILE = ['industry_id','function_id','occupation_id','seniority_level','education_level','field_of_study','university_id','company_id','company_size','geographic_region_id','supply_chain_role','supply_chain_stage','supply_chain_path']
PROFILE += ['sc_industry_id','sc_function_id']
ENTITY = ['company_id','industry_id','function_id','occupation_id']

def months(a,b): return (a-b).total_seconds()/(86400*30.4375)
def bucket(s, n=8192): return 1+int.from_bytes(hashlib.blake2b(str(s).encode(),digest_size=8).digest(),'little')%(n-1)
def parts(s): return [v for v in str(s).split('|') if v and v!='nan']
def pair(a,b): return tuple(sorted((a,b)))

class Data:
    def __init__(self, root):
        self.root=Path(root)
        def read(name, dates=()): return pd.read_csv(self.root/(name+'.csv'),parse_dates=list(dates),keep_default_na=True)
        self.users=read('users').sort_values('user_id').reset_index(drop=True).fillna('')
        self.ids=self.users.user_id.tolist(); self.uid={u:i for i,u in enumerate(self.ids)}
        self.links=read('user_user_relations',['timestamp']).sort_values('timestamp')
        self.career=read('career_events',['start_time','end_time']).sort_values('start_time')
        self.edges=read('hyperedges',['timestamp']).sort_values('timestamp')
        self.skills=read('user_skills',['timestamp'])
        self.queries={s:read(s+'_pairs',['split_time']) for s in ('train','val','test')}
        self.warm=sorted({self.uid[u] for u in self.links.loc[self.links.timestamp<=T1,['user_id_1','user_id_2']].to_numpy().flatten()})
        exp = pd.to_numeric(self.users.iloc[self.warm].experience_years,errors='coerce').dropna()
        if exp.empty: raise ValueError('Training population has no valid experience values')
        self.exp_median=float(exp.median()); self.exp_iqr=max(float(exp.quantile(.75)-exp.quantile(.25)),1e-8)
        # Node vocabulary contains identifiers only; never full-window feature values.
        keys=set()
        for row in self.edges.itertuples():
            keys.update((k,str(getattr(row,k))) for k in ENTITY)
            keys.update(('skill',s) for s in parts(row.skill_ids))
        keys.update(('skill',str(v)) for v in self.skills.skill_id)
        self.entities={k:len(self.ids)+i for i,k in enumerate(sorted(keys))}
        self.node_tokens=torch.tensor([bucket('user:'+u) for u in self.ids]+[bucket(':'.join(k)) for k in sorted(keys)])
        self.rel_types=sorted(set('link:'+str(x) for x in self.links.relation_type)|set('entity:'+k for k in ENTITY+['skill']))
        self.rel_id={k:i for i,k in enumerate(self.rel_types)}
        self.texts=self.users[['profile_text','occupation_text','skills_text']].astype(str).to_numpy().tolist()
    def snapshot(self,t,device='cpu',drop_precareer=False):
        t=pd.Timestamp(t); n=len(self.ids)
        if t<START: raise ValueError('Cutoff before baseline snapshot')
        links=self.links[self.links.timestamp<t]; career=self.career[self.career.start_time<=t]; edges=self.edges[self.edges.timestamp<=t]
        if drop_precareer:
            first=self.career.groupby('user_id').start_time.min(); edges=edges[edges.timestamp>=edges.user_id.map(first)]
        neighbors=[{} for _ in self.ids]; arcs={}
        def arc(u,v,r,ts):
            key=(u,v,self.rel_id[r]); arcs[key]=max(ts,arcs.get(key,ts))
        for row in links.itertuples():
            u,v=self.uid[row.user_id_1],self.uid[row.user_id_2]; neighbors[u][v]=row.timestamp; neighbors[v][u]=row.timestamp
            r='link:'+str(row.relation_type); arc(u,v,r,row.timestamp); arc(v,u,r,row.timestamp)
        prof=[]; exp=[]; seq=[[] for _ in self.ids]; current=np.zeros((n,2),np.float32)
        for row in self.users.itertuples():
            prof.append([bucket(k+':'+str(getattr(row,k.removeprefix('sc_')) or 'unknown')) for k in PROFILE]); val=pd.to_numeric(getattr(row,'experience_years'),errors='coerce'); val=self.exp_median if pd.isna(val) else float(val); exp.append((val-self.exp_median)/self.exp_iqr)
            current[self.uid[row.user_id],1]=float(row.seniority_level)
        for row in career.itertuples():
            u=self.uid[row.user_id]; prev=seq[u][-1] if seq[u] else None
            sen=int(row.seniority_level); delta=0 if prev is None else sen-prev[2]
            trans='first' if prev is None else f'{prev[2]}:{sen}:{prev[3]}:{row.occupation_id}'
            tokens=[bucket(k+':'+str(getattr(row,k))) for k in ENTITY]+[bucket('seniority_level:'+str(sen)),bucket('transition:'+trans)]+[bucket('skill:'+s) for s in parts(row.skills)]
            dur=max(0.,months(min(t,row.end_time) if pd.notna(row.end_time) else t,row.start_time))
            seq[u].append((tokens,[months(row.start_time,START)/26,dur/26,delta],sen,row.occupation_id)); current[u]=[delta,sen]
        inc_n=[]; inc_e=[]; flags=[]; eids=[]; members=[]; edge_meta=[]
        for row in edges.itertuples():
            u=self.uid[row.user_id]; ent=[(k,str(getattr(row,k))) for k in ENTITY]+[('skill',s) for s in parts(row.skill_ids)]
            vs=[u]+[self.entities[k] for k in ent]; vs=list(dict.fromkeys(vs)); e=len(flags)
            for k in ent:
                v=self.entities[k]; arc(u,v,'entity:'+k[0],row.timestamp); arc(v,u,'entity:'+k[0],row.timestamp)
            inc_n.extend(vs); inc_e.extend([e]*len(vs)); flags.append(int(row.supply_chain_specific)); eids.append(row.hyperedge_id); members.append(set(vs)); edge_meta.append({'relation_type':str(getattr(row,'relation_type','unknown')), 'timestamp':str(row.timestamp)})
        # User-entity skill observations also enter pairwise graph if known at cutoff.
        for row in self.skills[self.skills.timestamp<=t].itertuples():
            key=('skill',str(row.skill_id)); u=self.uid[row.user_id]
            if key in self.entities:
                v=self.entities[key]; arc(u,v,'entity:skill',row.timestamp); arc(v,u,'entity:skill',row.timestamp)
        a=list(arcs); dst=[x[0] for x in a]; src=[x[1] for x in a]; rel=[x[2] for x in a]; dt=np.array([months(t,arcs[x]) for x in a],np.float32).reshape(-1,1)
        angle=2*np.pi*dt/PERIODS; phi=np.concatenate([np.sin(angle),np.cos(angle)],axis=1)
        psi=np.zeros((len(a),4),np.float32)
        for i,(u,v,r) in enumerate(a):
            if u<n and v<n:
                du,su=current[u]; dv,sv=current[v]; psi[i]=[du,dv,su-sv,abs(du-dv)]
        def ten(x,dtype=torch.long): return torch.as_tensor(x,dtype=dtype,device=device)
        return dict(t=t, n=n, node_tokens=self.node_tokens.to(device), profile=ten(prof), experience=ten(exp,torch.float32).unsqueeze(1), seq=seq,
                    dst=ten(dst),src=ten(src),rel=ten(rel),phi=ten(phi,torch.float32),psi=ten(psi,torch.float32),inc_n=ten(inc_n),inc_e=ten(inc_e),flags=ten(flags,torch.float32),eids=eids,members=members,edge_meta=edge_meta,neighbors=neighbors,
                    degree=ten([len(x) for x in neighbors],torch.float32),warm=ten(self.warm))
    def query(self,row,snap):
        u=self.uid[row.anchor_user_id]; pos=self.uid[row.positive_user_id]; vs=[pos]+[self.uid[x] for x in parts(row.negative_user_ids)]
        if len(set(vs))!=len(vs) or u in vs or any(v in snap['neighbors'][u] for v in vs): raise ValueError('Invalid or already observed candidate at '+str(row.split_time))
        return u,vs
