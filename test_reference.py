"""Small deterministic fixture; no manuscript scores are asserted."""
import tempfile,unittest
from pathlib import Path
import pandas as pd
import torch
from scath_data import Data,PROFILE
from scath_model import SCaTH,Sprecher
from scath_runtime import metrics
from audit_temporal import audit

def fixture(root):
    root=Path(root); ids=['U1','U2','U3','U4','U5','U6']; p=[]; career=[]; edges=[]; skills=[]
    def save(name,rows,cols=None): pd.DataFrame(rows,columns=cols).to_csv(root/(name+'.csv'),index=False)
    for i,u in enumerate(ids):
        common=dict(company_id='C1',industry_id='I1',function_id='F1',occupation_id='O1',seniority_level=2)
        p.append(dict(user_id=u,experience_years=5,education_level='B',field_of_study='X',university_id='V1',company_size='small',geographic_region_id='L1',supply_chain_role='A',supply_chain_stage='Upstream',supply_chain_path='P',profile_text='baseline',occupation_text='O1',skills_text='S1',**common))
        career.append(dict(user_id=u,start_time='2023-01-01',end_time='2024-06-01',skills='S1',**common))
        career.append(dict(user_id=u,start_time='2024-06-01',end_time=None,skills='S1',**common))
        edge={k:v for k,v in common.items() if k!='seniority_level'}
        edges.append(dict(hyperedge_id=f'H{i}',user_id=u,skill_ids='S1',timestamp='2023-02-01',supply_chain_specific=i%2,**edge))
        skills.append(dict(user_id=u,skill_id='S1',timestamp='2023-02-01'))
    save('users',p); save('career_events',career); save('hyperedges',edges); save('user_skills',skills)
    pairs=[('R1','U1','U2','2023-03-01'),('R2','U2','U3','2023-03-02'),('R3','U4','U5','2023-03-03'),('R4','U5','U6','2023-03-04')]
    save('user_user_relations',[dict(relation_id=r,user_id_1=a,user_id_2=b,timestamp=t,relation_type='link') for r,a,b,t in pairs])
    cols=['anchor_user_id','positive_user_id','negative_user_ids','split_time']; save('train_pairs',[['U1','U2','U3|U4|U5|U6','2023-03-01']],cols); save('val_pairs',[],cols); save('test_pairs',[],cols)
    save('pair_context_features',[dict(relation_id=r,user_id_1=a,user_id_2=b,timestamp=t,degree_1_pre_event=int(r in ['R2','R4']),degree_2_pre_event=0,mutual_connections_pre_event=0) for r,a,b,t in pairs])

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42); torch.set_num_threads(1); self.tmp=tempfile.TemporaryDirectory(); fixture(self.tmp.name); self.data=Data(self.tmp.name); self.s=self.data.snapshot('2023-03-02'); self.m=SCaTH(len(self.data.rel_types),len(PROFILE)); self.sem=torch.randn(6,1152)
    def tearDown(self): self.tmp.cleanup()
    def test_cutoff(self):
        self.assertEqual(self.s['degree'].tolist(),[1,1,0,0,0,0]); self.assertEqual(len(self.s['seq'][0]),1); self.assertLess(self.s['seq'][0][0][1][1],.2)
    def test_gating_and_gradients(self):
        self.m.eval(); p=self.m.prepare(self.s,self.sem); u=0; vs=[2,3,4]; mu=self.m.mutual(self.s,u,vs); base=self.m.score(self.s,p[3],p[4],p[5],u,vs,mu); zero=self.m.gated(self.s,p,u,vs,mu,torch.zeros_like(self.s['flags'])); torch.testing.assert_close(base,zero,rtol=1e-5,atol=1e-6)
        raw,b,delta,selected=self.m.query(self.s,p,u,vs,kcf=1); self.assertEqual(len(selected),1); self.assertEqual(int(torch.count_nonzero(delta)),min(1,int(torch.count_nonzero(delta))))
        loss=self.m.loss(self.s,p,u,vs); loss.backward(); self.assertTrue(torch.isfinite(loss)); self.assertTrue(any(x.grad is not None and x.grad.abs().sum()>0 for x in self.m.parameters())); self.assertTrue(all(x.grad is None or torch.isfinite(x.grad).all() for x in self.m.parameters()))
    def test_symmetry(self):
        self.m.eval(); p=self.m.prepare(self.s,self.sem); a=self.m.score(self.s,p[3],p[4],p[5],0,[2],self.m.mutual(self.s,0,[2])); b=self.m.score(self.s,p[3],p[4],p[5],2,[0],self.m.mutual(self.s,2,[0])); torch.testing.assert_close(a,b)
    def test_speaker_counts(self):
        for a,b in [(4,1),(64,64)]: self.assertEqual(sum(p.numel() for p in Sprecher(a,b).parameters()),2*16+a+1+2*8+b+4*(a+b))
    def test_metrics(self):
        r=metrics([1,5,11]); self.assertEqual(r['HR@10'],r['Recall@10']); self.assertAlmostEqual(r['HR@10'],10*r['Precision@10']); self.assertLessEqual(r['MRR@10'],r['NDCG@10'])
    def test_audit_fixture(self):
        a=audit(self.tmp.name); self.assertTrue(a['checks']['released_degree_and_mutual_strict_history']['passed']); self.assertFalse(a['all_structural_checks_passed']); self.assertEqual(a['historical_model_audit'],'NOT VERIFIED')
if __name__=='__main__': unittest.main(verbosity=2)
