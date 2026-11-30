import sys, tempfile, subprocess, hashlib, json, os
from pathlib import Path
import pandas as pd, torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_reference import fixture
from scath_data import Data
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as td:
    td=Path(td); fixture(td)
    rel=pd.read_csv(td/'user_user_relations.csv'); rel=pd.concat([rel,pd.DataFrame([{'relation_id':'R5','user_id_1':'U1','user_id_2':'U3','timestamp':'2024-07-01','relation_type':'link'},{'relation_id':'R6','user_id_1':'U1','user_id_2':'U4','timestamp':'2024-12-01','relation_type':'link'}])],ignore_index=True); rel.to_csv(td/'user_user_relations.csv',index=False)
    for split,pos,date in [('val','U3','2024-07-01'),('test','U4','2024-12-01')]:
        pd.DataFrame([dict(anchor_user_id='U1',positive_user_id=pos,negative_user_ids='U5|U6',split_time=date)]).to_csv(td/(split+'_pairs.csv'),index=False)
    data=Data(td); torch.manual_seed(42); cache=td/'semantic.pt'; key=hashlib.sha256(json.dumps(data.texts,ensure_ascii=False).encode()).hexdigest(); torch.save(dict(key=key,checkpoint='sentence-transformers/all-MiniLM-L6-v2',values=torch.randn(len(data.ids),1152)),cache)
    run=td/'run'; env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    p=subprocess.run([sys.executable,str(root/'train.py'),'--data',str(td),'--out',str(run),'--epochs','1','--limit','1','--batch-size','1','--device','cpu','--semantic-cache',str(cache)],env=env,capture_output=True,text=True,check=True); assert (run/'best.pt').exists() and (run/'test_ranks.json').exists()
    p=subprocess.run([sys.executable,str(root/'inference.py'),'--data',str(td),'--checkpoint',str(run/'best.pt'),'--device','cpu','--semantic-cache',str(cache),'--user','U1','--cutoff','2024-12-01','--k','2','--kcf','1','--kc','3','--evidence','2'],env=env,capture_output=True,text=True,check=True); result=json.loads(p.stdout); assert len(result)==2 and all('evidence' in r for r in result)
    print('CLI smoke test: train (1 epoch), save/reload checkpoint, selective inference, evidence output: PASS (artificial fixture only).')
