from pathlib import Path
import subprocess,json,hashlib,gzip
from professional import norm,events
import professional
from sklearn.feature_extraction.text import TfidfVectorizer

def gather():
    keys='N10 N12 N13 N15 N16 N18 N19 2021.naacl 2022.naacl 2024.naacl 2025.naacl'.split()
    sha='a59ebeca78a53e81842831eb6e4438899b49d1c6'
    paths={'xml/'+k+'.xml':'https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/'+k+'.xml' for k in keys}
    paths['sch.json']='https://raw.githubusercontent.com/HopeSailor/sch_collaborator_recommendation/'+sha+'/data/processed/sch.json'
    for p,url in paths.items():
        if not Path(p).exists():subprocess.run(['curl','-fsSL','--retry','2',url,'-o',p],check=True)
        print(hashlib.sha256(Path(p).read_bytes()).hexdigest(),p,sep='  ')
    professional.keys=lambda:keys
    na=events('NAACL',True)
    raw=json.load(open('sch.json'))
    titles={x['id']:(x.get('year'),norm(x['label'])) for x in raw['nodes'] if x['type']=='publication'}
    am=set()
    for h in raw['hyperedges']:
        if h['type']!='coauthorship':continue
        y,title=titles['A:'+str(h['source']['paper_id'])]
        team=tuple(sorted({int(x[2:]) for x in h['nodes'] if x.startswith('S:')}))
        if y and 1980<=y<=2010 and title and 1<=len(team)<=25:am.add((y,team,title))
    ids={v:i for i,v in enumerate(sorted({u for _,b,_ in am for u in b}))}
    for d,E in [('NAACL',na),('AMiner',sorted((t,tuple(ids[u] for u in b),s) for t,b,s in am))]:
        ana=TfidfVectorizer(stop_words='english').build_analyzer()
        codes={w:'tok%07d'%i for i,w in enumerate(sorted({w for t,b,s in E for w in ana(s)}))}
        with gzip.open(d+'.jsonl.gz','wt') as f:
            for t,b,s in E:f.write(json.dumps([t,b,' '.join(codes[w] for w in ana(s))])+'\n')
if __name__=='__main__':gather()
