"""한번켜기_극단난방학습_PREREG.txt 2절: 장면 16개 만들고 3D 모사기로 30벽 x 16장면 계산."""
import os; os.environ['HB_VARIANT']='3d'
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; _A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import gen, numpy as np, pandas as pd, multiprocessing as mp, time
assert gen.V.IS3D
O='/tmp/claude-0/s/676462878000/scratchpad/g/once/'; NS=16
def make(rng):
    t=np.arange(744); Tb=rng.uniform(8,14); a1=rng.uniform(0,1); ph=rng.uniform(0,24)
    d=int(rng.integers(2,15)); hr=int(rng.integers(0,24)); hon=24*d+hr
    Tt=rng.uniform(18,24); tr=rng.uniform(0.5,3); a2=rng.uniform(0,0.5)
    sn=np.sin(2*np.pi*(t-ph)/24); ti=Tb+a1*sn
    T0=ti[hon-1]; k=t[hon:]-hon+1; ti[hon:]=Tt+(T0-Tt)*np.exp(-k/tr)+a2*sn[hon:]
    return ti,dict(Tb=Tb,a1=a1,h_on=hon,Tt=Tt,tr=tr,a2=a2)
rng=np.random.default_rng(0); PROF={}; INFO={}
for i in range(NS): PROF[i],INFO[i]=make(rng)
for i,p in PROF.items(): open(O+f'TI_once_{i}.FTE','w').write('\n'.join(gen.hdr+[f'FTE\t{v:.3f}' for v in p])+'\n')
pd.DataFrame(INFO).T.to_csv(O+'scenes.csv')
PART=O+'part/'; os.makedirs(PART,exist_ok=True)
import hashlib
def pf(nm,i): return PART+hashlib.md5(nm.encode()).hexdigest()[:10]+f'_{i}.pkl'
def job(a):
    nm,i=a; t=time.time(); r=gen.run((nm,('once',i),O+f'TI_once_{i}.FTE',gen.D+'wall_TO.FTE')); pd.to_pickle(r,pf(nm,i)); print(nm,i,round(time.time()-t),flush=True); return 1
if __name__=='__main__':
    print(pd.DataFrame(INFO).T.round(2).to_string(),flush=True)
    if '--dry' in _A: sys.exit()
    src=open(gen.D+'테스트_비난방까지.py',encoding='utf-8').read(); ns={}
    exec(src[src.index('DEPTHS = '):src.index('MODEL_NAMES =')],ns); TR=ns['TRAIN_SHEETS']; assert len(TR)==30
    jobs=[(nm,i) for nm in TR for i in range(NS) if not os.path.exists(pf(nm,i))]; print('남은 작업',len(jobs),flush=True)
    with mp.Pool(4) as p: list(p.imap_unordered(job,jobs,chunksize=1))
    res=dict(pd.read_pickle(pf(nm,i)) for nm in TR for i in range(NS)); assert len(res)==480
    pd.to_pickle(res,O+'emu3d_once.pkl'); print('done',len(res),flush=True)
