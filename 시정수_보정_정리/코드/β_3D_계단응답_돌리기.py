"""β_3D모사기_재계산_PREREG.txt: 학습 30벽 실내 계단 응답을 3D 모사기(VOLTRA 설정)로 계산."""
import os; os.environ['HB_VARIANT']='3d'
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g'); sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/emu/examples')
import numpy as np, pandas as pd, multiprocessing as mp, time
import run as R
assert R.V.IS3D
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
def job(nm):
    t=time.time(); r=R.run((nm,'TIstep.FTE')); print(nm, round(time.time()-t), flush=True); return r
if __name__=='__main__':
    walls=[k[0] for k in pd.read_pickle(O+'step30.pkl').keys()]; assert len(walls)==30
    with mp.Pool(4) as p: res=dict(p.map(job,walls,chunksize=1))
    pd.to_pickle(res,O+'step30_3d.pkl'); print('done')
