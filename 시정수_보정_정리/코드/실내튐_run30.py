"""(1) 학습 30벽 실내 계단 응답 (2) 새 난방 시작 장면: 비난방 실내온도를 216 h 늦춤(앞부분은 비난방 66 h 반복), VOLTRA 외기. 모사기."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g'); sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g/step')
import numpy as np, pandas as pd, multiprocessing as mp, gen
from run import run as runstep
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
from analysis import VD, TRAIN
ti=VD['nh'][TRAIN[0]]['Tin']; assert all(np.allclose(VD['nh'][s]['Tin'],ti) for s in TRAIN)
new=np.r_[np.tile(ti[:66],4)[:216],ti[:744-216]]; assert len(new)==744
L=open(gen.D+'Wall_TI.FTE',encoding='utf-8').read().splitlines(); ix=[i for i,l in enumerate(L) if l.startswith('FTE')]
vals=list(new)+[new[-1]]*(len(ix)-744)
for i,v in zip(ix,vals): L[i]=f'FTE\t{v:.4f}'
open(O+'TInew.FTE','w').write('\n'.join(L)+'\n')
def runnew(nm): return (nm,'new'),gen.run((nm,'new',O+'TInew.FTE',gen.D+'wall_TO.FTE'))[1]
if __name__=='__main__':
    with mp.Pool(4) as p:
        st=dict(p.map(runstep,[(w,'TIstep.FTE') for w in TRAIN]))
        nw=dict(p.map(runnew,TRAIN))
    pd.to_pickle(st,O+'step30.pkl'); pd.to_pickle(nw,O+'new30.pkl'); print(len(st),len(nw))
