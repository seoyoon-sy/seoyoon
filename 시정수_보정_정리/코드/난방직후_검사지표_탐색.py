import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
I=idx('14h')
st=pd.read_pickle('/tmp/claude-0/s/676462878000/scratchpad/g/step/step30.pkl')
v=[]
for s in TRAIN:
    c=VD['normal'][s]; v+=list((c['Tin']-c['Tp'])[I].mean(1)/(c['Tin']-c['Tout'])[I].mean(1))
v=np.array(v); print('학습 30벽 정상 밤 (Ti−Tp)/ΔT 절대값: min %.4f p99 %.4f max %.4f'%(v.min(),np.percentile(v,99),v.max()))
for h0 in [0,6,12,24,48]:
    w=[]
    for s in TRAIN:
        c=st[(s,'TIstep.FTE')]; r=np.arange(240+h0,240+h0+14)
        w.append((c['Tin']-c['Tp'])[r].mean()/(c['Tin']-c['Tout'])[r].mean())
    w=np.array(w); print('계단 뒤 %2dh부터 14h 평균: min %.4f 중앙 %.4f, 정상 최대 넘는 벽 %d/30'%(h0,w.min(),np.median(w),(w>v.max()).sum()))
