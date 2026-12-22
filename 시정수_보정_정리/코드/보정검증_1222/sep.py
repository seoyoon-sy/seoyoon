"""설명용 집계: 밤 평균 비율 ΔTs/ΔT의 같은 벽 안(밤끼리) 흔들림과 벽끼리 차이, 보정 전후. VOLTRA 1월, 학습 30벽, 표준편차."""
from common import *
for m,l in (('A','보정 전'),('H','보정 후')):
    q=np.array([(lambda x:x[:,1]/x[:,0])(feat(VD['normal'][s],RT[s],m,0.0)) for s in TRAIN]); w=np.sqrt((q.var(1)).mean()); b=q.mean(1).std(); print(l,'같은 벽 밤끼리',round(w,4),'벽끼리',round(b,4),'벽끼리/밤끼리',round(b/w,2),'범위',q.mean(1).min().round(3),q.mean(1).max().round(3))
