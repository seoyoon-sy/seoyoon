"""외기 시정수 후보 1시간 간격 확인(대표값하나_영향_PREREG.txt 추가 3)."""
from tau_steps import *
from collections import Counter
T1=list(range(4,121)); C1={w:np.array([cv(ratio(w,t)) for t in T1]) for w in TRAIN}; b1={w:T1[int(np.argmin(C1[w]))] for w in TRAIN}
v=np.array(list(b1.values())); print('1 h 간격: 중앙',np.median(v),'사분위',np.percentile(v,[25,75]),'범위',v.min(),v.max(),sorted(Counter(v.tolist()).items())); w2=np.array([best[w] for w in TRAIN]); print('2 h 간격: 중앙',np.median(w2),'벽별 차이 최대 h',np.abs(v-w2).max())
print('최소 변동계수 차이 최대 %p',max(C[w].min()-C1[w].min() for w in TRAIN).round(4)); print('이 벽',b1[s],{t:round(float(C1[s][T1.index(t)]),2) for t in range(17,27)}); print('30벽 평균 변동계수',{t:round(float(np.mean([C1[w][T1.index(t)] for w in TRAIN])),2) for t in range(18,31)})
