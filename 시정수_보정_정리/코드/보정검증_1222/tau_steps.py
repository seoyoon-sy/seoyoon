"""외기 시정수 산정 과정 그림용 값(규칙은 기존과 같음: 4~120 h 2 h 간격, 30일 밤의 변동계수 최소, 30벽 중앙값)."""
from common import *
s='단열재 조정 0.01+결로 방지 단열재 5'; TS=list(range(4,121,2)); cv=lambda x:100*x.std()/x.mean()
def ratio(w,t=None):
    c=VD['normal'][w]; To=c['Tout']; dT=(20-To)[I]; q=(c['Tp']-c['T'][:,RT[w]])[I]
    return (q if t is None else q*dT/(20-emaf(To,t)[I])).mean(1)/dT.mean(1)
C={w:np.array([cv(ratio(w,t)) for t in TS]) for w in TRAIN}; R0={w:cv(ratio(w)) for w in TRAIN}; best={w:TS[int(np.argmin(C[w]))] for w in TRAIN}
pd.to_pickle(dict(s=s,TS=TS,C=C,R0=R0,best=best,ratio={k:ratio(s,k) for k in (None,4,20,22,96)},To=VD['normal'][s]['Tout'],I=np.array(I)),O+'tau_steps.pkl')
if __name__=='__main__':
    print('중앙',np.median(list(best.values())),'이 벽',best[s],round(R0[s],2),{t:round(C[s][TS.index(t)],2) for t in (4,20,22,96)})
    print('30벽: 보정 없음 변동',np.round([min(R0.values()),np.median(list(R0.values())),max(R0.values())],2),'22 h',np.round([f([C[w][TS.index(22)] for w in TRAIN]) for f in (min,np.median,max)],2),'22 h와 벽별 최적의 차이 최대 %p',max(C[w][TS.index(22)]-C[w].min() for w in TRAIN).round(2))
    c=VD['normal'][s]; To=c['Tout']; q=(c['Tp']-c['T'][:,RT[s]])
    print('I',np.array(I).shape,np.array(I)[0][[0,-1]],np.array(I)[8][[0,-1]])
    for n in (7,9,12): i=I[n-1]; print('밤',n,'외기',To[i].mean().round(2),{t:emaf(To,t)[i].mean().round(2) for t in (4,20,96)},'dT',(20-To[i]).mean().round(2),'dTs',q[i].mean().round(3),'비율',ratio(s)[n-1].round(3),{t:ratio(s,t)[n-1].round(3) for t in (4,20,96)})
    for t in (4,20,96): e=lambda h:np.exp(-h/t); print(t,'최근 24 h 비중',round(100*(1-e(24)),1),'24~48',round(100*(e(24)-e(48)),1),'그 이전',round(100*e(48),1))
