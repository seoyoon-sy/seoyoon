import sys; sys.argv=['x']
from an_ostep import *
NS=pd.read_pickle(O+'emu3d_nosun.pkl'); SC=0.9*IR/16.032; ho=np.asarray(b.h_out)[:1416]
def sr(x): return (x[240:]-x[239])/10     # 바깥 1 ℃당 반응 (끝값 포함)
for s in NS:
    r=RT[s]
    for lab,f in (('비열교부',lambda c:c['Tp']),('접합부',lambda c:c['T'][:,r])):
        g=sr(f(OS[s])); d=(f(E9[s])-f(NS[s])); w_=np.diff(np.r_[0,g]); 
        for nm,x in (('h 일정',SC),('시간별 h',0.9*IR/ho)): p=np.convolve(np.r_[np.zeros(len(w_)-1),x],w_,'valid'); print(s,lab,nm,'햇빛으로 오른 온도 평균 1월',d[48:744].mean().round(3),'예측',p[48:744].mean().round(3),'비',(d[48:744].mean()/p[48:744].mean()).round(3),'2월',(d[744:].mean()/p[744:].mean()).round(3),'상관',np.corrcoef(d[48:],p[48:])[0,1].round(3),'최대상관 이동 h',int(np.argmax([np.corrcoef(d[60:-12],np.roll(p,k)[60:-12])[0,1] for k in range(-6,7)])-6))
    break
print('바깥 온도가 nosun과 같은가',np.abs(NS[s]['Tout']-E9[s]['Tout']).max())
