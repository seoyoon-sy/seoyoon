"""업로드한 VOLTRA 계단 결과 34개 점검: 이름과 실제 벽이 맞는지 모사기 30벽 모두와 비교."""
import sys; sys.argv=['x']
from common import *
from vread2 import vread744
from an12 import fitb
import re
D='/tmp/claude-0/s/676462878000/scratchpad/beta_zip/x/'
E={k[0]:v for k,v in pd.read_pickle(G+'step/step30_3d_10.pkl').items()}
def wname(f):
    k=f[len('TRY3_Plus_QTest2_'):-4]
    if k in ('GA_0.01','NA_0.04','RA_0.05','RA_0.06'): return {'GA_0.01':'단열재 조절 가등급 0.01','NA_0.04':'단열재 조정 나등급(0.04)','RA_0.05':'단열재 조정 라등급(0.05)','RA_0.06':'단열재 조정 라등급(0.06)'}[k],k[3:]
    a,b=k.split('+'); a2='0.032' if a=='0.32' else a
    return ('결로 방지 단열재 '+b if a2=='0.032' else f'단열재 조정 {a2}+결로 방지 단열재 {b}'),a2
P2={}
for l in ('0.01','0.032','0.04','0.05','0.06'):
    c,a=vread744(D+f'TRY3_Plus_2D_{l}.txt'); P2[l]=a[:,5]; assert len(c)==7
if __name__=='__main__':
    print('2D 열',c)
    for l,p in P2.items():
        w=[s for s in TRAIN if s in E and np.abs(E[s]['Tp']-p).max()<.1]; print('2D',l,'전',p[239],'후',p[743],'모사기와 최대 차이',{s[-12:]:np.abs(E[s]['Tp']-p).max().round(3) for s in w[:2]},'맞는 벽 수',len(w))
    R=[]
    for f in sorted(os.listdir(D)):
        if 'QTest2' not in f: continue
        c,a=vread744(D+f); T=a[:,7::2]; s,l=wname(f); m=np.sort([(np.abs(T-E[x]['T']).max(),x) for x in TRAIN],axis=0) if 0 else sorted((np.abs(T-E[x]['T']).max(),x) for x in TRAIN)
        ok=s in TRAIN; e=E.get(s); v=dict(Tin=e['Tin'],Tout=e['Tout'],Tp=P2[l],T=T); r=RT[s]; tv,bv,rv=fitb(v,r); te,be,re_=fitb(e,r)
        R.append((f[17:-4],s,m[0][1]==s,np.abs(T-e['T']).max(),m[1][0],r,tv,te,bv,be,100*(bv/be-1),rv,np.ptp(T[600:,r]),T[743,r]/T[239,r],a[:,1].max()))
    R=pd.DataFrame(R,columns=['파일','벽','가장 가까운 벽 일치','최대차 ℃','둘째 벽과 차','대표점','τ VOL','τ 모사','β VOL','β 모사','차 %','R2','흔들림','후/전','외부유입']); print(R.drop(columns='벽').round(3).to_string()); print('없는 벽',[s for s in TRAIN if s not in set(R['벽'])]); print('중앙값 β',R['β VOL'].median().round(4),'같은 벽 모사기',R['β 모사'].median().round(4),'τ',R['τ VOL'].median(),R['τ 모사'].median()); print(len(R)); R.to_pickle(O+'vall.pkl'); print(c)
