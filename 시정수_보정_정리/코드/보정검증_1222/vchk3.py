import sys; FN_=sys.argv[1]; sys.argv=['x']
from common import *
from vread import vread
from an12 import fitb
U='/root/.claude/uploads/9f124fab-4a87-5124-9cee-bdee16135aa0/'; s='단열재 조정 0.01+결로 방지 단열재 5'
n2,c2,a2=vread(U+'c4d41e98-TRY3_Plus_2D_0.01.txt'); n3,c3,a3=vread(U+FN_); print(n3,a3.shape); old=np.load(O+'vstep/0.01_5.npz')
e={k[0]:v for k,v in pd.read_pickle(G+'step/step30_3d_10.pkl').items()}[s]; Tp=a2[:744,5]; T=a3[:744,7::2]; Tb=a3[:744,8::2]; print('이전 파일과 최대 차이 ℃',np.abs(T-old['T']).max().round(3))
for h in (0,239,240,241,245,250,260,300,440,743): print(h,'0 mm VOLTRA',T[h,0],'모사기',e['T'][h,0].round(2),'차이',(T[h,0]-e['T'][h,0]).round(2))
print('점별 RMSE',np.sqrt(((T-e['T'])**2).mean(0)).round(3),'최대',np.abs(T-e['T']).max().round(3),'(240, 241 h 제외)',np.abs(np.delete(T-e['T'],[240,241],0)).max().round(3))
v=dict(Tin=e['Tin'],Tout=e['Tout'],Tp=Tp,T=T)
for lab,x in (('VOLTRA',v),('모사기',e),('이전 VOLTRA',dict(v,T=old['T']))): t,b,r=fitb(x,0); q=(x['Tp']-x['T'][:,0])/20; print(lab,'β',round(b,4),'τ_i',t,'R²',round(r,4),'정상상태 비율',q[600:744].mean().round(4))
print('흔들림 600 h 이후',np.ptp(T[600:,0]).round(3),'743/239',(T[743,0]/T[239,0]).round(3),'바깥 유입 열류 최대',a3[:744,1].max()); np.savez(O+'vstep/0.01_5_v2.npz',Tp=Tp,T=T,Tb=Tb)
