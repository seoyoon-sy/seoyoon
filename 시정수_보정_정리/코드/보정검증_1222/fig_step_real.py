"""VOLTRA 실내 10->20 ℃ 계단 결과(0.01+5)로 그린 β 개념 그림, 모사기 30벽의 튐 크기와 시각."""
import sys; sys.argv=['x']
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from an12 import *
R='/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/'; s='단열재 조정 0.01+결로 방지 단열재 5'
z=pd.read_pickle('../step/step30_3d_10.pkl'); W=[]
for k,c in z.items():
    w=k[0] if isinstance(k,tuple) else k
    if w not in RT: continue
    d=c['Tp']-c['T'][:,RT[w]]; ss=d[600:744].mean(); r=d/ss; p=240+int(np.argmax(r[240:440])); W.append((w,d[239]/ss,r[240],r[p],p-239,[h for h in range(p,744) if r[h]<1.05][0]-239))
W=pd.DataFrame(W,columns=['벽','전/정상','첫 시간 비','최대 비','최대 시각 h','5% 안 h']); print(len(W)); print(W.describe().round(3).to_string())
a=pd.read_csv(R+'VOLTRA_계단_10_20/'+s+'.csv').values; b=pd.read_csv(R+'VOLTRA_계단_10_20/비열교부_단열재 조정 0.01.csv').values
Tp,Tb=b[:,1],a[:,1+RT[s]]; print('열', RT[s],'정상',Tp[600:740].mean().round(2),Tb[600:740].mean().round(2),'전',Tp[239-1+0],Tb[238]); i0=int(np.where(b[:,0]==239)[0][0]); t=b[:,0]-239; d=Tp-Tb; ss=d[600:740].mean(); m=(t>=-12)&(t<=96)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
f,(x,y)=plt.subplots(2,1,figsize=(6.4,6.6),sharex=True,gridspec_kw=dict(hspace=.28)); B_,O_='#2878bd','#d27c32'
x.plot([-12,0,0,96],[10,10,20,20],'--',c='#666',lw=1.5); x.plot(t[m],Tp[m],c=B_,lw=2); x.plot(t[m],Tb[m],c=O_,lw=2); x.set_ylim(6,22); x.set_ylabel('Temperature (°C)'); x.set_title('(a) Surface temperature response',loc='left',fontsize=11,fontweight='bold')
x.text(95,20.4,'Indoor air',ha='right'); x.text(95,18.6,r'Plain wall surface, $T_{s,NTB}$',ha='right',va='center'); x.text(95,14.3,r'Thermal bridge surface, $T_{s,TB}$',ha='right',va='center')
q=int(np.argmax(d[i0:i0+200]))+i0; h=i0+12; x.annotate('',(12,Tp[h]),(12,Tb[h]),arrowprops=dict(arrowstyle='<->',color='#333')); x.text(13.5,(Tp[h]+Tb[h])/2,r'$\Delta T_s(t)$',va='center')
y.fill_between(t[m],ss,d[m],where=d[m]>=ss,color=O_,alpha=.18,lw=0,interpolate=True); y.plot([0,96],[ss,ss],'--',c='#666',lw=1.3); y.plot(t[m],d[m],c=B_,lw=2); y.set_ylim(0,7); y.set_ylabel(r'$\Delta T_s$ (°C)'); y.set_xlabel('Time after indoor temperature rise (h)'); y.set_title(r'(b) Surface temperature difference, $\Delta T_s = T_{s,NTB}-T_{s,TB}$',loc='left',fontsize=11,fontweight='bold')
y.text(95,ss-.2,r'Steady-state $\Delta T_s$'+f' = {ss:.1f} °C',ha='right',va='top'); y.text(22,5.55,'Transient deviation'); y.text(-11,d[i0]-.2,f'{d[i0]:.1f} °C',va='top')
for g in (x,y): g.axvline(0,c='#999',lw=1,ls=':'); g.grid(axis='y',c='#ececec'); g.set_axisbelow(True); g.set_xticks(range(-12,97,12)); g.set_xlim(-12,96)
f.savefig(R+'그림_실내온도계단_개념_VOLTRA.png',dpi=300,bbox_inches='tight',facecolor='w'); f.savefig(R+'그림_실내온도계단_개념_VOLTRA.svg',bbox_inches='tight')
print('최대',d[q].round(2),'시각',t[q],'비',(d[q]/ss).round(2))
