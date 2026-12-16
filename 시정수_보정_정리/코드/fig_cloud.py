import os,sys; sys.argv=['x']; sys.path.insert(0,'.')
from zoo import *
from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='NanumGothic'; plt.rcParams['axes.unicode_minus']=False
win='14h'; I=idx(win)
def nights(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return dT[I].mean(1),dTs[I].mean(1)
W=sorted(TRAIN,key=lambda s:PSI[s]); cm=plt.cm.plasma; nm=plt.Normalize(0.3,0.82)
fig,axs=plt.subplots(1,2,figsize=(14,6.2),sharey=True); out=[]
for ax,(t,ttl) in zip(axs,[(None,'보정 전: ΔTs'),(22,'τ 22 h 보정 후: ΔTs × k')]):
    for s in W:
        x,y=nights(VD['normal'][s],t); o=np.argsort(x)
        ax.plot(x[o],y[o],'--',lw=0.8,color=cm(nm(PSI[s])),alpha=.8); ax.scatter(x,y,s=9,color=cm(nm(PSI[s])),zorder=3)
        q=y/x; out.append((ttl,s,PSI[s],q.std()/q.mean()))
    ax.set_title(ttl,fontsize=14); ax.set_xlabel('밤 평균 ΔT = 실내 - 외기 (℃)',fontsize=12); ax.grid(alpha=.3)
axs[0].set_ylabel('밤 평균 표면온도차 (평면 - 열교, ℃)',fontsize=12)
sm=plt.cm.ScalarMappable(norm=nm,cmap=cm); cb=fig.colorbar(sm,ax=axs,pad=0.01); cb.set_label('Ψ (W/(m·K))',fontsize=12)
fig.suptitle('학습 30벽 (VOLTRA 20 ℃), 밤 30개. 점선 = 같은 벽의 밤들을 ΔT 순서로 연결',fontsize=12)
fig.savefig('/home/user/seoyoon/시정수_보정_정리/그림_원리/dT_dTs_분포_보정전후.png',dpi=200,bbox_inches='tight')
D=pd.DataFrame(out,columns=['그림','벽','Ψ','밤비율CV'])
print(D.groupby('그림').밤비율CV.describe()[['min','50%','max']].round(3).to_string())
