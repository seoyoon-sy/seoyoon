"""처음 고찰을 시작한 그림의 벽(Ψ 0.748)에서 밤별 예측이 τ로 얼마나 덜 출렁이는지. 학습 VOLTRA 20 ℃ 30벽, 그 벽은 LOCO로 빼고 학습.
시험 VOLTRA 비난방 시나리오(밤 30개). τ 없음 / 22 h / 벽별(같은 벽 20 ℃ 30일). 30벽 전체 요약도 출력."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','axes.linewidth':0.9,'font.size':13})
win='14h'; I=idx(win); TV={s:pick(VD['normal'][s],win) for s in TRAIN}
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
W=min(TRAIN,key=lambda s:abs(PSI[s]-0.748)); print('벽',W,PSI[W],'τ',TV[W])
SET=[('No τ','#8c8c8c',lambda s:None),('τ = 22 h','#257de0',lambda s:22),('Wall-specific τ','#f47230',lambda s:TV[s])]
P={}; rows=[]
for name in ['RF','KNN3']:
  for lab,col,tf in SET:
    FN={s:F(VD['normal'][s],tf(s)) for s in TRAIN}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        p=m.predict(F(VD['nh'][s],tf(s))); P[(name,lab,s)]=p
        st=p[3:]; rows.append((name,lab,s,st.std(),st.max()-st.min(),np.abs(st-PSI[s]).max(),st.mean()-PSI[s]))
R=pd.DataFrame(rows,columns=['모델','τ','벽','안정 표준편차','안정 최대-최소','안정 최대 오차','안정 평균차이'])
print(R[R.벽==W].round(3).to_string())
print(R.groupby(['모델','τ'])[['안정 표준편차','안정 최대-최소','안정 최대 오차']].median().round(3).to_string())
O='/home/user/seoyoon/시정수_보정_정리/그림_원리/'
c=VD['nh'][W]; n=np.arange(1,31)
fig,axs=plt.subplots(2,1,figsize=(12,8),sharex=True,gridspec_kw={'hspace':0.25})
for ax,name,tt in zip(axs,['RF','KNN3'],['Random forest','KNN (k = 3)']):
    ax.axvspan(0.5,2.5,color='#e6e6e6',lw=0); ax.axvspan(2.5,3.5,color='#fbe3d6',lw=0)
    ax.axhline(PSI[W],color='#191919',lw=1.2,label=f'True Ψ = {PSI[W]:.3f}')
    for lab,col,_ in SET:
        p=P[(name,lab,W)]; s=R[(R.모델==name)&(R.τ==lab)&(R.벽==W)].iloc[0]
        ax.plot(n,p,'o-',color=col,lw=2 if lab!='No τ' else 1.6,ms=6,label=f'{lab} (stabilized SD {s["안정 표준편차"]:.3f})')
    ax.set_ylim(0.5,0.9); ax.set_xlim(0.5,30.5); ax.set_ylabel('Predicted Ψ (W/(m·K))')
    ax.set_title(tt+'   (gray: non heating, nights 1–2; pink: heating start, night 3; white: stabilized heating)',loc='left',fontsize=12)
    ax.legend(loc='lower right',fontsize=11,frameon=False,ncol=2)
axs[1].set_xlabel('Night (VOLTRA non-heating scenario)')
fig.savefig(O+'벽0748_밤별예측_τ비교.png',dpi=200,bbox_inches='tight')
R.to_excel(O+'벽별_안정난방_예측흔들림.xlsx',index=False)
