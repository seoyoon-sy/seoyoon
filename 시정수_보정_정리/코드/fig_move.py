"""τ 보정이 실제로 무엇을 움직이는지: VOLTRA 20 ℃ 학습 30벽, 30일.
(a) 외기온과 보정 외기온(τ 22 h, 벽별 τ 범위 18~44 h) (b) 보정계수 k (c) 대표 벽의 야간 비율 (d) 30벽 야간 비율(벽 평균으로 나눔) 보정 전후."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','axes.linewidth':0.9,'font.size':13})
win='14h'; I=np.array(idx(win)); B='#257de0'; GR='#8c8c8c'; TX='#191919'
TV={s:pick(VD['normal'][s],win) for s in TRAIN}
def night(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return dTs[I].mean(1)/dT[I].mean(1)
REP='단열재 조정 나등급(0.04)'; c=VD['normal'][REP]; h=np.arange(len(c['Tout']))/24
O='/home/user/seoyoon/시정수_보정_정리/그림_원리/'
fig=plt.figure(figsize=(12,13)); gs=fig.add_gridspec(4,2,height_ratios=[1,0.8,0.9,1.1],hspace=0.42,wspace=0.12)
def shade(ax):
    for n in range(30): ax.axvspan(I[n,0]/24,(I[n,-1]+1)/24,color='#eeeeee',lw=0,zorder=0)
# (a)
ax=fig.add_subplot(gs[0,:]); shade(ax)
lo=emaf(c['Tout'],18); hi=emaf(c['Tout'],44)
ax.fill_between(h,np.minimum(lo,hi),np.maximum(lo,hi),color=B,alpha=0.18,lw=0,label='Wall-specific τ range (18–44 h)')
ax.plot(h,c['Tout'],color=GR,lw=1.2,label='Outdoor air T$_o$')
ax.plot(h,emaf(c['Tout'],22),color=B,lw=2,label='Effective outdoor T$_{o,eff}$ (τ = 22 h)')
ax.set_ylabel('Temperature (°C)'); ax.set_xlim(0,31); ax.set_ylim(-14,16); ax.legend(loc='upper left',fontsize=11,frameon=False,ncol=3)
ax.set_title('(a) What the wall "feels": delayed and smoothed outdoor temperature',loc='left',fontsize=13,color=TX)
# (b)
ax=fig.add_subplot(gs[1,:]); shade(ax)
k=lambda t:(c['Tin']-c['Tout'])/(c['Tin']-emaf(c['Tout'],t))
ax.fill_between(h,np.minimum(k(18),k(44)),np.maximum(k(18),k(44)),color=B,alpha=0.18,lw=0)
ax.plot(h,k(22),color=B,lw=1.6); ax.axhline(1,color=GR,lw=1,ls='--')
ax.set_ylabel('k'); ax.set_xlim(0,31); ax.set_xlabel('Day')
ax.set_title('(b) Correction factor k = (T$_i$ − T$_o$)/(T$_i$ − T$_{o,eff}$)   (gray bands: 14 h nights)',loc='left',fontsize=13,color=TX)
# (c)
ax=fig.add_subplot(gs[2,:]); n=np.arange(1,31)
r0=night(c,None); r1=night(c,22); rw=night(c,TV[REP])
cv=lambda r:np.std(r)/np.mean(r)
ax.plot(n,r0/r0.mean(),'o-',color=GR,lw=1.5,ms=5,label=f'No correction (CV {cv(r0):.3f})')
ax.plot(n,r1/r1.mean(),'o-',color=B,lw=2,ms=5,label=f'τ = 22 h (CV {cv(r1):.3f})')
ax.axhline(1,color=TX,lw=0.8)
ax.set_xlim(0.5,30.5); ax.set_ylabel('Night ratio / wall mean'); ax.set_xlabel('Night')
ax.legend(loc='upper left',fontsize=11,frameon=False,ncol=2)
ax.set_title(f'(c) One wall (Ψ = {PSI[REP]:.3f} W/(m·K), own τ = {TV[REP]} h): night ratio ΔT$_s$/ΔT',loc='left',fontsize=13,color=TX)
# (d)
R0=np.array([night(VD['normal'][s],None) for s in TRAIN]); R1=np.array([night(VD['normal'][s],TV[s]) for s in TRAIN]); R2=np.array([night(VD['normal'][s],22) for s in TRAIN])
for j,(R,lab) in enumerate([(R0,'(d) 30 walls, no correction'),(R2,'(e) 30 walls, τ = 22 h')]):
    ax=fig.add_subplot(gs[3,j]); Rn=R/R.mean(1,keepdims=True)
    for row in Rn: ax.plot(n,row,color=GR if j==0 else B,lw=0.7,alpha=0.6)
    ax.axhline(1,color=TX,lw=0.8); ax.set_ylim(0.55,1.6); ax.set_xlim(0.5,30.5); ax.set_xlabel('Night')
    cvs=R.std(1)/R.mean(1); ax.text(0.03,0.05,f'CV median {np.median(cvs):.3f} ({cvs.min():.3f}–{cvs.max():.3f})',transform=ax.transAxes,fontsize=11,color=TX)
    if j==0: ax.set_ylabel('Night ratio / wall mean')
    else: ax.set_yticklabels([])
    ax.set_title(lab,loc='left',fontsize=13,color=TX)
fig.savefig(O+'τ22_보정이_움직이는_것.png',dpi=200,bbox_inches='tight')
cvw=R1.std(1)/R1.mean(1); cv2=R2.std(1)/R2.mean(1); cv0=R0.std(1)/R0.mean(1)
print('CV 중앙값 없음/22/벽별',np.median(cv0).round(3),np.median(cv2).round(3),np.median(cvw).round(3))
print('대표벽 CV',cv(r0).round(3),cv(r1).round(3),cv(rw).round(3))
print('k 22 범위',k(22).min().round(2),k(22).max().round(2),'야간 k 22',k(22)[I].min().round(2),k(22)[I].max().round(2))
print('To-To_eff 22 최대 차', np.abs(c['Tout']-emaf(c['Tout'],22)).max().round(1), '18 vs 44 최대 차',np.abs(lo-hi).max().round(2),'22 vs 18',np.abs(emaf(c['Tout'],22)-lo).max().round(2),'22 vs 44',np.abs(emaf(c['Tout'],22)-hi).max().round(2))
c0=np.corrcoef(R0/R0.mean(1,keepdims=True)); c2=np.corrcoef(R2/R2.mean(1,keepdims=True)); iu=np.triu_indices(30,1)
print('벽 사이 밤 패턴 상관 중앙값 없음/22',np.median(c0[iu]).round(3),np.median(c2[iu]).round(3))
