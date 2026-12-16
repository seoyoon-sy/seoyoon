import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'font.size':13})
O='/home/user/seoyoon/논문그림_실내온도18_22/VOLTRA20학습_벽별시정수/'
# ---------- 1. 비난방 시나리오에서 ΔT, ΔTs 변화 ----------
win='14h'; I=idx(win); s=[x for x in TRAIN if x.endswith('1.6')][0]; c=VD['nh'][s]
t=pick(c,win); r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; E=emaf(c['Tout'],t); dTc=dTs*dT/(c['Tin']-E)
nT=dT[I].mean(1); nS=dTs[I].mean(1); nC=dTc[I].mean(1); q0=nS/nT; q1=nC/nT; cv=lambda q:q.std()/q.mean()
print('wall',s,'tau',t,'cv',cv(q0),cv(q1),'cv stab',cv(q0[3:]),cv(q1[3:]))
th=pd.date_range('2026-01-01',periods=len(dT),freq='h'); h0,L=WIN[win]; tn=th[0]+pd.to_timedelta(np.arange(30)*24+h0+(L-1)/2,unit='h')
fig,ax=plt.subplots(5,1,figsize=(12,18),sharex=True); fig.subplots_adjust(hspace=0.45,left=0.09,right=0.9,top=0.94,bottom=0.04)
def shade(a):
    a.axvspan(th[0],th[66],color='#e7e6e6',zorder=0); a.axvspan(th[66],th[89],color='#fbe5d6',zorder=0)
for a in ax: shade(a)
a=ax[0]; a.plot(th,c['Tin'],color='#7030a0',lw=1.5,label='실내 (그대로 사용)'); a.plot(th,c['Tout'],color='#4472c4',lw=1,label='외기 (측정)'); a.plot(th,E,color='#c00000',lw=2,label=f'늦춘 외기 (이 벽 시정수 {t} h)')
a.set_ylabel('온도 (℃)'); a.legend(loc='lower right',fontsize=10,ncol=3); a.set_title('① 온도: 회색 = 난방 전, 주황 = 난방 직후, 흰색 = 안정 난방',loc='left')
a=ax[1]; a.plot(tn,nT,'o-',color='#4472c4',ms=5); a.set_ylabel('ΔT (℃)'); a.set_title('② ΔT (첫 번째 입력): 시정수와 상관없이 측정값 그대로, 바뀌지 않음',loc='left')
a=ax[2]; a.plot(tn,nS,'s-',color='#7f7f7f',ms=5,label='ΔTs 보정 전'); a.plot(tn,nC,'s-',color='#e36c09',ms=5,label='ΔTs 보정 후 (두 번째 입력)')
a.set_ylabel('ΔTs (℃)'); a.legend(loc='lower right',fontsize=11); a.set_title('③ ΔTs: 보정 후 값이 바뀜 (외기가 추워지는 중이면 커지고, 풀리는 중이면 작아짐)',loc='left')
a=ax[3]; a.plot(tn,nC/nS,'d-',color='#c00000',ms=5); a.axhline(1,color='k',lw=0.8,ls='--'); a.set_ylabel('보정계수')
a.set_title('④ 밤마다 곱해진 보정계수 (밤평균 기준, 1이면 보정 없음)',loc='left')
a=ax[4]; a.plot(tn,q0,'s-',color='#7f7f7f',label=f'보정 전 (변동계수 {cv(q0):.3f})'); a.plot(tn,q1,'s-',color='#e36c09',label=f'보정 후 (변동계수 {cv(q1):.3f})')
a.set_ylabel('ΔTs ÷ ΔT'); a.legend(loc='upper right',fontsize=11); a.set_title('⑤ 밤마다 비율: 날씨로 인한 흔들림은 줄지만, 난방 직후(주황 구간) 튀는 값은 줄었어도 남음',loc='left')
a.set_xlim(th[0],th[-1]); a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,4,7,10,13,16,19,22,25,28,31])); a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d'))
fig.suptitle(f'비난방 시나리오(VOLTRA)에서 시정수 보정 전후의 ΔT, ΔTs  (벽: 결로 방지 단열재 1.6, Ψ = {PSI[s]:.3f})',fontsize=14)
fig.savefig(O+'시정수_보정전후_dT_dTs_비난방.png',dpi=200); plt.close(fig)
print('night ratio 0-4 raw',q0[:5].round(3),'corr',q1[:5].round(3),'stab mean raw',q0[3:].mean().round(3),'corr',q1[3:].mean().round(3))
# ---------- 2. 잘 맞던/안 맞던 경우 ----------
MOD=[('2차다항','Regression'),('RF','Random forest'),('KNN3','KNN (k = 3)'),('ANN','ANN(MLP)'),('SVR','SVR')]
PH=lambda n: np.where(n<2,'난방 전',np.where(n==2,'난방 직후','안정 난방'))
rows=[]; D={}
for c_,lab in MOD:
    a0=pd.read_pickle(G+f'v20n_{c_}.pkl'); a1=pd.read_pickle(G+f'v20_{c_}.pkl'); a1=a1[(a1.τ=='wall')&(a1.검증=='비난방')]
    d=a0.merge(a1[['벽','밤','예측']],on=['벽','밤'],suffixes=('0','1')); assert len(d)==900
    d['e0']=(d.예측0-d.정답).abs()/d.정답*100; d['e1']=(d.예측1-d.정답).abs()/d.정답*100; d['단계']=PH(d.밤.values)
    d['그룹']=pd.cut(d.e0,[-1,5,10,1e9],labels=['잘 맞던 (오차 5 % 미만)','중간 (5~10 %)','안 맞던 (10 % 이상)'])
    D[lab]=d
    for (g,ph),x in [((g,'전체'),x) for g,x in d.groupby('그룹',observed=True)]+[(('전체',p),x) for p,x in d.groupby('단계')]:
        rows.append((lab,g,ph,len(x),x.e0.mean(),x.e1.mean(),(x.e1<x.e0).mean()*100,(x.e1>x.e0+2).mean()*100))
S=pd.DataFrame(rows,columns=['모델','보정 전 오차 그룹','단계','점 수','보정 전 평균 오차(%)','보정 후 평균 오차(%)','좋아진 비율(%)','2%p 넘게 나빠진 비율(%)']).round(2)
print(S.to_string())
fig,axs=plt.subplots(2,3,figsize=(16,10.5)); fig.subplots_adjust(hspace=0.3,wspace=0.25,left=0.07,right=0.98,top=0.9,bottom=0.08)
col={'난방 전':'#7f7f7f','난방 직후':'#e36c09','안정 난방':'#4472c4'}
for a,(lab,d) in zip(axs.flat,D.items()):
    for p in ['안정 난방','난방 전','난방 직후']:
        x=d[d.단계==p]; a.scatter(x.e0,x.e1,s=10 if p=='안정 난방' else 22,c=col[p],lw=0,alpha=0.6 if p=='안정 난방' else 0.95,label=p)
    a.plot([0,40],[0,40],'k-',lw=1); a.axvline(5,color='0.6',ls=':'); a.axvline(10,color='0.6',ls=':')
    a.set_xlim(0,40); a.set_ylim(0,40); a.set_title(lab); a.grid(color='0.92')
    a.text(0.97,0.03,'선 아래 = 보정 후 좋아짐',transform=a.transAxes,ha='right',fontsize=11)
axs.flat[-1].axis('off'); axs.flat[0].legend(loc='upper left',fontsize=11)
fig.text(0.5,0.02,'보정 전 오차 (τ 없음), |예측 − 정답| ÷ 정답 (%)'.replace('−','-'),ha='center',fontsize=15); fig.text(0.015,0.5,'보정 후 오차 (벽별 τ) (%)',rotation=90,va='center',fontsize=15)
fig.suptitle('밤마다 오차: 시정수 보정 전 vs 후 (VOLTRA 20 ℃만 학습, 입력 2개, 비난방 시나리오 LOCO, 30벽 × 30밤)',fontsize=15)
fig.savefig(O+'시정수_보정전후_밤별오차.png',dpi=200)
S.to_excel(O+'시정수_보정전후_오차그룹.xlsx',index=False)
