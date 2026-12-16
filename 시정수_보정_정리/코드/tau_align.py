import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'font.size':13})
win='14h'; I=idx(win); s=[x for x in TRAIN if x.endswith('1.6')][0]; c=VD['normal'][s]
t=pick(c,win); r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; E=emaf(c['Tout'],t)
k=dT/(c['Tin']-E); dTc=dTs*k
nT=dT[I].mean(1); nS=dTs[I].mean(1); nC=dTc[I].mean(1); q0=nS/nT; q1=nC/nT
cv=lambda q:q.std()/q.mean(); print(s,t,cv(q0),cv(q1))
th=pd.date_range('2026-01-01',periods=len(dT),freq='h'); h0,L=WIN[win]; tn=th[0]+pd.to_timedelta(np.arange(30)*24+h0+(L-1)/2,unit='h')
fig,ax=plt.subplots(4,1,figsize=(12,15),sharex=True); fig.subplots_adjust(hspace=0.42,left=0.09,right=0.9,top=0.935,bottom=0.05)
a=ax[0]; a.plot(th,c['Tout'],color='#4472c4',lw=1,label='외기 (측정값)'); a.plot(th,E,color='#c00000',lw=2,label=f'늦춘 외기 (시정수 {t} h)')
a.set_ylabel('온도 (℃)'); a.legend(loc='upper right',fontsize=11); a.set_title('① 외기와 늦춘 외기: 빨간 선이 파란 선을 늦고 부드럽게 따라감',loc='left')
for i,(a,S,lab,col) in enumerate([(ax[1],nS,'ΔTs (보정 전)','#7f7f7f'),(ax[2],nC,'ΔTs (보정 후)','#e36c09')]):
    a.plot(tn,nT,'o-',color='#4472c4',ms=5,label='ΔT = 실내 - 외기 (밤평균)'); a.set_ylabel('ΔT (℃)',color='#4472c4')
    b=a.twinx(); b.plot(tn,S,'s-',color=col,ms=5,label=lab); b.set_ylabel('ΔTs (℃)',color=col)
    lo,hi=a.get_ylim(); m=(S/nT).mean(); b.set_ylim(lo*m,hi*m)
    a.set_title(['② 보정 전: 회색(ΔTs)이 파란색(ΔT)보다 늦게, 덜 움직임','③ 보정 후: 주황색(ΔTs)이 파란색(ΔT)과 같이 움직임'][i],loc='left')
    h1,l1=a.get_legend_handles_labels(); h2,l2=b.get_legend_handles_labels(); a.legend(h1+h2,l1+l2,loc='upper right',fontsize=11)
a=ax[3]; a.plot(tn,q0,'s-',color='#7f7f7f',label=f'보정 전 (변동계수 {cv(q0):.3f})'); a.plot(tn,q1,'s-',color='#e36c09',label=f'보정 후 (변동계수 {cv(q1):.3f})')
a.set_ylabel('ΔTs ÷ ΔT'); a.legend(loc='upper right',fontsize=11); a.set_title('④ 밤마다 비율: 보정 후 평평해짐 (평평할수록 모델이 Ψ를 일정하게 예측)',loc='left')
a.set_xlim(th[0],th[-1]); a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,4,7,10,13,16,19,22,25,28,31])); a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d'))
fig.suptitle(f'시정수 보정이 맞춰 주는 것 (VOLTRA 실내 20 ℃ 고정, 벽: 결로 방지 단열재 1.6, Ψ = {PSI[s]:.3f})',fontsize=14)
fig.savefig('/home/user/seoyoon/논문그림_실내온도18_22/시정수_무엇을_맞추나.png',dpi=200)
