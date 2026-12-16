import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
LH=lambda *a: [Line2D([],[],**d) for d in a]
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','font.size':13,'axes.linewidth':0.9})
O='/home/user/seoyoon/논문그림_실내온도18_22/시정수_원리그림/'
win='14h'; I=idx(win); TAU=22
c=VD['test']['Model A']; r=rep_of(c,win)
Ti=c['Tin']; To=c['Tout']; E=emaf(To,TAU); dT=Ti-To; dE=Ti-E; k=dT/dE; dTs=c['Tp']-c['T'][:,r]; dTc=dTs*k
th=pd.date_range('2026-01-01',periods=len(dT),freq='h'); h0,L=WIN[win]
ns=[(th[0]+pd.Timedelta(hours=24*d+h0),th[0]+pd.Timedelta(hours=24*d+h0+L)) for d in range(30)]
msk=np.full(len(dT),np.nan); msk[I.ravel()]=1
mark=8; x0=th[0]+pd.Timedelta(hours=24*(mark-3)+12); x1=th[0]+pd.Timedelta(hours=24*(mark+3)+12); sel=(th>=x0)&(th<=x1)
H=24*9+2  # 1/10 02:00
ex=dict(To=To[H],E=E[H],Ti=Ti[H],dT=dT[H],dE=dE[H],k=k[H],s=dTs[H],sc=dTc[H]); print({a:round(float(b),3) for a,b in ex.items()}, th[H])
nT=dT[I].mean(1); q0=dTs[I].mean(1)/nT; q1=dTc[I].mean(1)/nT; cv=lambda q:q.std()/q.mean(); print('CV',cv(q0),cv(q1))
tn=th[0]+pd.to_timedelta(np.arange(30)*24+h0+(L-1)/2,unit='h')

fig=plt.figure(figsize=(16,21))
gs=fig.add_gridspec(4,2,height_ratios=[1,1,1,0.42],hspace=0.55,wspace=0.16,left=0.06,right=0.98,top=0.89,bottom=0.015)
fig.suptitle('시정수 보정은 이렇게 해요  (Model A 벽, 실내 20 ℃, τ = 22시간)',fontsize=20,fontweight='bold',y=0.99)
fig.text(0.5,0.968,'읽는 순서:  ① → ② → ③ → ④ → ⑤ → ⑥   (왼쪽에서 오른쪽, 위에서 아래)',ha='center',fontsize=14,color='0.3')
COL=['#4472c4','#c00000','#7f6000','#7030a0','#e36c09','#375623']
TT=[('① 밖 온도를 재요','밖 온도는 시간마다 많이 출렁여요.'),
    ('② 벽이 느끼는 밖 온도를 만들어요','벽은 둔해서 지난 하루쯤의 밖 온도를 천천히 따라가요.\n그래서 밖 온도를 "천천히 따라가는 버전"(빨강)으로 만들어요.'),
    ('③ 온도차를 두 개 만들어요','실내온도에서 빼면 온도차가 두 개 생겨요.\n파랑 = 지금 온도차,  빨강 = 벽이 느끼는 온도차'),
    ('④ 나눠서 보정계수 k를 구해요','k = 파랑 ÷ 빨강.   밖이 갑자기 따뜻해지면 k < 1,\n갑자기 추워지면 k > 1, 별일 없으면 k ≈ 1'),
    ('⑤ 표면온도차에 k를 곱해요','밤 시간(회색 띠)만 써요. 굵은 가로선은 밤 14시간 평균이에요.\n이 평균값이 모델에 들어가요.'),
    ('⑥ 밤마다 비율을 보면 고르게 돼요','비율 = 표면온도차 ÷ 실내외온도차 (밤 평균).\n보정 전에는 들쭉날쭉, 보정 후에는 고르게 → 열교 크기를 안정적으로 읽어요.')]
AX=[]
for i in range(6):
    a=fig.add_subplot(gs[i//2,i%2]); AX.append(a)
    a.text(0,1.20,TT[i][0],transform=a.transAxes,fontsize=17,fontweight='bold',color='white',va='bottom',bbox=dict(boxstyle='round,pad=0.35',fc=COL[i],ec='none'))
    a.text(0,1.03,TT[i][1],transform=a.transAxes,fontsize=12.5,va='bottom',linespacing=1.4)
    a.grid(axis='y',color='0.88',lw=0.6)
    if i<5:
        for a_,b_ in ns: a.axvspan(a_,b_,color='0.92',lw=0,zorder=0)
        a.set_xlim(x0,x1); a.xaxis.set_major_locator(mdates.HourLocator(byhour=[0])); a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d'))
        a.axvline(th[H],color='k',ls=':',lw=1)
a=AX[0]; a.plot(th,To,color='#4472c4',lw=1.8); a.set_ylabel('온도 (℃)'); a.set_ylim(-11,11); a.legend(handles=LH(dict(color='#4472c4',lw=1.8,label='밖 온도 (측정)')),loc='lower left',fontsize=11)
a=AX[1]; a.plot(th,To,color='#4472c4',lw=1,alpha=0.6); a.plot(th,E,color='#c00000',lw=3); a.set_ylabel('온도 (℃)'); a.set_ylim(-11,11)
a.legend(handles=LH(dict(color='#4472c4',lw=1,label='밖 온도 (측정)'),dict(color='#c00000',lw=3,label='벽이 느끼는 밖 온도 (계산)')),loc='lower left',fontsize=11)
a=AX[2]; a.plot(th,dT,color='#4472c4',lw=1.8); a.plot(th,dE,color='#c00000',lw=3); a.set_ylabel('온도차 (℃)'); a.set_ylim(8,34)
a.legend(handles=LH(dict(color='#4472c4',lw=1.8,label='지금 온도차 = 실내 - 밖'),dict(color='#c00000',lw=3,label='벽이 느끼는 온도차 = 실내 - 빨강')),loc='upper left',fontsize=11)
a=AX[3]; a.plot(th,k,color='0.75',lw=1.2); a.plot(th,k*msk,color='#7030a0',lw=2.6); a.axhline(1,color='k',lw=0.8); a.set_ylabel('보정계수 k'); a.set_ylim(0.55,1.5)
a.annotate('갑자기 따뜻해진 밤\n→ k 작음',xy=(th[24*9+3],k[24*9+3]),xytext=(th[24*7+4],0.62),fontsize=11.5,arrowprops=dict(arrowstyle='->',lw=1.2))
a.annotate('갑자기 추워진 밤\n→ k 큼',xy=(th[24*10+3],k[24*10+3]),xytext=(th[24*8+14],1.36),fontsize=11.5,arrowprops=dict(arrowstyle='->',lw=1.2))
a=AX[4]; a.plot(th,dTs*msk,color='0.45',lw=1.6); a.plot(th,dTc*msk,color='#e36c09',lw=2.2)
for d in range(30):
    a0,b0=ns[d]; a.hlines(dTs[I[d]].mean(),a0,b0,color='0.3',lw=4,alpha=0.85); a.hlines(dTc[I[d]].mean(),a0,b0,color='#c55a11',lw=4,alpha=0.85)
a.set_ylabel('표면온도차 (℃)'); a.set_ylim(1.5,6.2); a.legend(handles=LH(dict(color='0.45',lw=2,label='보정 전 (측정 그대로)'),dict(color='#e36c09',lw=2.2,label='보정 후 (× k)')),loc='upper left',fontsize=11)
a=AX[5]; a.plot(tn,q0,'s-',color='0.45',ms=6,lw=1.2); a.plot(tn,q1,'o-',color='#e36c09',ms=6,lw=1.6)
a.set_xlim(th[0],th[-1]); a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,6,11,16,21,26,31])); a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d'))
a.axvline(tn[mark],color='k',ls=':',lw=1); a.set_ylabel('비율 (밤 평균)'); a.set_ylim(0.11,0.27)
a.legend([f'보정 전 (흔들림 CV = {cv(q0):.3f})',f'보정 후 (흔들림 CV = {cv(q1):.3f})'],loc='upper right',fontsize=11)
# example box
ax=fig.add_subplot(gs[3,:]); ax.axis('off')
ax.text(0,1.12,'예시 계산: 1/10 새벽 2시 (위 그림의 검은 점선)',fontsize=17,fontweight='bold',va='top',color='white',bbox=dict(boxstyle='round,pad=0.35',fc='0.3',ec='none'),transform=ax.transAxes)
lines=[('①','밖 온도 (측정)',f'{ex["To"]:.1f} ℃'),
       ('②','벽이 느끼는 밖 온도 (계산)',f'{ex["E"]:.1f} ℃   ← 밖이 갑자기 따뜻해졌는데, 벽은 아직 덜 따라왔어요'),
       ('③','지금 온도차 = 실내 - 밖',f'{ex["Ti"]:.1f} - ({ex["To"]:.1f}) = {ex["dT"]:.1f} ℃'),
       ('③','벽이 느끼는 온도차 = 실내 - 벽이 느끼는 밖',f'{ex["Ti"]:.1f} - ({ex["E"]:.1f}) = {ex["dE"]:.1f} ℃'),
       ('④','보정계수 k = 지금 온도차 ÷ 벽이 느끼는 온도차',f'{ex["dT"]:.1f} ÷ {ex["dE"]:.1f} = {ex["k"]:.2f}'),
       ('⑤','보정된 표면온도차 = 표면온도차 × k',f'{ex["s"]:.2f} × {ex["k"]:.2f} = {ex["sc"]:.2f} ℃   ← 지금 온도차에 맞는 크기로 바꿔 줬어요')]
for j,(n,a_,b_) in enumerate(lines):
    y=0.78-j*0.155
    ax.text(0.01,y,n,fontsize=15,fontweight='bold',transform=ax.transAxes,va='center',color=COL['①②③④⑤'.index(n)])
    ax.text(0.04,y,a_,fontsize=14,transform=ax.transAxes,va='center'); ax.text(0.42,y,b_,fontsize=14,transform=ax.transAxes,va='center')
fig.savefig(O+'시정수_보정과정_쉬운설명.png',dpi=200); plt.close(fig)
