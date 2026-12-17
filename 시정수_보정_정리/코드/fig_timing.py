"""변동 시점 맞추기 시계열 그림(첫 번째 패널 형식). VOLTRA 20 ℃, 학습 30벽 + 독립 10벽, 744 h.
ΔTs는 벽마다 (30일 평균 ΔT / 30일 평균 ΔTs)를 곱해 ΔT와 같은 크기로 맞춤(모양과 시점만 비교). 보정 없음 Ti−To vs 늦춘 외기 Ti−To,eff(22 h)."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','axes.linewidth':0.9,'font.size':12})
win='14h'; GR='#8c8c8c'; RD='#c00000'; BL='#257de0'
WALLS=[VD['normal'][s] for s in TRAIN]+[VD['test'][s] for s in TEST]
c0=WALLS[0]; t=np.arange(744)/24
dT=c0['Tin']-c0['Tout']; dTe=c0['Tin']-emaf(c0['Tout'],22)
S=[]
for c in WALLS:
    r=rep_of(c,win); x=c['Tp']-c['T'][:,r]; S.append(x*(dT.mean()/x.mean()))
S=np.array(S)
R=pd.read_excel('/home/user/seoyoon/시정수_보정_정리/그림_원리/변동시점_지연상관_전체벽.xlsx')
med=R.groupby('구동온도차')[['r(지연 0)','최적 지연(h)']].median()
fig,axs=plt.subplots(3,1,figsize=(13,12),gridspec_kw={'hspace':0.45,'height_ratios':[1,1,1]})
def draw(ax,lo,hi,drv,lab,col,title):
    m=(t>=lo)&(t<hi)
    for x in S: ax.plot(t[m],x[m],color=BL,lw=0.6,alpha=0.35)
    ax.plot([],[],color=BL,lw=2,label='ΔTs (40벽, ΔT 크기로 맞춤)')
    ax.plot(t[m],drv[m],color=col,lw=2.2,label=lab)
    ax.set_xlim(lo,hi); ax.set_ylabel('온도차 (℃)'); ax.set_title(title,loc='left',fontsize=13)
    ax.legend(loc='upper left',fontsize=10.5,frameon=True,ncol=2)
a=med.loc['보정 없음']; b=med.loc['τ 22 h']
draw(axs[0],0,31,dT,'ΔT = Ti - To (보정 없음)',GR,f'① 보정 없음: ΔTs가 ΔT보다 늦게 움직임 (같은 시각 r {a["r(지연 0)"]:.2f}, 가장 잘 맞는 지연 {a["최적 지연(h)"]:.0f} h, 40벽 중앙값)')
draw(axs[1],0,31,dTe,'Ti - To,eff (늦춘 외기, τ = 22 h)',RD,f'② τ 22 h: ΔTs와 늦춘 외기 온도차가 같이 움직임 (같은 시각 r {b["r(지연 0)"]:.2f}, 지연 {b["최적 지연(h)"]:.0f} h)')
ax=axs[2]; lo,hi=8,14; m=(t>=lo)&(t<hi)
for x in S: ax.plot(t[m],x[m],color=BL,lw=0.6,alpha=0.35)
ax.plot([],[],color=BL,lw=2,label='ΔTs (40벽)')
ax.plot(t[m],dT[m],color=GR,lw=2,label='Ti - To (보정 없음)'); ax.plot(t[m],dTe[m],color=RD,lw=2.2,label='Ti - To,eff (τ 22 h)')
ax.set_xlim(lo,hi); ax.set_ylim(10,35); ax.set_ylabel('온도차 (℃)'); ax.set_xlabel('일'); ax.legend(loc='upper left',fontsize=10.5,ncol=3)
ax.set_title('③ 확대 (8~14일): 회색 선의 골과 봉우리는 파란 선보다 먼저 오고, 빨간 선은 파란 선과 거의 같은 시각',loc='left',fontsize=13)
for a_ in axs[:2]: a_.set_xlabel('일')
fig.suptitle('표면온도차 ΔTs와 실내외 온도차의 변동 시점 (VOLTRA 실내 20 ℃, 학습 30벽 + 독립 10벽, 시간별)',fontsize=13.5,y=0.93)
fig.savefig('/home/user/seoyoon/시정수_보정_정리/그림_원리/변동시점_시계열_전체벽.png',dpi=200,bbox_inches='tight')
