"""전체 벽에서 표면온도차 ΔTs와 실내외 온도차의 변동 시점이 τ로 얼마나 맞아지는지. VOLTRA 20 ℃ 학습 30벽 + 독립 10벽, 시간별 744 h.
ΔTs(t)와 구동 온도차(t − L)의 피어슨 r을 지연 L = 0~36 h에서 계산. 구동 온도차: (1) Ti − To (보정 없음) (2) Ti − To_eff(22 h) (3) Ti − To_eff(벽별 τ)."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','axes.linewidth':0.9,'font.size':13})
win='14h'; L=np.arange(0,37); B='#257de0'; GR='#8c8c8c'; OR='#f47230'
def rlag(y,x):
    return np.array([np.corrcoef(y[l:],x[:len(x)-l])[0,1] for l in L])
WALLS=[('train',s,VD['normal'][s]) for s in TRAIN]+[('test',s,VD['test'][s]) for s in TEST]
rows=[]; CUR={}
for g,s,c in WALLS:
    r=rep_of(c,win); dTs=c['Tp']-c['T'][:,r]; tw=pick(c,win)
    for lab,x in [('보정 없음',c['Tin']-c['Tout']),('τ 22 h',c['Tin']-emaf(c['Tout'],22)),('벽별 τ',c['Tin']-emaf(c['Tout'],tw))]:
        rr=rlag(dTs,x); CUR[(s,lab)]=rr; rows.append((g,s,lab,tw,rr[0],L[rr.argmax()],rr.max()))
R=pd.DataFrame(rows,columns=['구분','벽','구동온도차','벽별τ','r(지연 0)','최적 지연(h)','최대 r'])
print(R.groupby(['구분','구동온도차'])[['r(지연 0)','최적 지연(h)','최대 r']].agg(['median','min','max']).round(3).to_string())
O='/home/user/seoyoon/시정수_보정_정리/그림_원리/'
R.to_excel(O+'변동시점_지연상관_전체벽.xlsx',index=False)
fig,axs=plt.subplots(1,2,figsize=(13,5),gridspec_kw={'wspace':0.25})
ax=axs[0]
for lab,col in [('보정 없음',GR),('τ 22 h',B)]:
    for _,s,_ in WALLS: ax.plot(L,CUR[(s,lab)],color=col,lw=0.6,alpha=0.5)
ax.plot([],[],color=GR,lw=2,label='T$_i$ − T$_o$ (no correction)'); ax.plot([],[],color=B,lw=2,label='T$_i$ − T$_{o,eff}$ (τ = 22 h)')
ax.set_xlabel('Lag L (h): ΔT$_s$(t) vs driving ΔT(t − L)'); ax.set_ylabel('Pearson r (hourly, 744 h)'); ax.set_xlim(0,36); ax.set_ylim(0,1)
ax.legend(loc='lower right',frameon=False,fontsize=11); ax.set_title('(a) Correlation vs lag, 40 VOLTRA walls (20 °C)',loc='left',fontsize=13)
ax=axs[1]
x0=R[R.구동온도차=='보정 없음']; x1=R[R.구동온도차=='τ 22 h']
ax.scatter(x0['최적 지연(h)'],x0['최대 r'],s=40,color=GR,label='No correction',edgecolor='white',lw=0.8)
ax.scatter(x1['최적 지연(h)'],x1['최대 r'],s=40,color=B,label='τ = 22 h',edgecolor='white',lw=0.8)
ax.set_xlabel('Best lag (h)'); ax.set_ylabel('Max Pearson r'); ax.set_xlim(-1,38); ax.set_ylim(0.7,1); ax.axvline(36,color=GR,lw=0.8,ls='--'); ax.text(35.6,0.985,'search limit 36 h',ha='right',va='top',fontsize=10,color='#666666')
ax.legend(loc='lower left',frameon=False,fontsize=11); ax.set_title('(b) Best lag and max r per wall',loc='left',fontsize=13)
fig.savefig(O+'변동시점_지연상관_전체벽.png',dpi=200,bbox_inches='tight')
