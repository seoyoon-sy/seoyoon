"""외기 시정수 산정 과정(1~3단계) 그림. 값은 tau_steps.py."""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
P=pd.read_pickle('tau_steps.pkl'); s,TS,C,R0,best,R,To,I=[P[k] for k in ('s','TS','C','R0','best','ratio','To','I')]
nm={f.name for f in fm.fontManager.ttflist}; F=[x for x in ('Arial','Liberation Sans','DejaVu Sans') if x in nm][0]
plt.rcParams.update({'font.family':F,'font.size':11,'mathtext.fontset':'custom','mathtext.rm':F,'mathtext.it':F+':italic','mathtext.bf':F+':bold','axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.titlesize':12,'axes.titleweight':'bold','axes.titlelocation':'left'})
BL,OR,GN,PU,GY='#2878bd','#d27c32','#1f9e77','#7b5ea7','#777777'; TC={4:GN,20:OR,96:PU}; LS={4:(0,(4,1.5)),20:'-',96:(0,(1.2,1.2))}
def ema(x,t):
    a=1-np.exp(-1/t); y=np.empty(len(x)); y[0]=x[0]
    for k in range(1,len(x)): y[k]=a*x[k]+(1-a)*y[k-1]
    return y
from common import emaf; EM={t:emaf(To,t) for t in TC}
fig=plt.figure(figsize=(14,14.2)); gs=fig.add_gridspec(3,12,left=.06,right=.985,top=.905,bottom=.045,hspace=.86,wspace=2.2)
def step(row,t,eq):
    y=gs[row,0].get_position(fig).y1; fig.text(.012,y+.074,t,fontsize=14.5,fontweight='bold',va='center'); fig.text(.012,y+.046,eq,fontsize=12,va='center',color='#333')
step(0,r'Step 1.  Assume a time constant and compute the outdoor history average',r'$T_{o,avg}(t)=a\,T_o(t)+(1-a)\,T_{o,avg}(t-1),\qquad a=1-e^{-1/\tau}$')
step(1,r'Step 2.  Correct $\bf{\Delta}$T$_\mathbf{s}$ and check whether the ratio stays the same every night',r'$\Delta T_{s,corr}=\Delta T_s\times\dfrac{T_i-T_o}{T_i-T_{o,avg}},\qquad$ ratio = nightly mean of $\Delta T_{s,corr}$ / nightly mean of $(T_i-T_o)$   (18:00–07:00)')
step(2,r'Step 3.  Select the time constant with the smallest variation, then repeat for 30 walls',r'Variation (%) = standard deviation / mean of the 30 nightly ratios $\times$ 100.   $\Psi$ is not used in this selection.')
# (a) 지난 시간의 비중
ax=fig.add_subplot(gs[0,:4]); k=np.arange(0,97)
for t in TC: ax.plot(k,np.exp(-k/t),color=TC[t],ls=LS[t],lw=2.2)
ax.text(10.5,.12,r'$\tau$ = 4 h',ha='left'); ax.text(27,.31,r'$\tau$ = 20 h'); ax.text(52,.65,r'$\tau$ = 96 h')
ax.set(title='(a) How long past outdoor air counts',xlabel='Hours before now (h)',ylabel='Relative weight (–)',xlim=(0,96),ylim=(0,1.05),xticks=range(0,97,24))
# (b) 이력 평균, 1월 6~11일
ax=fig.add_subplot(gs[0,4:]); h=np.arange(120,265); x=h-120
for n in range(30):
    a,b=I[n][0],I[n][-1]
    if a>=120 and b<=264: ax.axvspan(a-120,b-120,color='#eceff2',lw=0,zorder=0); ax.text((a+b)/2-120,12.5,f'Night {n+1}' if n+1 in (7,9) else str(n+1),ha='center',va='center',fontsize=10.5,fontweight='bold' if n+1 in (7,9) else 'normal',color='#222' if n+1 in (7,9) else GY)
ax.plot(x,To[h],color=BL,lw=1.6,label=r'Outdoor air, $T_o$')
for t in TC: ax.plot(x,EM[t][h],color=TC[t],ls=LS[t],lw=2.6 if t==20 else 2,label=rf'$T_{{o,avg}}$, $\tau$ = {t} h')
ax.set(title='(b) History averages for three candidate time constants (January 6–11)',xlabel='Time (h)',ylabel='Temperature (°C)',xlim=(0,144),ylim=(-9.5,13.5),xticks=range(0,145,24)); ax.legend(frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.19),fontsize=10.5,handlelength=2.6)
# (c)~(f) 밤마다 비율
N=np.arange(1,31)
for j,(t,tt) in enumerate(((None,'(c) No correction'),(4,r'(d) $\bf{\tau}$ = 4 h: too short'),(20,r'(e) $\bf{\tau}$ = 20 h: selected'),(96,r'(f) $\bf{\tau}$ = 96 h: too long'))):
    ax=fig.add_subplot(gs[1,3*j:3*j+3]); r=R[t] if t!=20 else R[20]; m=r.mean(); sd=r.std(); c=BL if t is None else TC[t]
    ax.axhspan(m-sd,m+sd,color=c,alpha=.13,lw=0); ax.axhline(m,color=GY,lw=1,ls='--'); ax.plot(N,r,'o',color=c,ms=5.5,mec='white',mew=.6)
    for n,yt in ((9,.273 if t in (None,4) else .245),(7,.128)): ax.plot(n,r[n-1],'o',ms=10,mfc='none',mec='#222',mew=1.2); ax.annotate(f'Night {n}: {r[n-1]:.3f}',(n,r[n-1]),(12.5,yt),fontsize=10.5,va='center',arrowprops=dict(arrowstyle='-',color=GY,lw=.8,shrinkA=2,shrinkB=6))
    ax.text(.97,.045,f'Variation = {100*sd/m:.1f} %',transform=ax.transAxes,ha='right',fontsize=11.5,fontweight='bold'); ax.set(title=tt,xlabel='Night',xlim=(0,31),ylim=(.105,.285),xticks=(1,10,20,30),yticks=(.12,.16,.20,.24,.28)); 
    if j==0: ax.set_ylabel(r'$\Delta T_{s,corr}$ / $\Delta T$ (–)')
    else: ax.tick_params(labelleft=False)
# (g) 이 벽
ax=fig.add_subplot(gs[2,:4]); ax.plot(TS,C[s],color='#444',lw=1.6,marker='o',ms=3); ax.axhline(R0[s],color=BL,ls='--',lw=1.5); ax.text(119,R0[s]+.25,f'No correction: {R0[s]:.1f} %',ha='right',va='bottom',fontsize=10.5)
for t,dx,dy,ha in ((4,4,.35,'left'),(20,0,-1.15,'center'),(96,0,-1.25,'center')): v=C[s][TS.index(t)]; ax.plot(t,v,'o',ms=9,color=TC[t],mec='white',mew=.8,zorder=5); ax.text(t+dx,v+dy,(f'{t} h: {v:.1f} %' if t!=20 else f'Smallest: {t} h, {v:.1f} %'),ha=ha,va='center',fontsize=10.5) if t!=20 else ax.text(t-6,v+dy,f'Smallest: {t} h, {v:.1f} %',ha='left',va='center',fontsize=10.5,fontweight='bold')
ax.set(title='(g) One wall: 59 candidates tested',xlabel=r'Candidate time constant, $\tau$ (h)',ylabel='Night-to-night variation (%)',xlim=(0,122),ylim=(3.5,18.5),xticks=range(0,121,20))
# (h) 30벽
ax=fig.add_subplot(gs[2,4:8])
for w in C: ax.plot(TS,C[w],color='#9aa7b3',lw=.9,alpha=.8)
from collections import Counter
for w in C: ax.plot(best[w],C[w].min(),'o',color=OR,ms=5,mec='none',zorder=5)
ax.plot([],[],color='#9aa7b3',lw=1.4,label='Each wall'); ax.plot([],[],'o',color=OR,ms=6,label='Smallest variation of each wall'); ax.legend(frameon=False,loc='upper right',fontsize=10.5)
ax.set(title='(h) Same test for 30 training walls',xlabel=r'Candidate time constant, $\tau$ (h)',ylabel='Night-to-night variation (%)',xlim=(0,122),ylim=(3.5,18.5),xticks=range(0,121,20))
# (i) 중앙값
ax=fig.add_subplot(gs[2,8:]); b=Counter(best.values()); ax.bar(list(b),list(b.values()),width=1.6,color=OR); md=np.median(list(best.values())); ax.axvline(md,color='#222',ls='--',lw=1.6); ax.text(md+1.2,12.3,f'Median: {md:.0f} h\n(used for all walls)',va='center',fontsize=11,fontweight='bold')
ax.set(title='(i) Selected time constants of 30 walls',xlabel='Selected time constant (h)',ylabel='Number of walls',xlim=(16,46),ylim=(0,13.5),xticks=range(18,47,4),yticks=range(0,13,3))
O2='/home/user/seoyoon/시정수_보정_정리/결과_논문그림/외기시정수_산정과정/'; import os; os.makedirs(O2,exist_ok=True)
for e in ('png','svg'): fig.savefig(O2+'Fig_Outdoor_time_constant_steps.'+e,dpi=220)
assert md==22 and len(TS)==59 and best[s]==20
