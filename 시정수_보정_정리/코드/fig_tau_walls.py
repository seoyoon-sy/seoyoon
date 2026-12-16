import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','font.size':13,'axes.linewidth':0.9})
O='/home/user/seoyoon/논문그림_실내온도18_22/시정수_원리그림/'
win='14h'; I=idx(win); TAU=22; LEG=dict(frameon=True,edgecolor='k',fancybox=False,fontsize=11)
W=[('결로 방지 단열재 0.022',VD['normal'],'#548235'),('Model A',VD['test'],'#e36c09'),('단열재 조정 0.01+결로 방지 단열재 11.2',VD['normal'],'#7030a0')]
D=[]
for s,src,col in W:
    c=src[s]; r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; k=dT/(c['Tin']-emaf(c['Tout'],TAU)); D.append((s,col,dT,dTs,dTs*k))
    print(s,PSI[s])
dT=D[0][2]; assert all(np.allclose(d[2],dT) for d in D)
th=pd.date_range('2026-01-01',periods=len(dT),freq='h'); h0,L=WIN[win]
ns=[(th[0]+pd.Timedelta(hours=24*d+h0),th[0]+pd.Timedelta(hours=24*d+h0+L)) for d in range(30)]
msk=np.full(len(dT),np.nan); msk[I.ravel()]=1; mark=8; tm=th[0]+pd.Timedelta(hours=24*mark+h0+(L-1)/2)
ymax=np.ceil(max(max(d[3].max(),d[4].max()) for d in D))+1.5
for zoom in [True,False]:
  for txt in [True,False]:
    fig,ax=plt.subplots(4,1,figsize=(11,12.5),sharex=True,gridspec_kw=dict(height_ratios=[0.8,1,1,1]))
    fig.subplots_adjust(hspace=0.12,left=0.1,right=0.97,top=0.955,bottom=0.05)
    for a in ax:
        for a_,b_ in ns: a.axvspan(a_,b_,color='0.92',lw=0,zorder=0)
        a.axvline(tm,color='#c00000',ls=':',lw=1.2,zorder=1); a.grid(axis='y',color='0.88',lw=0.6)
    lw=1.6 if zoom else 1.0
    ax[0].plot(th,dT,color='#2f5597',lw=lw)
    for s,col,_,b,a_ in D:
        ax[1].plot(th,b,color=col,lw=lw); ax[2].plot(th,a_,color=col,lw=lw)
        ax[3].plot(th,b/dT*msk,color=col,lw=lw*0.9,ls=(0,(2,1.5)),alpha=0.7); ax[3].plot(th,a_/dT*msk,color=col,lw=lw+0.4)
    ax[1].set_ylim(0,ymax); ax[2].set_ylim(0,ymax); rm=max(np.nanmax(np.r_[b/dT*msk,a_/dT*msk]) for _,_,_,b,a_ in D); ax[3].set_ylim(0,rm*1.18)
    if txt:
        ax[0].set_ylabel('ΔT (°C)'); ax[1].set_ylabel('ΔT$_s$ before (°C)'); ax[2].set_ylabel('ΔT$_s$ × k after (°C)'); ax[3].set_ylabel('ΔT$_s$ / ΔT (night hours)')
        ax[0].legend(handles=[Line2D([],[],color='#2f5597',label='ΔT = $T_{in}-T_{out}$ (same for all walls)')],loc='upper center',**LEG)
        h=[Line2D([],[],color=col,lw=2,label=f'Ψ = {PSI[s]:.3f}') for s,col,*_ in D]
        ax[1].legend(handles=h,loc='upper center',ncol=3,**LEG); ax[2].legend(handles=h,loc='upper center',ncol=3,**LEG)
        ax[3].legend(handles=[Line2D([],[],color='0.4',ls=(0,(2,1.5)),label='before'),Line2D([],[],color='0.2',lw=2,label='after')],loc='upper center',ncol=2,**LEG)
        for a_,l in zip(ax,'abcd'): a_.text(0.005,1.02,f'({l})',transform=a_.transAxes,fontsize=14,va='bottom')
    a=ax[3]
    if zoom:
        x0=th[0]+pd.Timedelta(hours=24*(mark-3)+12); x1=th[0]+pd.Timedelta(hours=24*(mark+3)+12)
        a.set_xlim(x0,x1); a.xaxis.set_major_locator(mdates.HourLocator(byhour=[0])); a.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6,12,18])); a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d'))
        sel=(th>=x0)&(th<=x1); ax[3].set_ylim(0,max(np.nanmax(np.r_[b[sel]/dT[sel]*msk[sel],a_[sel]/dT[sel]*msk[sel]]) for _,_,_,b,a_ in D)*1.18); ax[0].set_ylim(np.floor(dT[sel].min())-2,np.ceil(dT[sel].max())+5)
    else:
        a.set_xlim(th[0],th[-1]); a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,4,7,10,13,16,19,22,25,28,31])); a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d')); ax[0].set_ylim(5,42)
    if not txt:
        for a_ in ax: a_.set_yticklabels([])
        a.set_xticklabels([])
    fig.savefig(O+f'tau_3walls{"_zoom" if zoom else ""}{"" if txt else "_notext"}.png',dpi=300); plt.close(fig)
