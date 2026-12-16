import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','font.size':13,'axes.linewidth':0.9})
O='/home/user/seoyoon/논문그림_실내온도18_22/시정수_원리그림/'
win='14h'; I=idx(win); TAU=22; LEG=dict(frameon=True,edgecolor='k',fancybox=False,fontsize=11)
def draw(s,c,tag,mark=8):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; E=emaf(c['Tout'],TAU); dE=c['Tin']-E; dTs=c['Tp']-c['T'][:,r]
    hrs=np.sort(I.ravel())
    def lag(x,y):
        o={L:np.corrcoef(x[hrs[hrs-L>=0]-L],y[hrs[hrs-L>=0]])[0,1] for L in range(49)}; b=max(o,key=o.get); return b,o[b]
    l0=lag(dT,dTs); l1=lag(dE,dTs)
    rough=lambda x: np.mean([np.mean(np.abs(np.diff(x[row])))/np.mean(x[row])*100 for row in I])
    q0=dTs/dT; q1=dTs/dE
    print(tag,'lag ΔT→ΔTs',l0,'lag (Ti−To,eff)→ΔTs',l1,'rough ΔT %.2f Ti−To,eff %.2f ΔTs %.2f'%(rough(dT),rough(dE),rough(dTs)),'ratio CV hourly-night before %.3f after %.3f'%(np.nanstd(q0[I])/np.nanmean(q0[I]),np.nanstd(q1[I])/np.nanmean(q1[I])))
    m0=np.mean(q0[I]); m1=np.mean(q1[I])
    th=pd.date_range('2026-01-01',periods=len(dT),freq='h'); h0,L=WIN[win]; tm=th[0]+pd.Timedelta(hours=24*mark+h0+(L-1)/2)
    ns=[(th[0]+pd.Timedelta(hours=24*d+h0),th[0]+pd.Timedelta(hours=24*d+h0+L)) for d in range(30)]
    msk=np.full(len(dT),np.nan); msk[I.ravel()]=1
    lo=np.floor(min(dT.min(),dE.min(),(dTs/m0).min(),(dTs/m1).min())/2)*2; hi=np.ceil(max(dT.max(),dE.max(),(dTs/m0).max(),(dTs/m1).max())/2)*2+4
    for zoom in [True,False]:
      for txt in [True,False]:
        fig,ax=plt.subplots(4,1,figsize=(11,12.5),sharex=True,gridspec_kw=dict(height_ratios=[1,1,1,0.9]))
        fig.subplots_adjust(hspace=0.12,left=0.1,right=0.9,top=0.955,bottom=0.05)
        for a in ax:
            for a_,b_ in ns: a.axvspan(a_,b_,color='0.92',lw=0,zorder=0)
            a.axvline(tm,color='#c00000',ls=':',lw=1.2,zorder=1); a.grid(axis='y',color='0.88',lw=0.6)
        lw=1.6 if zoom else 1.0
        a=ax[0]; a.plot(th,c['Tout'],color='#4472c4',lw=lw); a.plot(th,E,color='#c00000',lw=2.2)
        if txt: a.set_ylabel('Temperature (°C)'); a.legend(handles=[Line2D([],[],color='#4472c4',lw=1,label='$T_{out}$ (measured)'),Line2D([],[],color='#c00000',lw=2.2,label=f'$T_{{o,eff}}$ (τ = {TAU} h)')],loc='upper right',ncol=2,**LEG)
        for a,X,xc,xl,m,lg in [(ax[1],dT,'#2f5597','$T_{in}-T_{out}$ (current)',m0,l0),(ax[2],dE,'#c00000','$T_{in}-T_{o,eff}$ (felt by wall)',m1,l1)]:
            a.plot(th,X,color=xc,lw=lw+(0.6 if xc=='#c00000' else 0),zorder=3); b=a.twinx(); b.plot(th,dTs,color='0.35',lw=lw+0.3,zorder=3)
            a.set_ylim(lo,hi); b.set_ylim(lo*m,hi*m); b.tick_params(direction='in')
            if txt:
                a.set_ylabel(xl.split(' (')[0]+' (°C)',color=xc); b.set_ylabel('ΔT$_s$ (°C), unchanged',color='0.3')
                a.legend(handles=[Line2D([],[],color=xc,lw=2,label=xl),Line2D([],[],color='0.35',lw=2,label='ΔT$_s$ (measured)')],loc='upper center',ncol=2,**LEG)
                a.text(0.99,0.04,f'night hours: best lag = {lg[0]} h',transform=a.transAxes,ha='right',va='bottom',fontsize=11,bbox=dict(fc='white',ec='0.5',lw=0.8))
            else: b.set_yticklabels([])
        a=ax[3]; a.plot(th,q0*msk,color='#2f5597',lw=lw); a.plot(th,q1*msk,color='#c00000',lw=lw+0.6)
        if txt:
            a.set_ylabel('Ratio (night hours)')
            a.legend(handles=[Line2D([],[],color='#2f5597',label='ΔT$_s$ / ($T_{in}-T_{out}$)'),Line2D([],[],color='#c00000',lw=2,label='ΔT$_s$ / ($T_{in}-T_{o,eff}$)')],loc='upper center',ncol=2,**LEG)
            for a_,l in zip(ax,'abcd'): a_.text(0.005,1.02,f'({l})',transform=a_.transAxes,fontsize=14,va='bottom')
        if zoom:
            x0=th[0]+pd.Timedelta(hours=24*(mark-3)+12); x1=th[0]+pd.Timedelta(hours=24*(mark+3)+12); sel=(th>=x0)&(th<=x1)
            a.set_xlim(x0,x1); a.xaxis.set_major_locator(mdates.HourLocator(byhour=[0])); a.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6,12,18])); a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d'))
            ax[0].set_ylim(np.floor(min(c['Tout'][sel].min(),E[sel].min()))-1,np.ceil(max(c['Tout'][sel].max(),E[sel].max()))+3)
            v=np.r_[q0[sel]*msk[sel],q1[sel]*msk[sel]]; ax[3].set_ylim(np.nanmin(v)*0.9,np.nanmax(v)*1.15)
        else:
            a.set_xlim(th[0],th[-1]); a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,4,7,10,13,16,19,22,25,28,31])); a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d')); ax[0].set_ylim(-16,12)
            v=np.r_[q0*msk,q1*msk]; ax[3].set_ylim(np.nanmin(v)*0.9,np.nanmax(v)*1.15)
        if not txt:
            for a_ in ax: a_.set_yticklabels([])
            a.set_xticklabels([])
        fig.savefig(O+f'tau_concept_{tag}{"_zoom" if zoom else ""}{"" if txt else "_notext"}.png',dpi=300); plt.close(fig)
draw('Model A',VD['test']['Model A'],'ModelA')
s=[x for x in TRAIN if x.endswith('1.6')][0]; draw(s,VD['normal'][s],'wall1.6')
