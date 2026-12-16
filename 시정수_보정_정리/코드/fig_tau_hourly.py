import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','font.size':13,'axes.linewidth':0.9})
O='/home/user/seoyoon/논문그림_실내온도18_22/시정수_원리그림/'
win='14h'; I=idx(win); TAU=22
LEG=dict(frameon=True,edgecolor='k',fancybox=False,fontsize=11)
def draw(s,c,tag,mark):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; E=emaf(c['Tout'],TAU)
    k=dT/(c['Tin']-E); dTc=dTs*k
    nT=dT[I].mean(1); m0=(dTs[I].mean(1)/nT).mean(); m1=(dTc[I].mean(1)/nT).mean()
    # hourly lag check over night hours: corr(dT(t-L), dTs(t))
    hrs=np.sort(I.ravel())
    def lagr(y):
        out={}
        for L in range(0,49):
            h=hrs[hrs-L>=0]; out[L]=np.corrcoef(dT[h-L],y[h])[0,1]
        Lb=max(out,key=out.get); return out[0],Lb,out[Lb]
    a0=lagr(dTs); a1=lagr(dTc); print(tag,s,'before r0=%.3f best lag %d h r=%.3f | after r0=%.3f best lag %d h r=%.3f'%(*a0,*a1))
    # within-night ratio slope (%/h) median
    def slope(y):
        out=[]
        for row in I:
            q=y[row]/dT[row]; out.append(np.polyfit(np.arange(len(row)),q,1)[0]/q.mean()*100)
        return np.median(np.abs(out))
    print('  |slope| median %%/h before %.2f after %.2f'%(slope(dTs),slope(dTc)), ' k night range %.3f-%.3f'%(k[I].min(),k[I].max()))
    th=pd.date_range('2026-01-01',periods=len(dT),freq='h'); h0,L=WIN[win]; tn=th[0]+pd.to_timedelta(np.arange(30)*24+h0+(L-1)/2,unit='h')
    ns=[(th[0]+pd.Timedelta(hours=24*d+h0),th[0]+pd.Timedelta(hours=24*d+h0+L)) for d in range(30)]
    msk=np.full(len(dT),np.nan); msk[I.ravel()]=1
    lo=np.floor(min(dT.min(),(dTs/m0).min(),(dTc/m1).min())/2)*2; hi=np.ceil(max(dT.max(),(dTs/m0).max(),(dTc/m1).max())/2)*2
    for zoom in [False,True]:
      for txt in [True,False]:
        fig,ax=plt.subplots(4,1,figsize=(11,12.5),sharex=True,gridspec_kw=dict(height_ratios=[1,1,0.8,1]))
        fig.subplots_adjust(hspace=0.12,left=0.1,right=0.9,top=0.955,bottom=0.05)
        for a in ax:
            for a_,b_ in ns: a.axvspan(a_,b_,color='0.92',lw=0,zorder=0)
            a.axvline(tn[mark],color='#c00000',ls=':',lw=1.2,zorder=1); a.grid(axis='y',color='0.88',lw=0.6)
        lw=1.6 if zoom else 1.0
        a=ax[0]; a.plot(th,c['Tout'],color='#4472c4',lw=lw); a.plot(th,E,color='#c00000',lw=2.2)
        if txt: a.set_ylabel('Temperature (°C)'); a.legend(handles=[Line2D([],[],color='#4472c4',lw=1,label='$T_{out}$ (measured)'),Line2D([],[],color='#c00000',lw=2.2,label=f'$T_{{o,eff}}$ (τ = {TAU} h)')],loc='upper right',ncol=2,**LEG)
        for a,S,col,lab,m,rr in [(ax[1],dTs,'0.4','ΔT$_s$ (before)',m0,a0),(ax[3],dTc,'#e36c09','ΔT$_s$ × k (after)',m1,a1)]:
            a.plot(th,dT,color='#2f5597',lw=lw,zorder=3); b=a.twinx(); b.plot(th,S,color=col,lw=lw+0.3,zorder=3)
            a.set_ylim(lo,hi+4); b.set_ylim(lo*m,(hi+4)*m); b.tick_params(direction='in')
            if txt:
                a.set_ylabel('ΔT = $T_{in}-T_{out}$ (°C)',color='#2f5597'); b.set_ylabel(lab+' (°C)',color='0.3' if col=='0.4' else col)
                a.legend(handles=[Line2D([],[],color='#2f5597',label='ΔT'),Line2D([],[],color=col,lw=1.6,label=lab)],loc='upper center',ncol=2,**LEG)
                a.text(0.99,0.04,f'night hours: best lag = {rr[1]} h',transform=a.transAxes,ha='right',va='bottom',fontsize=11,bbox=dict(fc='white',ec='0.5',lw=0.8))
            else: b.set_yticklabels([])
        a=ax[2]; a.plot(th,k,color='0.75',lw=lw); a.plot(th,k*msk,color='#7030a0',lw=lw+0.6); a.axhline(1,color='k',lw=0.7)
        if txt:
            a.set_ylabel('k = ΔT / ($T_{in}-T_{o,eff}$)')
            a.legend(handles=[Line2D([],[],color='#7030a0',lw=2,label='k (night hours, used)'),Line2D([],[],color='0.75',lw=1,label='k (day, not used)')],loc='upper right',ncol=2,**LEG)
            for a_,l in zip(ax,'abcd'): a_.text(0.005,1.02,f'({l})',transform=a_.transAxes,fontsize=14,va='bottom')
        if zoom:
            x0=th[0]+pd.Timedelta(hours=24*(mark-3)+12); x1=th[0]+pd.Timedelta(hours=24*(mark+3)+12)
            a.set_xlim(x0,x1); a.xaxis.set_major_locator(mdates.HourLocator(byhour=[0])); a.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6,12,18]))
            a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d'))
            for a_ in ax[:3]:
                sel=(th>=x0)&(th<=x1)
            sel=(th>=x0)&(th<=x1); ax[0].set_ylim(np.floor(min(c['Tout'][sel].min(),E[sel].min()))-1,np.ceil(max(c['Tout'][sel].max(),E[sel].max()))+3)
            kk=k[sel]; ax[2].set_ylim(min(0.95,kk.min()-0.02),kk.max()+0.15)
        else:
            a.set_xlim(th[0],th[-1]); a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,4,7,10,13,16,19,22,25,28,31])); a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d'))
            ax[0].set_ylim(-16,12); ax[2].set_ylim(min(0.95,k.min()-0.02),k.max()+0.15)
        if not txt:
            for a_ in ax: a_.set_yticklabels([])
            a.set_xticklabels([])
        fig.savefig(O+f'tau_hourly_{tag}{"_zoom" if zoom else ""}{"" if txt else "_notext"}.png',dpi=300); plt.close(fig)
draw('Model A',VD['test']['Model A'],'ModelA',8)
s=[x for x in TRAIN if x.endswith('1.6')][0]; draw(s,VD['normal'][s],'wall1.6',8)
