import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','font.size':13,'axes.linewidth':0.9})
O='/home/user/seoyoon/논문그림_실내온도18_22/시정수_원리그림/'; import os; os.makedirs(O,exist_ok=True)
win='14h'; I=idx(win); TAU=22
def draw(s,c,tag,mark):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; E=emaf(c['Tout'],TAU); dTc=dTs*dT/(c['Tin']-E)
    nT=dT[I].mean(1); nS=dTs[I].mean(1); nC=dTc[I].mean(1); q0=nS/nT; q1=nC/nT; cv=lambda q:q.std()/q.mean()
    cor=lambda x,y,L: np.corrcoef(x[:len(x)-L],y[L:])[0,1]
    st=dict(r0=cor(nT,nS,0),r1=cor(nT,nS,1),c0=cor(nT,nC,0),c1=cor(nT,nC,1),cv0=cv(q0),cv1=cv(q1)); print(tag,s,PSI[s],{k:round(v,3) for k,v in st.items()})
    th=pd.date_range('2026-01-01',periods=len(dT),freq='h'); h0,L=WIN[win]; tn=th[0]+pd.to_timedelta(np.arange(30)*24+h0+(L-1)/2,unit='h')
    ns=[(th[0]+pd.Timedelta(hours=24*d+h0),th[0]+pd.Timedelta(hours=24*d+h0+L)) for d in range(30)]
    for txt in [True,False]:
        fig,ax=plt.subplots(4,1,figsize=(11,12.5),sharex=True,gridspec_kw=dict(height_ratios=[1.1,1,1,0.9]))
        fig.subplots_adjust(hspace=0.12,left=0.1,right=0.9,top=0.955,bottom=0.05)
        for a in ax:
            for a0,b0 in ns: a.axvspan(a0,b0,color='0.92',lw=0,zorder=0)
            a.axvline(tn[mark],color='#c00000',ls=':',lw=1.2,zorder=1); a.grid(axis='y',color='0.88',lw=0.6)
        a=ax[0]; a.plot(th,c['Tout'],color='#4472c4',lw=0.9); a.plot(th,E,color='#c00000',lw=2.2); a.set_ylim(-16,12)
        if txt: a.set_ylabel('Temperature (°C)'); a.legend(handles=[Line2D([],[],color='#4472c4',lw=1,label='$T_{out}$ (measured)'),Line2D([],[],color='#c00000',lw=2.2,label=f'$T_{{o,eff}}$ (τ = {TAU} h)')],loc='upper right',ncol=2,fontsize=11,frameon=True,edgecolor='k',fancybox=False)
        m0=q0.mean(); m1=q1.mean()
        for k,(a,S,col,mk,lab,m,rr) in enumerate([(ax[1],nS,'0.45','s','$\\overline{ΔT_s}$ (before correction)',m0,(st['r0'],st['r1'])),(ax[2],nC,'#e36c09','s','$\\overline{ΔT_s}$ (after correction)',m1,(st['c0'],st['c1']))]):
            a.plot(tn,nT,'o-',color='#2f5597',ms=5,lw=1.2,zorder=3); b=a.twinx(); b.plot(tn,S,mk+'-',color=col,ms=5.5,lw=1.2,zorder=3)
            a.set_ylim(12,34); b.set_ylim(12*m,34*m); b.tick_params(direction='in')
            if txt:
                a.set_ylabel('$\\overline{ΔT}$ (°C)',color='#2f5597'); b.set_ylabel('$\\overline{ΔT_s}$ (°C)',color=col if col!='0.45' else '0.3')
                a.legend(handles=[Line2D([],[],marker='o',color='#2f5597',label='$\\overline{ΔT}$'),Line2D([],[],marker=mk,color=col,label=lab)],loc='upper left',ncol=2,fontsize=11,frameon=True,edgecolor='k',fancybox=False)
                a.text(0.99,0.05,f'r (same night) = {rr[0]:.2f}\nr (ΔT of previous night) = {rr[1]:.2f}',transform=a.transAxes,ha='right',va='bottom',fontsize=11,bbox=dict(fc='white',ec='0.5',lw=0.8))
            else: b.set_yticklabels([])
        a=ax[3]; a.plot(tn,q0,'s-',color='0.45',ms=5,lw=1.2); a.plot(tn,q1,'s-',color='#e36c09',ms=5,lw=1.2)
        if txt:
            a.set_ylabel('$\\overline{ΔT_s}$ / $\\overline{ΔT}$')
            a.legend(handles=[Line2D([],[],marker='s',color='0.45',label=f'Before (CV = {st["cv0"]:.3f})'),Line2D([],[],marker='s',color='#e36c09',label=f'After (CV = {st["cv1"]:.3f})')],loc='upper right',ncol=2,fontsize=11,frameon=True,edgecolor='k',fancybox=False)
            for a_,l in zip(ax,'abcd'): a_.text(0.005,1.02,f'({l})',transform=a_.transAxes,fontsize=14,va='bottom')
        a.set_xlim(th[0],th[-1]); a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,4,7,10,13,16,19,22,25,28,31])); a.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d'))
        if not txt:
            for a_ in ax: a_.set_yticklabels([])
            a.set_xticklabels([])
        fig.savefig(O+f'tau_principle_{tag}{"" if txt else "_notext"}.png',dpi=300); plt.close(fig)
draw('Model A',VD['test']['Model A'],'ModelA',8)
s=[x for x in TRAIN if x.endswith('1.6')][0]; draw(s,VD['normal'][s],'wall1.6',8)
