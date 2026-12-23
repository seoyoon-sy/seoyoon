"""실내 시정수가 긴 9벽: ΔT, ΔTs 시계열과 공통값, 자기 값 계산(nine_ts.pkl)."""
import pandas as pd,numpy as np,matplotlib,os; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S,N,R,W9,I=pd.read_pickle('nine_ts.pkl'); R=R.set_index('벽'); F='Liberation Sans'
plt.rcParams.update({'font.family':F,'font.size':11,'mathtext.fontset':'custom','mathtext.rm':F,'mathtext.it':F+':italic','mathtext.bf':F+':bold','axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.titlesize':11.5,'axes.titleweight':'bold','axes.titlelocation':'left'})
BL,OR,GY,DK='#2878bd','#d27c32','#8a949e','#222222'; O2='/home/user/seoyoon/시정수_보정_정리/결과_논문그림/실내시정수_긴9벽/'; os.makedirs(O2,exist_ok=True)
nm=lambda s:('0.06 + ' if '0.06+' in s else '0.032 + ')+s.split()[-1]
YL=[(0,1.65),(0,2.8),(0,4.4)]
def base(title,sub):
    fig=plt.figure(figsize=(14,14)); gs=fig.add_gridspec(4,3,left=.06,right=.985,top=.9,bottom=.05,hspace=.42,wspace=.16,height_ratios=[.72,1,1,1]); fig.text(.012,.978,title,fontsize=15,fontweight='bold',va='center'); fig.text(.012,.954,sub,fontsize=11.5,color='#333',va='center'); return fig,gs
def box(ax,s,k,tail): r=R.loc[s]; ax.text(.985,.045,f"Difference (RMSE, °C){tail}\ncommon {r[k+' 공통값']:.2f},  own {r[k+' 자기 값']:.2f}",transform=ax.transAxes,ha='right',va='bottom',fontsize=10.5,linespacing=1.35)
ttl=lambda s:f"{nm(s)}   (Ψ = {R.loc[s,'Ψ']:.3f};  own β = {R.loc[s,'β']:.2f}, "+r"$\tau_i$"+f" = {R.loc[s,'τ']:.0f} h)"
# 1. 계단
fig,gs=base('Nine walls with a long indoor time constant: indoor temperature step (10 → 20 °C, VOLTRA)',r'Lines: $\Delta T_s = r\,[\Delta T+\beta\,(T_i-T_{i,avg})]$.  Common values: $\beta$ = 0.839, $\tau_i$ = 22 h.  Own values: fitted for each wall.  Outdoor 0 °C, no solar radiation.')
x=np.arange(744)-239; v=(x>=-12)&(x<=120); a=fig.add_subplot(gs[0,:]); a.plot(x[v],S[W9[0]]['dT'][v],color=DK,lw=2,drawstyle='steps-pre'); a.set(title=r'Indoor-outdoor temperature difference, $\bf{\Delta}$T (same for all walls)',ylabel=r'$\Delta T$ (°C)',xlim=(-12,120),ylim=(0,23),xticks=range(0,121,24),yticks=(0,10,20))
for i,s in enumerate(W9):
    o=S[s]; ax=fig.add_subplot(gs[1+i//3,i%3]); w=(x>=1)&(x<=120)
    ax.plot(x[w],o['none'][w],color=GY,lw=1.5,ls=(0,(1.2,1.4)),label=r'Calculated, no $\beta$'); ax.plot(x[w],o['com'][w],color=OR,lw=2.2,label='Calculated, common values'); ax.plot(x[w],o['own'][w],color=BL,lw=2.2,ls=(0,(5,2)),label='Calculated, own values'); ax.plot(x[v],o['q'][v],color=DK,lw=0,marker='o',ms=2.6,label='VOLTRA')
    ax.set_title(ttl(s),fontsize=10.8); ax.set(xlim=(-12,120),ylim=YL[i//3],xticks=range(0,121,24)); box(ax,s,'계단 RMSE',', 2–201 h')
    if i%3==0: ax.set_ylabel(r'$\Delta T_s$ (°C)')
    if i>5: ax.set_xlabel('Time after indoor temperature rise (h)')
    if i==0: h=ax.get_legend_handles_labels()
fig.legend(h[0][::-1],h[1][::-1],ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,.93),fontsize=11.5,markerscale=2)
for e in ('png','svg'): fig.savefig(O2+'1_Step_10_20C.'+e,dpi=200)
# 2. 난방을 켠 밤
fig,gs=base('Nine walls with a long indoor time constant: night when heating started (VOLTRA, January weather)',r'Lines: $\Delta T_s = r\,[(T_i-T_{o,avg})+\beta\,(T_i-T_{i,avg})]$, drawn only at night (18:00–07:00).  The $\beta$ term is active only on night 3.')
t=np.arange(38,107); n=N[W9[0]]
def shade(ax):
    for k in (1,2,3): ax.axvspan(I[k][0],I[k][-1],color='#fbeee3' if k==2 else '#eceff2',lw=0,zorder=0)
XT=dict(xticks=(48,60,72,84,96),xlim=(38,106)); XL=['Jan 3\n00:00','12:00','Jan 4\n00:00','12:00','Jan 5\n00:00']
a=fig.add_subplot(gs[0,:]); shade(a); a.plot(t,n['dT'][t],color=DK,lw=2); a.set(title=r'Indoor-outdoor temperature difference, $\bf{\Delta}$T (same for all walls)',ylabel=r'$\Delta T$ (°C)',ylim=(8,29),**XT); a.set_xticklabels(XL)
for k,l in ((1,'Night 2 (before heating)'),(2,'Night 3 (heating started)'),(3,'Night 4')): a.text(I[k].mean(),27.3,l,ha='center',va='center',fontsize=11,fontweight='bold' if k==2 else 'normal')
for i,s in enumerate(W9):
    o=N[s]; ax=fig.add_subplot(gs[1+i//3,i%3]); shade(ax); ax.plot(t,o['q'][t],color='#c3cad1',lw=1.2,zorder=1)
    for k in (1,2,3):
        j=I[k]; f=k==2
        if f: ax.plot(j,o['none'][k],color=GY,lw=1.6,ls=(0,(1.2,1.4)),label=r'Calculated, no $\beta$'); ax.plot(j,o['com'][k],color=OR,lw=2.3,label='Calculated, common values'); ax.plot(j,o['own'][k],color=BL,lw=2.3,ls=(0,(5,2)),label='Calculated, own values')
        else: assert np.allclose(o['com'][k],o['own'][k]); ax.plot(j,o['com'][k],color=OR,lw=2.3); ax.plot(j,o['own'][k],color=BL,lw=2.3,ls=(0,(5,2)))
        ax.plot(j,o['q'][j],color=DK,lw=0,marker='o',ms=3.2,label='VOLTRA' if f else None,zorder=4)
    ax.set_title(ttl(s),fontsize=10.8); ax.set(ylim=[(0,1.65),(0,2.8),(0,4.4)][i//3],**XT); ax.set_xticklabels(XL if i>5 else []); box(ax,s,'밤3 RMSE',', night 3')
    if i%3==0: ax.set_ylabel(r'$\Delta T_s$ (°C)')
    if i==0: h=ax.get_legend_handles_labels()
fig.legend(h[0][::-1],h[1][::-1],ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,.93),fontsize=11.5,markerscale=1.8)
for e in ('png','svg'): fig.savefig(O2+'2_Heating_start_night.'+e,dpi=200)
