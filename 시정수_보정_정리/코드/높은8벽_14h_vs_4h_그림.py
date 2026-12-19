"""높은 Ψ 8벽, VOLTRA 비난방, 벽 하나 빼기, VOLTRA 20 ℃ 학습, 보정 없음. 14 h (18~07시) vs 4 h (03~06시, 4 h 중 교차검증 1등)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.lines import Line2D
NAME=os.environ.get('MNAME','KNN3'); LBL={'2차다항':'2nd-order polynomial','ANN':'ANN','KNN3':'KNN','RF':'RF','SVR':'SVR'}[NAME]; FN={'2차다항':'Poly2','ANN':'ANN','KNN3':'KNN','RF':'RF','SVR':'SVR'}[NAME]
def IX(st,L): return np.array([[n*24+18+st+k for k in range(L)] for n in range(30)])
def rep(c,I): am=c['T'][I.ravel()].argmin(1); v,n=np.unique(am,return_counts=True); return v[n.argmax()]
WIN={'14':IX(0,14),'4':IX(9,4)}
assert all(s in VD['normal'] for s in TRAIN)
RP={(w,s):rep(VD['normal'][s],I) for w,I in WIN.items() for s in TRAIN}
def hourly(c,s,w): dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,RP[(w,s)]]; return np.c_[dT,dTs]
def night(c,s,w): X=hourly(c,s,w); I=WIN[w]; return np.c_[X[:,0][I].mean(1),X[:,1][I].mean(1)]
W8=sorted(TRAIN,key=lambda s:PSI[s])[-8:]; R={}
for w in WIN:
    F={s:night(VD['normal'][s],s,w) for s in TRAIN}
    for s in W8:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[NAME]().fit(np.vstack([F[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        hh=np.arange(744) if w=='14' else WIN[w].ravel()
        R[(w,s)]=dict(밤=m.predict(night(VD['nh'][s],s,w)),시간=m.predict(hourly(VD['nh'][s],s,w)[hh]),hh=hh)
t=pd.date_range('2026-01-01',periods=744,freq='h'); tc=t[0]+pd.to_timedelta(np.arange(30)*24+18+6.5,unit='h')
ST={'14':dict(dc='0.5',mk='o',mf='white',lab='14 h (18:00–07:59)'),'4':dict(dc='#f4b183',mk='s',mf='#e36c0a',lab='4 h (03:00–06:59)')}
rows=[]; O='/home/user/seoyoon/시정수_보정_정리/결과_측정구간/'
for txt in [True,False]:
    fig,axs=plt.subplots(4,2,figsize=(17,19),sharex=True); fig.subplots_adjust(hspace=0.36,wspace=0.12,left=0.08,right=0.98,top=0.885,bottom=0.04)
    for j,s in enumerate(W8):
        ax=axs[j%4,j//4]; y=PSI[s]
        ax.axhspan(y*0.9,y*1.1,color='#dce6f2'); ax.axhspan(y*0.95,y*1.05,color='#d9d9d9'); ax.axhline(y,color='k',ls='--',lw=1); ax.axvline(t[66],color='#c00000',ls=':',lw=1.3)
        for w in WIN: r=R[(w,s)]; ax.scatter(t[r['hh']],r['시간'],s=6,color=ST[w]['dc'],lw=0,zorder=2)
        lines=[]
        for w in WIN:
            r=R[(w,s)]; ax.plot(tc,r['밤'],marker=ST[w]['mk'],color='k',mfc=ST[w]['mf'],ms=7.5,lw=1.2,mec='k',zorder=3)
            for ph,ns in [('비난방 전',[0,1]),('난방 직후',[2]),('안정',list(range(3,30))),('밤 3~30',list(range(2,30)))]:
                p=r['밤'][ns]; rows.append((NAME,s,y,ST[w]['lab'],ph,(np.abs(p-y)/y).mean()*100,np.sqrt(((p-y)**2).mean()),(p-y).mean())) if txt else None
            p=r['밤'][2:]; lines.append(f"{ST[w]['lab']}: night {(np.abs(p-y)/y).mean()*100:.1f} %, RMSE {np.sqrt(((p-y)**2).mean()):.3f}")
        ax.set_ylim(0.4,1.0); ax.set_yticks([0.4,0.5,0.6,0.7,0.8,0.9,1.0]); ax.set_xlim(t[0],t[-1]); ax.grid(axis='y',color='0.9',lw=0.6)
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,4,7,10,13,16,19,22,25,28,31])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d')); ax.tick_params(labelsize=15)
        if txt:
            ax.set_title(f"0.01 + {s.split('단열재 ')[-1]}   Ψ = {y:.3f}",loc='left',fontsize=17)
            ax.text(0.01,0.03,'MAPE, RMSE (W/(m·K)), nights 3–30\n'+'\n'.join(lines),transform=ax.transAxes,fontsize=11.5,linespacing=1.3,bbox=dict(fc='white',ec='0.5',lw=0.8,pad=3))
        else: ax.set_xticklabels([]); ax.set_yticklabels([])
    if txt:
        fig.text(0.012,0.48,f'Predicted Ψ, {LBL} (W/(m·K))',rotation=90,va='center',fontsize=19)
        fig.suptitle('Non-heating scenario (VOLTRA), leave-one-wall-out, trained VOLTRA 20 °C only (2 inputs), no correction\nnight window 14 h (18:00–07:59) vs 4 h (03:00–06:59, best 4 h by cross-validation)',fontsize=17,y=0.995)
        H=[Line2D([],[],ls='--',color='k',label='Actual Ψ'),Line2D([],[],ls='',label=' ')]
        H+=[Line2D([],[],marker=ST[w]['mk'],color='k',mfc=ST[w]['mf'],ms=9,label='Night mean, '+ST[w]['lab']) for w in WIN]
        H+=[Line2D([],[],ls='',marker='o',ms=6,color=ST['14']['dc'],label='Hourly, 14 h model (all hours)'),Line2D([],[],ls='',marker='o',ms=6,color=ST['4']['dc'],label='Hourly, 4 h model (03–06 h)')]
        fig.legend(handles=H,loc='upper center',bbox_to_anchor=(0.53,0.955),ncol=3,fontsize=12.5,frameon=True,edgecolor='k',fancybox=False)
    fig.savefig(O+f'hi8_{FN}_14h_vs_4h_03to06_noCorrection_trainVOLTRA20{"" if txt else "_notext"}.png',dpi=300); plt.close(fig)
S=pd.DataFrame(rows,columns=['모델','벽','Ψ','구간','단계','MAPE(%)','RMSE','평균차이'])
S.to_pickle(f'hi8W_{FN}.pkl')
print(NAME); print(S.groupby(['단계','구간'])[['MAPE(%)','RMSE','평균차이']].mean().round(3).to_string())
