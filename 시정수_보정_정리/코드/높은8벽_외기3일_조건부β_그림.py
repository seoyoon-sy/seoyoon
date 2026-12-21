"""높은 Ψ 8벽, VOLTRA 비난방, 벽 하나 빼기, VOLTRA 20 ℃ 학습, 14 h. 보정 없음 vs τ22 + 조건부 β(외기 3일 + 그 밤 실내만).
조건부 β: 밤 안 실내 상승(최대 − 18시) ≥ 2 ℃인 밤만 D = (Ti − EMA22(To)) + 0.846 (Ti − EMA23(Ti, 18시부터)). 그 외는 D = Ti − EMA22(To).
시간별 점: 밤 시간은 같은 식, 낮 시간은 β 없이 τ22만. 대표점은 그 벽의 VOLTRA 20 ℃ 자료로 정함(rep_of)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.lines import Line2D
NAME=os.environ.get('MNAME','KNN3'); LBL={'2차다항':'2nd-order polynomial','ANN':'ANN','KNN3':'KNN','RF':'RF','SVR':'SVR'}[NAME]; FN={'2차다항':'Poly2','ANN':'ANN','KNN3':'KNN','RF':'RF','SVR':'SVR'}[NAME]
win='14h'; I=idx(win); TO,TI,B,GTH=22,23,0.846,2.0
RP={s:rep_of(VD['normal'][s],win) for s in TRAIN}
def hourly(c,s,meth):
    Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,RP[s]]
    if meth=='none': return np.c_[dT,dTs]
    D=Ti-emaf(To,TO)
    for h in I:
        if Ti[h].max()-Ti[h][0]>=GTH: D[h]=D[h]+B*(Ti[h]-emaf(Ti[h],TI))
    return np.c_[dT,dTs*dT/D]
def night(c,s,meth): X=hourly(c,s,meth); return np.c_[X[:,0][I].mean(1),X[:,1][I].mean(1)]
for s in TRAIN: c=VD['normal'][s]; assert not any(c['Tin'][h].max()-c['Tin'][h][0]>=GTH for h in I)
W8=sorted(TRAIN,key=lambda s:PSI[s])[-8:]; R={}; METH=['none','GO']
for meth in METH:
    F={s:night(VD['normal'][s],s,meth) for s in TRAIN}
    for s in W8:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[NAME]().fit(np.vstack([F[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        R[(meth,s)]=dict(밤=m.predict(night(VD['nh'][s],s,meth)),시간=m.predict(hourly(VD['nh'][s],s,meth)))
t=pd.date_range('2026-01-01',periods=744,freq='h'); tc=t[0]+pd.to_timedelta(np.arange(30)*24+18+6.5,unit='h')
ST={'none':dict(dc='0.5',mk='o',mf='white',lab='No correction'),'GO':dict(dc='#f4b183',mk='s',mf='#e36c0a',lab='τ22 + conditional β')}
rows=[]; O='/home/user/seoyoon/시정수_보정_정리/결과_외기3일_최고/'
for txt in [True,False]:
    fig,axs=plt.subplots(4,2,figsize=(17,19),sharex=True); fig.subplots_adjust(hspace=0.36,wspace=0.12,left=0.08,right=0.98,top=0.885,bottom=0.04)
    for j,s in enumerate(W8):
        ax=axs[j%4,j//4]; y=PSI[s]
        ax.axhspan(y*0.9,y*1.1,color='#dce6f2'); ax.axhspan(y*0.95,y*1.05,color='#d9d9d9'); ax.axhline(y,color='k',ls='--',lw=1); ax.axvline(t[66],color='#c00000',ls=':',lw=1.3)
        for w in METH: ax.scatter(t,R[(w,s)]['시간'],s=6,color=ST[w]['dc'],lw=0,zorder=2)
        lines=[]
        for w in METH:
            r=R[(w,s)]; ax.plot(tc,r['밤'],marker=ST[w]['mk'],color='k',mfc=ST[w]['mf'],ms=7.5,lw=1.2,mec='k',zorder=3)
            if txt:
                for ph,ns in [('비난방 전',[0,1]),('난방 직후',[2]),('안정',list(range(3,30)))]:
                    p=r['밤'][ns]; rows.append((NAME,s,y,ST[w]['lab'],ph,(np.abs(p-y)/y).mean()*100,np.sqrt(((p-y)**2).mean()),(p-y).mean()))
            hm=(np.abs(r['시간'][I.ravel()]-y)/y).mean()*100; nm=(np.abs(r['밤']-y)/y).mean()*100
            lines.append(f"{ST[w]['lab']}: hourly {hm:.1f} %, night {nm:.1f} %, onset night {r['밤'][2]-y:+.3f}")
        ax.set_ylim(0.4,1.0); ax.set_yticks([0.4,0.5,0.6,0.7,0.8,0.9,1.0]); ax.set_xlim(t[0],t[-1]); ax.grid(axis='y',color='0.9',lw=0.6)
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,4,7,10,13,16,19,22,25,28,31])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d')); ax.tick_params(labelsize=15)
        if txt:
            ax.set_title(f"0.01 + {s.split('단열재 ')[-1]}   Ψ = {y:.3f}",loc='left',fontsize=17)
            ax.text(0.01,0.03,'MAPE (nights 1–30), onset night: predicted − actual (W/(m·K))\n'+'\n'.join(lines),transform=ax.transAxes,fontsize=11,linespacing=1.3,bbox=dict(fc='white',ec='0.5',lw=0.8,pad=3))
        else: ax.set_xticklabels([]); ax.set_yticklabels([])
    if txt:
        fig.text(0.012,0.48,f'Predicted Ψ, {LBL} (W/(m·K))',rotation=90,va='center',fontsize=19)
        fig.suptitle('Non-heating scenario (VOLTRA), leave-one-wall-out, trained VOLTRA 20 °C, 14 h (18:00–07:59)\nno correction vs τ22 (outdoor history ≈ 3 days) + conditional β (indoor of the measured night only)',fontsize=17,y=0.995)
        H=[Line2D([],[],ls='--',color='k',label='Actual Ψ'),Line2D([],[],ls='',label=' ')]
        H+=[Line2D([],[],marker=ST[w]['mk'],color='k',mfc=ST[w]['mf'],ms=9,label='Night mean, '+ST[w]['lab']) for w in METH]
        H+=[Line2D([],[],ls='',marker='o',ms=6,color=ST[w]['dc'],label='Hourly, '+ST[w]['lab']) for w in METH]
        fig.legend(handles=H,loc='upper center',bbox_to_anchor=(0.53,0.955),ncol=3,fontsize=12.5,frameon=True,edgecolor='k',fancybox=False)
    fig.savefig(O+f'hi8_{FN}_noCorrection_vs_tau22condBeta_14h_trainVOLTRA20{"" if txt else "_notext"}.png',dpi=300); plt.close(fig)
pd.DataFrame(rows,columns=['모델','벽','Ψ','방법','단계','MAPE(%)','RMSE','평균차이']).to_pickle(f'/tmp/claude-0/s/676462878000/scratchpad/g/v2/hi8G_{FN}.pkl')
print(NAME,'done')
