"""[나눠쓰기 A 판: 기상청 없음, 늦춤 10 h, 분석 04~07시] 높은 Ψ 8벽, VOLTRA 비난방, KNN3, 벽 하나 빼기, 14 h, VOLTRA 20 ℃ 학습.
τ 없음 vs 벽별 τ(외기 모름: 밤마다 18시부터 유효 외기 계산). 벽별 τ는 각 벽의 VOLTRA 20 ℃ 30일(전체 이력)로 정함.
참고로 벽별 τ(외기 앎)의 밤 MAPE도 표시."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g/v2'); from lagE import lag, DF
import lagC; IA=lagC.IX(lagC.DSEL['A']); DA=lagC.DSEL['A']
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.lines import Line2D
win='14h'; I=idx(win); NAME=os.environ.get('MNAME','KNN3'); LBL={'2차다항':'2nd-order polynomial','ANN':'ANN','KNN3':'KNN','RF':'RF','SVR':'SVR'}[NAME]; FN={'2차다항':'Poly2','ANN':'ANN','KNN3':'KNN','RF':'RF','SVR':'SVR'}[NAME]
TW={s:pick(VD['normal'][s],win) for s in TRAIN}
def hourly(c,s,mode):
    r=rep_of(VD['normal'][s],win); Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    if mode=='none': return np.c_[dT,dTs],np.arange(744)
    if mode=='L': hh=I.ravel(); return np.c_[dT,dTs*dT/(Ti-lag(To,DF))][hh],hh   # 측정하는 야간 시간만
    if mode=='A':
        rA=lagC.rep(VD['normal'][s],IA); dTsA=c['Tp']-c['T'][:,rA]; hh=IA.ravel(); return np.c_[dT,dTsA*dT/(Ti-lag(To,DA))][hh],hh
    hh=I.ravel(); eo=np.concatenate([emaf(To[h],TW[s]) for h in I])   # 외기 모름: 밤 시간만
    return np.c_[dT[hh],dTs[hh]*dT[hh]/(Ti[hh]-eo)],hh
def night(c,s,mode):
    X,hh=hourly(c,s,mode)
    if mode=='A': return X.reshape(30,len(IA[0]),2).mean(1)
    if mode in('N','L'): return X.reshape(30,len(I[0]),2).mean(1)
    return np.c_[X[:,0][I].mean(1),X[:,1][I].mean(1)]
W8=sorted(TRAIN,key=lambda s:PSI[s])[-8:]; R={}
for mode in ['none','A','L']:
    F={s:night(VD['normal'][s],s,mode) for s in TRAIN}
    for s in W8:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[NAME]().fit(np.vstack([F[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        Xh,hh=hourly(VD['nh'][s],s,mode); R[(mode,s)]=dict(밤=m.predict(night(VD['nh'][s],s,mode)),시간=m.predict(Xh),hh=hh)
t=pd.date_range('2026-01-01',periods=744,freq='h'); tc=t[0]+pd.to_timedelta(np.arange(30)*24+18+6.5,unit='h')
ST={'none':dict(dc='0.5',mk='o',mf='white',lab='no τ'),'A':dict(dc='#f4b183',mk='s',mf='#e36c0a',lab=f'time lag {DA} h, no weather data (04–07 h)')}
rows=[]
O='/home/user/seoyoon/시정수_보정_정리/결과_상이동/'
for txt in [True,False]:
    fig,axs=plt.subplots(4,2,figsize=(17,19),sharex=True); fig.subplots_adjust(hspace=0.36,wspace=0.12,left=0.08,right=0.98,top=0.885,bottom=0.04)
    for j,s in enumerate(W8):
        ax=axs[j%4,j//4]; y=PSI[s]
        ax.axhspan(y*0.9,y*1.1,color='#dce6f2'); ax.axhspan(y*0.95,y*1.05,color='#d9d9d9'); ax.axhline(y,color='k',ls='--',lw=1); ax.axvline(t[66],color='#c00000',ls=':',lw=1.3)
        lines=[]
        for mode in ['none','A']:
            r=R[(mode,s)]; ax.scatter(t[r['hh']],r['시간'],s=6,color=ST[mode]['dc'],lw=0,zorder=2)
        for mode in ['none','A']:
            r=R[(mode,s)]; ax.plot(tc,r['밤'],marker=ST[mode]['mk'],color='k',mfc=ST[mode]['mf'],ms=7.5,lw=1.2,mec='k',zorder=3)
        for mode,lab in [('none','No τ'),('A',f'Time lag {DA} h, no weather data'),('L',f'Time lag {DF} h, weather data')]:
            r=R[(mode,s)]; k=r['hh']>=2*24+18; pn=r['밤'][2:]   # 밤 3~30만 (비난방 전 1~2밤 제외)
            mh=(np.abs(r['시간'][k]-y)/y).mean()*100; mn=(np.abs(pn-y)/y).mean()*100; rm=np.sqrt(((pn-y)**2).mean())
            rows.append((s,y,lab,mh,mn,rm)) if txt else None; lines.append(f"{lab}: hourly {mh:.1f} %, night {mn:.1f} %" if mode!='L' else f"{lab} (ref.): night {mn:.1f} %")
        ax.set_ylim(0.4,1.0); ax.set_yticks([0.4,0.5,0.6,0.7,0.8,0.9,1.0]); ax.set_xlim(t[0],t[-1]); ax.grid(axis='y',color='0.9',lw=0.6)
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,4,7,10,13,16,19,22,25,28,31])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d')); ax.tick_params(labelsize=15)
        if txt:
            ax.set_title(f"0.01 + {s.split('단열재 ')[-1]}   Ψ = {y:.3f}",loc='left',fontsize=17)
            ax.text(0.01,0.03,'MAPE (nights 3–30)  '+'\n           '.join(lines),transform=ax.transAxes,fontsize=11.5,linespacing=1.3,bbox=dict(fc='white',ec='0.5',lw=0.8,pad=3))
        else: ax.set_xticklabels([]); ax.set_yticklabels([])
    if txt:
        fig.text(0.012,0.48,f'Predicted Ψ, {LBL} (W/(m·K))',rotation=90,va='center',fontsize=19)
        fig.suptitle('Non-heating scenario (VOLTRA), leave-one-wall-out, 14h, trained VOLTRA 20 °C only (2 inputs)\noutdoor time lag without weather data: all sensors 18–07 h, first 10 h for the lag only, night mean over 04–07 h',fontsize=17,y=0.995)
        H=[Line2D([],[],ls='--',color='k',label='Actual Ψ'),Line2D([],[],ls='',label=' ')]
        H+=[Line2D([],[],marker=ST[m]['mk'],color='k',mfc=ST[m]['mf'],ms=9,label=('14h night mean, ' if m=='none' else 'Night mean, ')+ST[m]['lab']) for m in ['none','A']]
        H+=[Line2D([],[],ls='',marker='o',ms=6,color=ST['none']['dc'],label='Hourly, no τ'),Line2D([],[],ls='',marker='o',ms=6,color=ST['A']['dc'],label='Hourly, '+ST['A']['lab']+'')]
        fig.legend(handles=H,loc='upper center',bbox_to_anchor=(0.53,0.955),ncol=3,fontsize=12.5,frameon=True,edgecolor='k',fancybox=False)
    fig.savefig(O+f'hi8_{FN}_noTau_vs_lagSplitA_noWeather_trainVOLTRA20{"" if txt else "_notext"}.png',dpi=300); plt.close(fig)
S=pd.DataFrame(rows,columns=['벽','Ψ','방법','MAPE_시간별(%)','MAPE_밤평균(%)','RMSE_밤평균'])
S.to_excel(O+f'hi8_{FN}_나눠쓰기A_수치.xlsx',index=False)
print(S.groupby('방법')[['MAPE_시간별(%)','MAPE_밤평균(%)','RMSE_밤평균']].mean().round(3).to_string())
print({s:TW[s] for s in W8})
