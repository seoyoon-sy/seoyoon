"""비난방 단계별 산점도 (paper2.phase 형식): 나눠쓰기 A (기상청 없음, 늦춤 10 h, 04~07시 평균), VOLTRA 20 ℃ 학습, 벽 하나 빼기. 모델 SVR, ANN, RF, KNN3."""
import sys,os,glob; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from analysis import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.patches import Polygon
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','axes.linewidth':0.9,'font.size':18,'xtick.major.width':0.9,'ytick.major.width':0.9})
V='/tmp/claude-0/s/676462878000/scratchpad/g/v2/'; O='/home/user/seoyoon/시정수_보정_정리/결과_상이동/'
c_=pd.concat([pd.read_pickle(f) for f in glob.glob(V+'lagC_*.pkl')]); D=c_[(c_.방법=='A')&(c_.시험=='VOLTRA 비난방')]
MODS=[('SVR','SVR'),('ANN','ANN'),('RF','RF'),('KNN3','KNN (k = 3)')]
PH=[('Non heating',[1,2]),('Heating',[3]),('Stabilized heating',list(range(4,31)))]; PHC=['#bfbfbf','#f8cbad','#c6e0b4']
def stats(d):
    e=d.예측-d.정답; return 1-(e**2).sum()/((d.정답-d.정답.mean())**2).sum(), np.sqrt((e**2).mean()), (e.abs()/d.정답).mean()*100
def box(ax,d,fs):
    r2,rm,mp=stats(d); ax.text(0.96,0.04,f'R$^2$ = {r2:.3f}\nRMSE = {rm:.4f}\nMAPE = {mp:.2f}%',transform=ax.transAxes,ha='right',va='bottom',fontsize=fs,linespacing=1.35,bbox=dict(boxstyle='square,pad=0.35',fc='white',ec='k',lw=0.9)); return r2,rm,mp
def frame(ax,txt):
    xx=np.array([0,1]); ax.plot(xx,xx,'k-',lw=1.3); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xticks([0,0.25,0.5,0.75,1]); ax.set_yticks([0,0.25,0.5,0.75,1]); ax.grid(color='0.88',lw=0.6)
    if not txt: ax.set_xticklabels([]); ax.set_yticklabels([])
    else: ax.set_xticklabels(['0','0.25','0.5','0.75','1']); ax.set_yticklabels(['0','0.25','0.5','0.75','1'])
rows=[]; nr=len(MODS); c=VD['nh'][TRAIN[0]]; t=pd.date_range('2026-01-01',periods=744,freq='h')
for txt in [True,False]:
    W,H=13,3.2+3.9*nr+1.0; fig=plt.figure(figsize=(W,H))
    top=fig.add_axes([0.25,1-2.4/H,0.52,1.6/H])
    top.axvspan(t[0],t[66],color=PHC[0]); top.axvspan(t[66],t[89],color=PHC[1]); top.axvspan(t[89],t[239],color=PHC[2])
    top.plot(t[:240],c['Tin'][:240],color='#3b3b98',lw=1.4); top.axvline(t[66],color='red',ls='--',lw=1)
    top.set_xlim(t[0],t[239]); top.set_ylim(5,25); top.set_yticks([10,15,20,25])
    top.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,3,5,7,9])); top.xaxis.set_major_formatter(mdates.DateFormatter('%-m/%-d')); top.tick_params(labelsize=13)
    if txt:
        top.set_ylabel('T$_{in}$ (°C)',fontsize=14)
        for (lab,_),(a,b) in zip(PH,[(0,66),(66,89),(89,239)]): top.text(t[(a+b)//2],8,lab,ha='center',fontsize=12)
    else: top.set_xticklabels([]); top.set_yticklabels([])
    gx0,gw,gap=0.085,0.27,0.015; yg=1-3.2/H
    for j,(m,lab) in enumerate(MODS):
        for i,(pl,ns) in enumerate(PH):
            ax=fig.add_axes([gx0+i*(gw+gap),yg-(j+1)*3.9/H+0.25/H,gw,3.5/H]); frame(ax,txt)
            if not txt or j<nr-1: ax.set_xticklabels([])
            if not txt or i>0: ax.set_yticklabels([])
            d=D[(D.모델==m)&D.밤.isin(ns)]; ax.scatter(d.정답,d.예측,s=6,c='blue',lw=0)
            if txt:
                r=box(ax,d,15); rows.append((lab,pl)+tuple(r)+(len(d),))
                if i==2: ax.text(1.04,0.5,lab,transform=ax.transAxes,rotation=270,va='center',fontsize=19)
    inv=fig.transFigure.inverted()
    for i,(a,b) in enumerate([(0,66),(66,89),(89,239)]):
        p0=inv.transform(top.transData.transform((mdates.date2num(t[a]),5))); p1=inv.transform(top.transData.transform((mdates.date2num(t[b]),5)))
        x0=gx0+i*(gw+gap); fig.patches.append(Polygon([[p0[0],p0[1]],[p1[0],p1[1]],[x0+gw,yg],[x0,yg]],closed=True,transform=fig.transFigure,fc=PHC[i],alpha=0.35,lw=0))
    if txt: fig.text(0.5,0.25/H,'Actual Ψ (W/mK)',ha='center',fontsize=20); fig.text(0.01,0.5*yg,'Predicted Ψ (W/mK)',va='center',rotation=90,fontsize=20)
    fig.savefig(O+f'phase_SVR_ANN_RF_KNN_lagSplitA_noWeather_trainVOLTRA20{"" if txt else "_notext"}.png',dpi=300); plt.close(fig)
S=pd.DataFrame(rows,columns=['모델','단계','R2','RMSE','MAPE(%)','n']); S.to_excel(O+'phase_나눠쓰기A_수치.xlsx',index=False); print(S.round(4).to_string())
