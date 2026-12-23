"""ev_five.py의 예측값으로 그림 6장과 표를 만든다."""
import sys; sys.argv=['x']
import numpy as np,pandas as pd,os,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
O='/tmp/claude-0/s/676462878000/scratchpad/g/bchk/'; P='/home/user/seoyoon/시정수_보정_정리/결과_논문그림/다섯시험_그래프/'; os.makedirs(P,exist_ok=True)
D=pd.read_pickle(O+'ev_five.pkl'); MOD=['2차다항','ANN','KNN3','RF','SVR']; ML={'2차다항':'2nd-order polynomial','ANN':'ANN','KNN3':'KNN','RF':'RF','SVR':'SVR'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c2c2c2','xtick.color':'#666666','ytick.color':'#666666','axes.labelcolor':'#191919','text.color':'#191919'})
BL,OR,AQ,GY='#257de0','#f47230','#00b894','#8c8c8c'; R2=lambda g:r2_score(g['정답'],g['예측']); RM=lambda g:float(np.sqrt(((g['예측']-g['정답'])**2).mean()))
SET=[('LOCO 20','1_LOCO_20C','Leave-one-wall-out cross-validation (30 walls, indoor 20 °C, VOLTRA)'),('Independent','2_Independent','Independent test (10 walls, indoor 20 °C, VOLTRA)'),('Non-heating','3_NonHeating','Non-heating period (30 walls, leave-one-wall-out, VOLTRA)'),('18','4_LOCO_18C','Indoor 18 °C (30 walls, leave-one-wall-out, emulator)'),('22','5_LOCO_22C','Indoor 22 °C (30 walls, leave-one-wall-out, emulator)')]
a_,b_=.2,1.0; psi=r'$\Psi$'
for t,fn,ti in SET:
    nh=t=='Non-heating'; rows=[('None','No correction'),('Outdoor','Outdoor history (22 h)')]+([('Outdoor+beta','Outdoor history (22 h)\n+ indoor-rise term β')] if nh else [])
    f,ax=plt.subplots(len(rows),5,figsize=(13.2,2.75*len(rows)+.75),sharex=True,sharey=True,squeeze=False)
    for i,(m,ml) in enumerate(rows):
        for j,n in enumerate(MOD):
            x=ax[i,j]; g=D[(D['시험']==t)&(D['방법']==m)&(D['모델']==n)]; x.plot([a_,b_],[a_,b_],'--',c='#666666',lw=1.2,zorder=3)
            for ph,c,s,al,z in ([('안정',BL,9,.22,1),('난방 전',AQ,12,.7,4),('난방 직후',OR,16,.95,5)] if nh else [(None,BL,9,.25,1)]):
                h=g if ph is None else g[g['구간']==ph]; x.scatter(h['정답'],h['예측'].clip(a_,b_),s=s,c=c,alpha=al,lw=0,zorder=z,rasterized=True)
            out=int(((g['예측']<a_)|(g['예측']>b_)).sum()); s=f'R² = {R2(g):.3f}\nRMSE = {RM(g):.3f}'
            if nh: q=g[g['구간']=='난방 직후']; x.text(.98,.03,f'Onset night\nR² = {R2(q):.3f}\nRMSE = {RM(q):.3f}',transform=x.transAxes,ha='right',va='bottom',fontsize=8,color='#191919')
            x.text(.04,.97,s,transform=x.transAxes,va='top',fontsize=8.5)
            if out: x.text(.98,.03 if not nh else .36,f'{out} points beyond axis',transform=x.transAxes,ha='right',va='bottom',fontsize=7,color='#666666')
            x.set_xlim(a_+.08,.9); x.set_ylim(a_,b_); x.set_aspect('auto'); x.grid(c='#e7e7e7',lw=.7); x.set_axisbelow(True)
            if i==0: x.set_title(ML[n],fontsize=10,fontweight='bold')
            if i==len(rows)-1: x.set_xlabel(f'True {psi} (W/(m·K))')
            if j==0: x.set_ylabel(ml+f'\n\nPredicted {psi} (W/(m·K))')
    top=1-.02/(2.75*len(rows)+.75); f.suptitle(ti,x=.01,ha='left',fontsize=11.5,fontweight='bold',y=.995)
    if nh:
        H=[plt.Line2D([],[],marker='o',ls='',c=c,ms=6,label=l) for c,l in ((AQ,'Before heating (nights 1–2)'),(OR,'Onset night (night 3)'),(BL,'Stable (nights 4–30)'))]; f.legend(handles=H,loc='upper right',ncol=3,frameon=False,fontsize=9,bbox_to_anchor=(.995,1.0))
    f.tight_layout(rect=(0,0,1,top)); f.savefig(P+fn+'.png',dpi=220,facecolor='w'); plt.close(f)
# 요약
f,ax=plt.subplots(1,5,figsize=(13.2,3.3),sharey=True); SH={'LOCO 20':'Cross-validation\n20 °C','Independent':'Independent test\n20 °C','Non-heating':'Non-heating\n(with β)','18':'Indoor 18 °C','22':'Indoor 22 °C'}
for x,(t,_,_) in zip(ax,SET):
    for i,n in enumerate(MOD):
        g=D[(D['시험']==t)&(D['모델']==n)]; u=RM(g[g['방법']=='None']); v=RM(g[g['방법']=='Outdoor+beta']); x.plot([v,u],[i,i],c='#c2c2c2',lw=2,zorder=1); x.scatter([u],[i],s=52,c=GY,edgecolor='w',lw=1.2,zorder=2); x.scatter([v],[i],s=52,c=BL,edgecolor='w',lw=1.2,zorder=3)
        x.text(v-.006,i,f'{v:.3f}',ha='right',va='center',fontsize=8.5); x.text(u+.006,i,f'{u:.3f}',ha='left',va='center',fontsize=8.5,color='#666666')
    x.set_xlim(-.052,.25); x.spines['left'].set_visible(False); x.axvline(0,c='#c2c2c2',lw=1,zorder=0); x.set_title(SH[t],fontsize=10,fontweight='bold'); x.grid(axis='x',c='#e7e7e7',lw=.7); x.set_axisbelow(True); x.set_xlabel('RMSE (W/(m·K))'); x.set_xticks([0,.1,.2]); x.tick_params(axis='y',length=0)
ax[0].set_yticks(range(5)); ax[0].set_yticklabels([ML[n] for n in MOD],color='#191919'); ax[0].set_ylim(4.5,-.5)
f.legend(handles=[plt.Line2D([],[],marker='o',ls='',c=c,ms=7,label=l) for c,l in ((GY,'No correction'),(BL,'With correction'))],loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(.995,1.0)); f.suptitle('Prediction error before and after correction',x=.01,ha='left',fontsize=11.5,fontweight='bold',y=.985); f.tight_layout(rect=(0,0,1,1)); f.savefig(P+'0_Summary_RMSE.png',dpi=220,facecolor='w')
# 표
KT={'LOCO 20':'교차검증 20 ℃ (VOLTRA)','Independent':'독립 10벽 20 ℃ (VOLTRA)','Non-heating':'비난방 (VOLTRA)','18':'실내 18 ℃ (모사기)','22':'실내 22 ℃ (모사기)'}; KM={'None':'보정 없음','Outdoor':'외기 이력 22 h','Outdoor+beta':'외기 이력 22 h + β 0.839'}
T=[(KT[t],p,n,KM[m],R2(g),RM(g),(g['예측']-g['정답']).mean(),len(g)) for t,_,_ in SET for p in (['전체']+(['난방 전','난방 직후','안정'] if t=='Non-heating' else [])) for n in MOD for m in KM for g in [D[(D['시험']==t)&(D['모델']==n)&(D['방법']==m)&((D['구간']==p)|(p=='전체'))]]]
pd.DataFrame(T,columns=['시험','밤 구간','모델','방법','R²','RMSE (W/(m·K))','평균 차이 예측-정답 (W/(m·K))','자료 수']).round(4).to_excel(P+'표_모델별_성능.xlsx',index=False); print(os.listdir(P))
