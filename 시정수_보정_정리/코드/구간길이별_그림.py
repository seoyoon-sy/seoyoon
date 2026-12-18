import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'font.size':13})
O='/home/user/seoyoon/시정수_보정_정리/결과_측정구간/'
R=pd.read_pickle('winST2.pkl'); R['k']=R.시험+'/'+R.단계
M=R.groupby(['k','길이','시작']).agg(R2=('R2','mean'),RMSE=('RMSE','mean')).reset_index()
BL,GR,DK='#257de0','#8a8a8a','#3a3a3a'
SETS={'main':[('LOCO/전체','(a) Cross-validation, 30 training walls'),('독립 10벽/전체','(b) Independent 10 walls'),
              ('VOLTRA 비난방/비난방 전','(c) Non-heating, before heating (nights 1–2)'),('VOLTRA 비난방/난방 직후','(d) Heating onset (night 3)'),
              ('VOLTRA 비난방/안정','(e) Stabilized heating (nights 4–30)')],
      'indoor':[('모사 18 ℃ LOCO/전체','(a) Indoor 18 °C, emulator, cross-validation'),('모사 22 ℃ LOCO/전체','(b) Indoor 22 °C, emulator, cross-validation')]}
out=[]
for nm,P in SETS.items():
  for met,yl in [('R2','R²'),('RMSE','RMSE (W/(m·K))')]:
    worst=(lambda s:s.min()) if met=='R2' else (lambda s:s.max())
    nr,nc=(2,3) if nm=='main' else (1,2)
    fig,axs=plt.subplots(nr,nc,figsize=(18,10.5) if nm=='main' else (13,5.6)); axs=np.atleast_1d(axs).ravel()
    for ax,(k,tt) in zip(axs,P):
        q=M[M.k==k]; g=q.groupby('길이')[met]; L=np.arange(1,15)
        lo,hi,w=g.min().values,g.max().values,g.apply(worst).values
        ax.fill_between(L,lo,hi,color='#ececec',lw=0)
        ax.scatter(q.길이,q[met],s=22,color=GR,alpha=.75,lw=0,zorder=2)
        ax.plot(L,w,color=DK,lw=2,zorder=3)
        v14=q[q.길이==14][met].iloc[0]
        ax.scatter([14],[v14],s=140,color=BL,zorder=4,edgecolor='white',lw=2)
        ax.annotate(f'14 h: {v14:.3f}',(14,v14),xytext=(-14,14 if met=='R2' else -24),textcoords='offset points',ha='right',fontsize=12,color='#1a1a1a',bbox=dict(boxstyle='round,pad=0.2',fc='white',ec='none',alpha=.9),zorder=5)
        ax.set_title(tt,loc='left',fontsize=13.5); ax.set_xticks(L); ax.set_xlabel('Window length (h), all start times within 18:00–07:59'); ax.set_ylabel(yl)
        ax.grid(axis='y',color='#e7e7e7'); ax.set_axisbelow(True)
        for s in ['top','right']: ax.spines[s].set_visible(False)
        yr=ax.get_ylim()
        if met=='R2' and yr[0]<-0.35: ax.set_ylim(-0.35,yr[1])
        for Lh,a,b,c in zip(L,lo,hi,w): out.append((nm,met,k,Lh,a,b,c))
    H=[Line2D([],[],marker='o',ls='',color=GR,label='One window start time (mean of 5 models)'),Patch(color='#ececec',label='Range over start times'),
       Line2D([],[],color=DK,lw=2,label='Worst start time ('+('lowest R²' if met=='R2' else 'highest RMSE')+')'),
       Line2D([],[],marker='o',ls='',ms=12,color=BL,markeredgecolor='white',label='14 h (18:00–07:59), paper method')]
    if nm=='main':
        axs[-1].axis('off'); axs[-1].legend(handles=H,loc='center',frameon=False,fontsize=13)
        axs[-1].text(0.5,0.12,'Trained on VOLTRA 20 °C, 30 walls,\nJanuary weather, no correction.\nTests (c)–(e): VOLTRA non-heating case.',ha='center',va='center',fontsize=12,transform=axs[-1].transAxes,color='#3a3a3a')
        fig.tight_layout()
    else:
        fig.legend(handles=H,loc='upper center',ncol=2,frameon=False,fontsize=12); fig.tight_layout(rect=(0,0,1,0.84))
    fig.savefig(O+f'구간길이별_{met}_{"본문" if nm=="main" else "실내18_22"}.png',dpi=300); plt.close(fig)
pd.DataFrame(out,columns=['그림','지표','시험','길이','최소','최대','최악']).to_excel(O+'구간길이별_수치.xlsx',index=False)
