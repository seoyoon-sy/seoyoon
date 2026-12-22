import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
sys.argv=['x']; from common import I
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'mathtext.default':'regular','font.size':10.5,'axes.edgecolor':'#bdbdbd','axes.linewidth':.8,'xtick.color':'#666666','ytick.color':'#666666','axes.labelcolor':'#666666','text.color':'#191919'})
z=pd.read_pickle('/tmp/claude-0/s/676462878000/scratchpad/g/bchk/sun_in.pkl'); B,R='#257de0','#f47230'; J=I[:27]; prof=lambda x:(x[:744].reshape(-1,24).mean(0),x[744:].reshape(-1,24).mean(0)); h=np.arange(24)
fig,ax=plt.subplots(2,2,figsize=(11,8.2)); fig.subplots_adjust(left=.075,right=.975,top=.835,bottom=.075,hspace=.46,wspace=.2)
def base(a,t,s,y):
    a.set_title(t,loc='left',fontsize=12.5,fontweight='bold',pad=24); a.text(0,1.035,s,transform=a.transAxes,fontsize=10,color='#666666'); a.set_ylabel(y); a.grid(axis='y',color='#ebebeb',lw=.8); a.set_axisbelow(True); a.tick_params(length=0); [a.spines[k].set_visible(False) for k in ('top','right','left')]
for a,k,t,s in ((ax[0,0],'전일사','(가) 수평면 전일사','1월 VOLTRA 입력 파일과 2월 엑셀 입력값, 시간별 한 달 평균'),(ax[0,1],'동쪽벽','(나) 동쪽 벽이 받는 일사','입력값으로 계산한 값(직달 + 확산 + 지면 반사), 시간별 한 달 평균')):
    p,q=prof(z[k]); base(a,t,s,'일사 (W/m$^2$)'); a.fill_between(h,p,q,where=q>=p,interpolate=True,color=R,alpha=.12,lw=0); a.plot(h,p,color=B,lw=2); a.plot(h,q,color=R,lw=2); a.set_xlim(4,20); a.set_ylim(0,860); a.set_yticks(range(0,601,100)); a.set_xticks(range(4,21,2)); a.set_xlabel('시각 (시)'); x,y=z[k][:744].mean()*.024,z[k][744:].mean()*.024
    a.text(.985,.95,f'하루 합계 평균: 1월 {x:.2f}, 2월 {y:.2f} kWh/m$^2$  (2월이 {y/x:.2f}배)',transform=a.transAxes,ha='right',va='top',fontsize=10.5,linespacing=1.5)
dd=z['동쪽벽'].reshape(-1,24).sum(1)/1000; dT=lambda n:np.array([(20-z['외기'][k]).mean() for k in n]); rng=np.random.RandomState(0)
for a,p,q,t,s,yl,u,yy in ((ax[1,0],dd[:31],dd[31:],'(다) 하루에 동쪽 벽이 받는 일사','점 하나가 하루, 가로선은 평균','하루 합계 (kWh/m$^2$)','kWh/m$^2$',(0,5)),(ax[1,1],dT(I),dT(744+J),'(라) 밤 평균 실내외 온도차','점 하나가 하룻밤(18~07시), 실내 20 ℃, 가로선은 평균','온도차 (℃)','℃',(0,39))):
    base(a,t,s,yl); fm='{:.2f}' if u!='℃' else '{:.1f}'
    for i,(v,c,n) in enumerate(((p,B,'1월'),(q,R,'2월'))): a.scatter(i+rng.uniform(-.16,.16,len(v)),v,s=42,color=c,alpha=.75,edgecolor='white',lw=.8,zorder=3); a.plot([i-.24,i+.24],[v.mean()]*2,color='#191919',lw=2,zorder=4); a.text(i+.27,v.mean(),'평균 '+fm.format(v.mean())+f' {u}',va='center',fontsize=10.5)
    a.set_xlim(-.4,1.95); a.set_ylim(*yy); a.set_xticks([0,1],['1월','2월'],fontsize=11.5,color='#191919'); a.text(.985,.95,f'2월이 {q.mean()/p.mean():.2f}배',transform=a.transAxes,ha='right',va='top',fontsize=10.5)
fig.text(.075,.955,'2월은 햇빛이 늘고 실내외 온도차는 줄었다',fontsize=17,fontweight='bold')
fig.legend(handles=[plt.Line2D([],[],color=B,lw=3,label='1월 (31일)'),plt.Line2D([],[],color=R,lw=3,label='2월 (28일)')],loc='upper left',bbox_to_anchor=(.068,.95),ncol=2,frameon=False,fontsize=11)
P='/home/user/seoyoon/시정수_보정_정리/결과_외기조건/그림_1월2월_일사비교.png'; fig.savefig(P,dpi=200,facecolor='white')
with pd.ExcelWriter(P.replace('그림_','').replace('.png','_값.xlsx')) as e:
    pd.DataFrame({'시각':h,**{f'{k} {m}':prof(z[k])[i] for k in ('전일사','확산일사','동쪽벽','외기','대류') for i,m in enumerate(('1월','2월'))}}).round(3).to_excel(e,sheet_name='시간별_평균',index=False); pd.DataFrame({'날':np.arange(1,32),'1월 동쪽 벽 (kWh/m2)':dd[:31],'2월 동쪽 벽 (kWh/m2)':np.r_[dd[31:],[np.nan]*3],'1월 밤 온도차':np.r_[dT(I),[np.nan]*(31-len(I))],'2월 밤 온도차':np.r_[dT(744+J),[np.nan]*4]}).round(3).to_excel(e,sheet_name='날짜별',index=False)
