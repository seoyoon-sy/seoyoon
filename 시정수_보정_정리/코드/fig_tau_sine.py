import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import numpy as np
from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','font.size':13})
O='/home/user/seoyoon/논문그림_실내온도18_22/시정수_원리그림/'
P=24; TAU=22; Ti=20; A=5; M=-2
t=np.arange(24*40,dtype=float); To=M+A*np.sin(2*np.pi*t/P); E=emaf(To,TAU)
w=t>=24*36  # periodic steady part
tt=t[w]-t[w][0]; to=To[w]; e=E[w]
# measured lag and amplitude (hourly discrete)
amp=(e.max()-e.min())/(to.max()-to.min())
# lag via fine cross-correlation using sinusoid fit
s=np.sin(2*np.pi*t[w]/P); c=np.cos(2*np.pi*t[w]/P); X=np.c_[s,c,np.ones_like(s)]; b=np.linalg.lstsq(X,e,rcond=None)[0]
ph=np.arctan2(-b[1],b[0]); lag=ph/(2*np.pi)*P; ampfit=np.hypot(b[0],b[1])/A
th_lag=P/(2*np.pi)*np.arctan(2*np.pi*TAU/P); th_amp=1/np.sqrt(1+(2*np.pi*TAU/P)**2)
print('discrete EMA: lag %.2f h amp %.3f | continuous formula: lag %.2f h amp %.3f'%(lag,ampfit,th_lag,th_amp))
dT=Ti-to; dE=Ti-e; k=dT/dE; print('k range %.3f-%.3f'%(k.min(),k.max()))
taus=np.linspace(0.1,120,500); LAG=P/(2*np.pi)*np.arctan(2*np.pi*taus/P); AMP=1/np.sqrt(1+(2*np.pi*taus/P)**2)
fig,ax=plt.subplots(2,2,figsize=(15,10)); fig.subplots_adjust(hspace=0.35,wspace=0.25,left=0.07,right=0.93,top=0.9,bottom=0.08)
fig.suptitle('밖 온도를 24시간 사인파로 주고 시정수 공식(τ = 22시간)에 넣으면',fontsize=18,fontweight='bold')
a=ax[0,0]; a.plot(tt,to,color='#4472c4',lw=2,label='밖 온도 (사인파, 평균 -2 ℃, 진폭 5 ℃)'); a.plot(tt,e,color='#c00000',lw=3,label='벽이 느끼는 밖 온도')
p0=tt[np.argmax(to[24:48])+24]; p1=p0+lag
a.axvline(p0,color='#4472c4',ls=':',lw=1.2); a.axvline(p1,color='#c00000',ls=':',lw=1.2)
a.annotate('',xy=(p1,4.6),xytext=(p0,4.6),arrowprops=dict(arrowstyle='<->',lw=1.5))
a.text((p0+p1)/2,5.0,f'약 {lag:.1f}시간 늦음',ha='center',fontsize=12)
a.set_title('(a) 늦어지고 작아져요',loc='left'); a.set_xlabel('시간 (h)'); a.set_ylabel('온도 (℃)'); a.set_ylim(-8,6.5); a.legend(loc='lower left',fontsize=11)
a.text(0.98,0.97,f'출렁임 크기: 5 ℃ → {A*ampfit:.2f} ℃ ({ampfit:.2f}배)',transform=a.transAxes,ha='right',va='top',fontsize=12,bbox=dict(fc='white',ec='0.6'))
a=ax[0,1]; a.plot(tt,dT,color='#4472c4',lw=2,label='지금 온도차 = 20 - 밖'); a.plot(tt,dE,color='#c00000',lw=3,label='벽이 느끼는 온도차 = 20 - 빨강')
a.set_title('(b) 온도차 두 개',loc='left'); a.set_xlabel('시간 (h)'); a.set_ylabel('온도차 (℃)'); a.legend(loc='lower left',fontsize=11); a.set_ylim(14,30)
a=ax[1,0]; a.plot(tt,k,color='#7030a0',lw=2.5); a.axhline(1,color='k',lw=0.8)
a.set_title(f'(c) 보정계수 k = 파랑 ÷ 빨강 ({k.min():.2f} ~ {k.max():.2f})',loc='left'); a.set_xlabel('시간 (h)'); a.set_ylabel('k')
a=ax[1,1]; a2=a.twinx(); a.plot(taus,LAG,color='#2f5597',lw=2.5); a2.plot(taus,AMP,color='#e36c09',lw=2.5)
a.axhline(6,color='#2f5597',ls='--',lw=1); a.text(118,6.15,'1차 모델의 최대 늦음 = 6시간 (24시간의 1/4)',ha='right',fontsize=11,color='#2f5597')
a.axvline(TAU,color='k',ls=':',lw=1.2); a.plot([TAU],[th_lag],'o',color='#2f5597',ms=8); a2.plot([TAU],[th_amp],'o',color='#e36c09',ms=8)
a.text(TAU+2,th_lag-1.35,f'τ = 22 h (연속 공식)\n늦음 {th_lag:.1f} h, 크기 {th_amp:.2f}배\n(1시간 간격 계산: {lag:.1f} h, {ampfit:.2f}배)',fontsize=11.5)
a.set_ylim(0,7); a2.set_ylim(0,1.05); a.set_xlim(0,120)
a.set_xlabel('시정수 τ (h)'); a.set_ylabel('24시간 출렁임이 늦어지는 시간 (h)',color='#2f5597'); a2.set_ylabel('24시간 출렁임 크기 비',color='#e36c09'); a2.tick_params(direction='in')
a.set_title('(d) 시정수에 따라 늦음과 크기가 어떻게 바뀌나',loc='left')
fig.savefig(O+'시정수_사인파_적용.png',dpi=200)
