"""쉬운 설명 그림: 왜 3일 외기가 필요한가, β는 어떻게 구하나. 벽 Ψ 0.748(결로방지재 λ 7.4)."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *; from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','font.size':13})
OUT='/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/'
I=idx('14h'); W='단열재 조정 0.01+결로 방지 단열재 7.4'; c=VD['normal'][W]; r=rep_of(c,'14h')
Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]; eo=emaf(To,22)
fig,ax=plt.subplots(2,2,figsize=(17,12)); a,b,cc,d=ax.ravel()
A,B=10,21   # 밤 11, 밤 22 (0부터 셈)
for j,col,lab in [(A,'tab:orange','밤 11'),(B,'tab:blue','밤 22')]:
    h0=I[j][0]; t=np.arange(-72,14); a.plot(t,To[h0-72:h0+14],color=col,lw=2.2,label=f'{lab}: 오늘 밤 평균 {To[I[j]].mean():.1f} ℃, 이전 3일 평균 {To[h0-72:h0].mean():.1f} ℃')
a.axvspan(0,13,color='0.85'); a.text(6.5,4,'측정하는\n오늘 밤',ha='center',fontsize=12)
a.set_xlabel('오늘 밤 18시 기준 시간 (h)'); a.set_ylabel('바깥온도 (℃)'); a.legend(loc='lower left',fontsize=11.5); a.set_xlim(-72,14)
a.set_title('① 같은 벽, 오늘 밤 바깥온도는 거의 같은데 3일 전부터가 다름',loc='left',fontsize=14)
# ②
x=np.arange(2); w=0.35
r0=[(dTs/dT)[I[j]].mean() for j in (A,B)]; r1=[(dTs*dT/(Ti-eo))[I[j]].mean()/dT[I[j]].mean() for j in (A,B)]
b.bar(x-w/2,r0,w,color=['tab:orange','tab:blue'],alpha=0.45,edgecolor='k',label='보정 없음')
b.bar(x+w/2,r1,w,color=['tab:orange','tab:blue'],edgecolor='k',hatch='//',label='3일 외기로 보정 (τ 22 h)')
for i in range(2):
    b.text(x[i]-w/2,r0[i]+0.003,f'{r0[i]:.3f}',ha='center'); b.text(x[i]+w/2,r1[i]+0.003,f'{r1[i]:.3f}',ha='center')
b.set_xticks(x); b.set_xticklabels([f'밤 11 (ΔT {dT[I[A]].mean():.1f} ℃)',f'밤 22 (ΔT {dT[I[B]].mean():.1f} ℃)'])
b.set_ylim(0.15,0.215); b.set_ylabel('표면온도차 / 실내외 온도차'); b.legend(loc='upper left',fontsize=11.5)
b.set_title('② 보정 없으면 같은 벽인데 비율이 14 % 다름 -> 보정하면 거의 같음',loc='left',fontsize=14)
b.set_xlabel('이전 3일이 추웠던 밤 22: 콘크리트가 아직 차가움 -> 열교 표면이 더 차가움 -> 표면온도차 큼',fontsize=12)
# ③ 기억
tau=22; e=lambda h:np.exp(-h/tau); wts=[1-e(24),e(24)-e(48),e(48)-e(72),e(72)]
cc.bar(['오늘\n(0~24 h 전)','어제\n(24~48 h 전)','그제\n(48~72 h 전)','그 이전\n(72 h 넘게)'],np.array(wts)*100,color=['#2c6fbb','#6b9bd1','#a9c5e8','#dde8f5'],edgecolor='k')
for i,v in enumerate(wts): cc.text(i,v*100+1.5,f'{v*100:.0f} %',ha='center',fontsize=14)
cc.set_ylim(0,80); cc.set_ylabel('벽이 기억하는 비중 (%)')
cc.set_title('③ 벽(콘크리트)이 바깥 날씨를 기억하는 비중 (τ 22 h)',loc='left',fontsize=14)
cc.text(1.5,60,'3일치를 알면 96 %를 앎\n-> 그래서 측정 전 3일 외기가 필요',ha='center',fontsize=13,bbox=dict(fc='0.95',ec='0.6',boxstyle='round'))
# ④ β
st=pd.read_pickle('step30.pkl'); s=[v for (nm,_),v in st.items() if nm==W][0]
q=(s['Tp']-s['T'][:,r])/(s['Tin']-s['Tout']); qs=q[600:].mean(); y=(q/qs-1)*100; xx=(s['Tin']-emaf(s['Tin'],23))/(s['Tin']-s['Tout'])*100
h=np.arange(-12,120); k=240+h
d.plot(h,xx[k],color='tab:orange',lw=2.2,label='실내 최근 상승분 (실내 - 실내 이동평균) / 실내외 온도차')
d.plot(h,y[k],color='k',lw=2.2,label='표면온도차가 정상보다 큰 정도 (튐)')
d.plot(h,0.769*xx[k],color='tab:red',lw=1.6,ls='--',label='주황 곡선 × 0.769')
d.axhline(0,color='0.5',lw=0.8); d.set_xlim(-12,120)
d.set_xlabel('실내를 13 -> 20 ℃로 올린 뒤 시간 (h)  [VOLTRA, 바깥 0 ℃ 고정]'); d.set_ylabel('%')
d.set_title('④ β: 튐(검정)이 실내 최근 상승분(주황)의 몇 배인가 -> 0.769배',loc='left',fontsize=14)
d.legend(loc='upper right',fontsize=11)
d.text(50,14,'두 곡선이 같은 모양으로 줄어듦\n-> 한 숫자(β)를 곱하면 겹침\n학습 30벽의 β 중앙값 = 0.846',fontsize=12.5,bbox=dict(fc='0.95',ec='0.6',boxstyle='round'))
fig.suptitle(f'쉬운 설명: 왜 측정 전 3일 외기가 필요한가 (①②③), β는 어떻게 구하나 (④)  -  벽 Ψ {PSI[W]:.3f} W/(m·K), ①② VOLTRA 실내 20 ℃ 30일',fontsize=15)
fig.tight_layout(); fig.savefig(OUT+'쉬운설명_3일외기_β.png',dpi=200); print(r0,r1)
