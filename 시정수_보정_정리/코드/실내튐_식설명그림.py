"""실내 튐 보정 식 설명 그림. 벽 Ψ 0.748(결로방지재 λ 7.4). ①~③, ⑥ VOLTRA 비난방 시나리오, ④⑤ VOLTRA 실내 계단 실험."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *; from tauwall import emaf, pick
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','axes.linewidth':0.9,'font.size':12})
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'; OUT='/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/'
st=pd.read_pickle(O+'step30.pkl'); F=pd.read_pickle(O+'fit30.pkl'); MB,MT=F.β.median(),int(F.τ_i.median())
W='단열재 조정 0.01+결로 방지 단열재 7.4'; r=rep_of(VD['normal'][W],'14h'); tau=pick(VD['normal'][W],'14h'); I=idx('14h')
n=VD['nh'][W]; Ti,To=n['Tin'],n['Tout']; eo=emaf(To,tau); ei=emaf(Ti,MT); dTs=n['Tp']-n['T'][:,r]; dT=Ti-To
BL,OR,GR='tab:blue','tab:orange','tab:green'
fig=plt.figure(figsize=(18,13.5)); gs=fig.add_gridspec(3,3,height_ratios=[0.45,1,1],hspace=0.45,wspace=0.25)
top=fig.add_subplot(gs[0,:]); top.axis('off')
Y=0.74; FS=24
top.text(0.0,Y,'보정된 비율  =',ha='left',va='center',fontsize=FS)
top.text(0.175,Y,'ΔTs   ÷   [',ha='left',va='center',fontsize=FS)
top.text(0.30,Y,' Ti - To_eff ',ha='left',va='center',fontsize=FS,bbox=dict(fc='#d6e6f5',ec=BL,lw=2,boxstyle='round'))
top.text(0.445,Y,'+',ha='left',va='center',fontsize=FS)
top.text(0.47,Y,' β × (Ti - Ti_eff) ',ha='left',va='center',fontsize=FS,bbox=dict(fc='#fde3c8',ec=OR,lw=2,boxstyle='round'))
top.text(0.665,Y,']',ha='left',va='center',fontsize=FS)
top.text(0.175,0.30,'ΔTs = 표면온도차\n(일반 벽 - 열교)',ha='left',va='center',fontsize=12.5)
top.text(0.30,0.30,'바깥 몫 (기존 τ 보정)\nTo_eff: 바깥 이동평균, τ_o',ha='left',va='center',fontsize=12.5,color=BL)
top.text(0.47,0.30,'실내 몫 (실내 튐 보정)\nTi_eff: 실내 이동평균, τ_i\nβ: 실내 변화에 대한 튐의 세기',ha='left',va='center',fontsize=12.5,color='#b35900')
top.text(0.715,0.55,'이동평균 = 벽이 기억하는 온도\nEMA_t = EMA_t-1 + a × (T_t - EMA_t-1)\na = 1 - exp(-1/τ)\nτ 23 h이면 a = 0.0425\n(매시간 차이의 4.25 %만 따라감)',ha='left',va='center',fontsize=12.5,bbox=dict(fc='0.95',ec='0.6',boxstyle='round'))
top.text(0.0,-0.12,'실내온도가 일정하면 Ti - Ti_eff = 0 이라 실내 몫이 사라짐 -> 교차검증, 독립 테스트 입력은 기존과 완전히 같음',fontsize=12.5,color='0.25')
h=np.arange(len(Ti)); hs=slice(0,145); nb=lambda ax:[ax.axvspan(I[j][0],I[j][-1],color='0.85',alpha=0.6,lw=0) for j in range(6)]
a=fig.add_subplot(gs[1,0]); nb(a)
a.plot(h[hs],To[hs],color='0.5',lw=1.2,label='바깥온도 To'); a.plot(h[hs],eo[hs],color=BL,lw=2.2,label=f'바깥 이동평균 To_eff (τ_o {tau} h)')
a.set_xlabel('시간 (h), 회색 띠 = 야간 18~07시'); a.set_ylabel('℃'); a.legend(loc='upper right',fontsize=10)
a.set_title('① 바깥 몫: 벽은 바깥 날씨를 늦게 느낌',loc='left',fontsize=13)
b=fig.add_subplot(gs[1,1]); nb(b)
b.plot(h[hs],Ti[hs],color='k',lw=1.4,label='실내온도 Ti'); b.plot(h[hs],ei[hs],color=OR,lw=2.2,label=f'실내 이동평균 Ti_eff (τ_i {MT} h)')
b.fill_between(h[hs],ei[hs],Ti[hs],where=Ti[hs]>ei[hs],color=OR,alpha=0.25,label='Ti - Ti_eff (최근에 오른 만큼)')
b.axvline(66,color='r',ls='--',lw=1); b.text(69,15.0,'난방 시작',color='r',fontsize=11)
b.set_xlabel('시간 (h), 회색 띠 = 야간 18~07시'); b.set_ylabel('℃'); b.legend(loc='upper left',fontsize=10)
b.set_title('② 실내 몫: 난방을 막 켜면 생기는 간격',loc='left',fontsize=13)
c=fig.add_subplot(gs[1,2]); nb(c)
c.fill_between(h[hs],0,(Ti-eo)[hs],color=BL,alpha=0.45,label='바깥 몫 Ti - To_eff')
c.fill_between(h[hs],(Ti-eo)[hs],(Ti-eo+MB*(Ti-ei))[hs],color=OR,alpha=0.6,label=f'실내 몫 β × (Ti - Ti_eff), β {MB:.3f}')
c.plot(h[hs],dT[hs],color='k',lw=1,ls=':',label='실내외 온도차 Ti - To (보정 없음)')
c.set_xlabel('시간 (h), 회색 띠 = 야간 18~07시'); c.set_ylabel('분모 (℃)'); c.legend(loc='lower right',fontsize=10)
c.set_title('③ 분모 = 두 몫의 합 (주황은 난방 직후에만 생김)',loc='left',fontsize=13)
# ④ β 재기
cs=[v for (nm,_),v in st.items() if nm==W][0]; q=(cs['Tp']-cs['T'][:,r])/(cs['Tin']-cs['Tout']); qs=q[600:].mean()
bw,tw=F.loc[W,'β'],int(F.loc[W,'τ_i']); x=((cs['Tin']-emaf(cs['Tin'],tw))/(cs['Tin']-cs['Tout'])); y=q/qs-1; hh=np.arange(241,441)
d=fig.add_subplot(gs[2,0]); sc=d.scatter(x[hh],y[hh],c=hh-240,cmap='viridis',s=18,zorder=3)
xx=np.linspace(0,0.35,10); d.plot(xx,bw*xx,color='r',lw=2,label=f'기울기 β = Σxy / Σxx = {bw:.3f}')
for k in (1,12,24,48): d.annotate(f'{k} h',(x[240+k],y[240+k]),xytext=(8,-14),textcoords='offset points',fontsize=10)
cb=plt.colorbar(sc,ax=d,pad=0.01); cb.set_label('계단 뒤 시간 (h)')
d.set_xlabel('x = 최근 변화 = (Ti - Ti_eff) / ΔT'); d.set_ylabel('y = 튐 = 비율 / 정상 비율 - 1'); d.legend(loc='upper left',fontsize=10.5)
d.set_title('④ β 재기: 실내 13 -> 20 ℃ 계단 실험, 점 200개의 기울기',loc='left',fontsize=13)
# ⑤ τ_i 고르기
e=fig.add_subplot(gs[2,1]); R=[]
for t in range(1,121):
    xt=((cs['Tin']-emaf(cs['Tin'],t))/(cs['Tin']-cs['Tout']))[hh]; bb=(xt@y[hh])/(xt@xt); R.append(1-((y[hh]-bb*xt)**2).sum()/((y[hh]-y[hh].mean())**2).sum())
e.plot(range(1,121),R,color='k',lw=2); e.axvline(tw,color='r',ls='--'); e.text(tw+2,0.1,f'τ_i = {tw} h (R² {max(R):.2f})',color='r',fontsize=11.5)
e.set_ylim(0,1.02); e.set_xlabel('실내 이동평균의 τ_i (h)'); e.set_ylabel('④ 직선이 맞는 정도 R²')
e.set_title('⑤ τ_i 고르기: 직선이 가장 잘 맞는 값',loc='left',fontsize=13)
e.text(45,0.25,f'학습 30벽에 ④⑤ 반복\n중앙값: β {MB:.3f}, τ_i {MT} h (대표값)\nΨ 정답, 시험 데이터는 쓰지 않음',fontsize=11.5,bbox=dict(fc='0.95',ec='0.6',boxstyle='round'))
# ⑥ 결과
f=fig.add_subplot(gs[2,2]); m=VD['normal'][W]; d0=m['Tin']-m['Tout']; s0=m['Tp']-m['T'][:,r]; DA0=m['Tin']-emaf(m['Tout'],tau)
nn=np.arange(1,11)
for lab,yv,y0,col,mk in [('보정 없음',dTs/dT,s0/d0,'0.5','o'),('바깥 몫만',dTs/(Ti-eo),s0/DA0,BL,'s'),('바깥 몫 + 실내 몫',dTs/(Ti-eo+MB*(Ti-ei)),s0/DA0,GR,'D')]:
    f.plot(nn,(yv[I].mean(1)/np.median(y0[I].mean(1)))[:10],marker=mk,color=col,lw=1.6,ms=7,label=lab)
f.axvspan(2.5,3.5,color='#f8cbad',alpha=0.7); f.text(3,1.45,'난방\n직후',ha='center',fontsize=10.5); f.axhline(1,color='k',lw=0.8)
f.set_xticks(nn); f.set_ylim(0.7,1.6); f.set_xlabel('밤 번호'); f.set_ylabel('밤 평균 비율 / 정상 데이터 중앙값'); f.legend(loc='upper right',fontsize=10.5)
f.set_title('⑥ 결과: 난방 직후 밤도 정상값(1) 근처로',loc='left',fontsize=13)
fig.suptitle(f'실내 튐 보정 식 풀어 보기 (벽 Ψ {PSI[W]:.3f} W/(m·K); ①②③⑥ VOLTRA 비난방 시나리오, ④⑤ VOLTRA 실내 계단 실험, 바깥 0 ℃ 일정)',fontsize=15,y=0.995)
fig.savefig(OUT+'실내튐보정_식설명.png',dpi=200,bbox_inches='tight'); print('ok')
