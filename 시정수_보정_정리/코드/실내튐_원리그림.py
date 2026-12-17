"""실내 튐 보정(방법 C)의 원리 그림 4장. 학습 30벽 계단 응답(VOLTRA) + VOLTRA 비난방 시나리오."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *; from tauwall import emaf, pick
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','axes.linewidth':0.9,'font.size':12})
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'; OUT='/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/'
st=pd.read_pickle(O+'step30.pkl'); F=pd.read_pickle(O+'phys2.pkl'); MB,MT=F.β.median(),int(F.τ_i.median())
W='단열재 조정 0.01+결로 방지 단열재 7.4'; c=[v for (n,_),v in st.items() if n==W][0]
r=rep_of(VD['normal'][W],'14h'); Tp,Tb,Ti,To=c['Tp'],c['T'][:,r],c['Tin'],c['Tout']
h=np.arange(len(Ti))-240; sl=slice(240-24,240+144)
fig,ax=plt.subplots(2,2,figsize=(15,10.5)); a,b,cc,d=ax.ravel()
# (a) 표면별 응답
a.plot(h[sl],(Tp[sl]-Tp[239])/7,color='tab:blue',lw=2,label='일반 벽 표면 (EPS 180 mm 뒤에 콘크리트)')
a.plot(h[sl],(Tb[sl]-Tb[239])/7,color='tab:red',lw=2,label='열교 표면 (콘크리트에 바로 붙음)')
a.plot(h[sl],(Ti[sl]-13)/7,color='k',lw=1,ls='--',label='실내온도 (13 -> 20 ℃)')
for t in (1,24): a.axvline(t,color='0.6',lw=0.8,ls=':')
a.text(2,0.06,'1시간: 일반 0.50, 열교 0.13',fontsize=11); a.text(25,0.55,'24시간: 일반 0.94, 열교 0.65',fontsize=11)
a.set_xlim(-24,144); a.set_ylim(-0.05,1.1); a.set_xlabel('실내온도 계단 뒤 시간 (h)'); a.set_ylabel('따라간 비율 (표면 상승 / 실내 상승 7 ℃)')
a.set_title('① 실내온도가 갑자기 오르면: 일반 벽은 빨리, 열교는 늦게 따라감',loc='left',fontsize=12.5); a.legend(loc='lower right',fontsize=10.5)
# (b) 비율 튐과 보정
q=(Tp-Tb)/(Ti-To); qs=q[600:].mean()
D=(Ti-emaf(To,pick(VD['normal'][W],'14h')))+MB*(Ti-emaf(Ti,MT))
b.plot(h[sl],q[sl]/qs,color='0.4',lw=2,label='보정 전 (바깥 τ 보정만 해도 같음: 바깥 0 ℃ 일정)')
b.plot(h[sl],(1+MB*(Ti-emaf(Ti,MT))/(Ti-To))[sl],color='tab:orange',lw=1.5,ls='--',label=f'식이 예상한 튐: 1 + β(Ti - Ti의 이동평균)/ΔT')
b.plot(h[sl],((Tp-Tb)/D)[sl]/qs,color='tab:green',lw=2.2,label='실내 튐 보정 뒤')
b.axhline(1,color='k',lw=0.8); b.set_xlim(-24,144); b.set_ylim(0.6,2.4)
b.set_xlabel('실내온도 계단 뒤 시간 (h)'); b.set_ylabel('표면온도차 / 실내외 온도차 (정상값 = 1)')
b.set_title(f'② 그래서 표면온도차가 튐 -> 보정하면 평평해짐 (대표 β = {MB:.3f}, τ_i = {MT} h)',loc='left',fontsize=12.5); b.legend(loc='upper right',fontsize=10)
# (c) β = E/S - 1
g19=F['맞춤 R2']>0.95; g19&=~F.index.str.contains('0.0001'); lo=F.index.str.contains('0.0001'); mid=~g19&~lo
E=F.loc[g19,'E=(β+1)q_ss'].median(); S=np.linspace(0.12,0.26,100)
cc.plot(S,E/S-1,color='k',lw=1.5,label=f'β = E/S - 1, E = {E:.3f} (19개 벽 중앙값)')
cc.scatter(F.q_ss[g19],F.β[g19],color='tab:green',s=40,zorder=3,label='결로방지재 λ ≥ 1.6 (19개): 식에 맞음')
cc.scatter(F.q_ss[mid],F.β[mid],color='tab:purple',marker='s',s=36,zorder=3,label='λ 0.002~0.1 (9개): 열이 두 길로 흘러 맞춤 낮음')
cc.scatter(F.q_ss[lo],F.β[lo],color='tab:red',marker='^',s=50,zorder=3,label='λ 0.0001 (2개): β 5.7, 그림 밖')
cc.axhline(MB,color='tab:orange',lw=1,ls='--'); cc.text(0.005,MB+0.05,f'대표 β {MB:.3f}',color='tab:orange',fontsize=11)
cc.set_xlim(0,0.27); cc.set_ylim(0,2.2); cc.set_xlabel('S: 정상일 때 표면온도차 / 실내외 온도차 (열교 세기)'); cc.set_ylabel('β (계단 응답에 맞춘 값)')
cc.set_title('③ β가 정해지는 이유: β + 1 = E (난방 직후 대비) / S (정상 대비)',loc='left',fontsize=12.5); cc.legend(loc='upper right',fontsize=9.8)
# (d) VOLTRA 비난방 시나리오, 밤별 비율
n=VD['nh'][W]; I=idx('14h'); dT=n['Tin']-n['Tout']; dTs=n['Tp']-n['T'][:,r]; tau=pick(VD['normal'][W],'14h')
DA=n['Tin']-emaf(n['Tout'],tau); DC=DA+MB*(n['Tin']-emaf(n['Tin'],MT))
nn=np.arange(10)
m0=VD['normal'][W]; dT0=m0['Tin']-m0['Tout']; dTs0=m0['Tp']-m0['T'][:,r]; DA0=m0['Tin']-emaf(m0['Tout'],tau)
for lab,y,y0,col,mk in [('보정 없음',dTs/dT,dTs0/dT0,'0.5','o'),('바깥 τ만 (기존 벽별 τ)',dTs/DA,dTs0/DA0,'tab:blue','s'),('바깥 τ + 실내 튐 보정',dTs/DC,dTs0/DA0,'tab:green','D')]:
    d.plot(nn+1,(y[I].mean(1)/np.median(y0[I].mean(1)))[:10],marker=mk,color=col,lw=1.6,ms=7,label=lab)
d.text(4.2,0.6,'학습 30벽 중앙값, 난방 직후 밤:\n보정 없음 1.326 -> 바깥 τ 1.116 -> 실내 튐 0.999',fontsize=10.5)
d.axvspan(0.5,2.5,color='#bfbfbf',alpha=0.5); d.axvspan(2.5,3.5,color='#f8cbad',alpha=0.7); d.axvspan(3.5,10.5,color='#c6e0b4',alpha=0.5)
d.text(1.5,1.56,'비난방',ha='center'); d.text(3,1.56,'난방 직후',ha='center'); d.text(7,1.56,'안정 난방',ha='center')
d.axhline(1,color='k',lw=0.8); d.set_xlim(0.5,10.5); d.set_ylim(0.55,1.6); d.set_xticks(range(1,11))
d.set_xlabel('밤 번호 (VOLTRA 비난방 시나리오)'); d.set_ylabel('밤 평균 비율 / 같은 벽 정상 데이터(20 ℃ 30일) 중앙값')
d.set_title('④ 실제 시나리오: 난방 직후 밤의 튐이 줄어듦',loc='left',fontsize=12.5); d.legend(loc='lower left',fontsize=10.5)
fig.suptitle(f'실내 튐 보정의 원리 (벽 Ψ {PSI[W]:.3f} W/(m·K), 결로방지재 λ 7.4; ③은 학습 30벽, 계단 응답은 VOLTRA 실내 13 -> 20 ℃, 바깥 0 ℃ 일정)',fontsize=13.5,y=0.995)
fig.tight_layout(); fig.savefig(OUT+'실내튐보정_원리.png',dpi=200); plt.close(fig)
