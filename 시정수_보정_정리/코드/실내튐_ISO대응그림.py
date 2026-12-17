"""ISO 9869-1:2014 부속서 B 식(B.2)과 실내 튐 보정 식의 대응 그림."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'mathtext.fontset':'dejavusans','font.size':12})
OUT='/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/'
G,OR,BL,PU='0.35','#d9822b','#2c6fbb','#8e44ad'
fig=plt.figure(figsize=(17,11)); gs=fig.add_gridspec(2,2,height_ratios=[1.1,1],hspace=0.25,wspace=0.18)
ax=fig.add_subplot(gs[0,:]); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1.0)
def box(x,y,s,c,fs=19): ax.text(x,y,s,fontsize=fs,va='center',ha='left',bbox=dict(fc='white',ec=c,lw=2.2,boxstyle='round,pad=0.35'))
ax.text(0,0.97,'(가) ISO 9869-1:2014 부속서 B 동적 분석법, 식 (B.2): 현장 U값 측정에서 열류를 나타내는 식',fontsize=14.5,fontweight='bold')
ax.text(0.0,0.82,r'$q_i\ =$',fontsize=20,va='center')
box(0.05,0.82,r'$\Lambda\,(T_{I,i}-T_{E,i})$',G)
box(0.205,0.82,r'$+K_1\dot T_{I,i}-K_2\dot T_{E,i}$',PU)
box(0.405,0.82,r'$+\sum_n P_n\sum_{j\leq i-1} T_{I,j}(1-\beta_n)\beta_n^{\,i-j}$',OR)
box(0.705,0.82,r'$+\sum_n Q_n\sum_{j\leq i-1} T_{E,j}(1-\beta_n)\beta_n^{\,i-j}$',BL)
ax.text(0.05,0.62,'정상 항\n(Λ = 열관류)',fontsize=12,color=G); ax.text(0.205,0.62,'지금 온도의 변화 속도',fontsize=12,color=PU)
ax.text(0.405,0.62,'실내 쪽 과거 온도의 지수 가중 합\n(= 실내 이동평균)',fontsize=12,color=OR); ax.text(0.705,0.62,'바깥 쪽 과거 온도의 지수 가중 합\n(= 바깥 이동평균)',fontsize=12,color=BL)
ax.text(0.0,0.52,r'$\beta_n=\exp(-\Delta t/\tau_n)$  (B.4).  시정수 τ는 1~3개, 예측과 측정의 제곱 차이가 가장 작은 값으로 찾음 (B.12, 단계 g).  K, P, Q는 "특별한 의미가 없는 동적 특성".',fontsize=12.5,color='0.2')
ax.text(0,0.42,'(나) 우리 식 (실내 튐 보정): 표면온도차 ΔTs ≈ S × 분모 를 펼치면 같은 꼴',fontsize=14.5,fontweight='bold')
ax.text(0.0,0.27,r'$\Delta T_s\ \approx\ S\times[$',fontsize=20,va='center')
box(0.135,0.27,r'$(T_i-\overline{T_o}^{\,\tau_o})$',BL)
box(0.30,0.27,r'$+\ \beta\,(T_i-\overline{T_i}^{\,\tau_i})$',OR)
ax.text(0.475,0.27,r'$]\ =\ S(1+\beta)\,T_i\ -\ S\beta\,\overline{T_i}^{\,\tau_i}\ -\ S\,\overline{T_o}^{\,\tau_o}$',fontsize=20,va='center')
ax.text(0.135,0.085,'바깥 몫 (기존 τ 보정)\n바깥 이동평균',fontsize=12,color=BL); ax.text(0.30,0.085,'실내 몫 (새로 더한 항)\n실내 이동평균',fontsize=12,color=OR)
ax.text(0.0,-0.03,r'$\overline{T}^{\,\tau}$ = 이동평균, 가중치 $(1-\beta_n)\beta_n^{\,k}$ 와 같은 지수 가중 ($a = 1-\beta_n$).  변화 속도 항(보라)은 우리 식에 없음: $T_i-\overline{T_i}$ 가 그 역할을 부드럽게 대신함 (해석)',fontsize=12.5,color='0.2')
# (다) 가중치 비교
w=fig.add_subplot(gs[1,0]); tau=23; b=np.exp(-1/tau); k=np.arange(0,97)
w.bar(k[1:],(1-b)*b**k[1:],color=OR,alpha=0.55,width=0.9,label='ISO (B.2) 가중치 (1-β)β^(i-j), j ≤ i-1')
w.plot(k,(1-b)*b**k,color='k',lw=1.6,label='우리 이동평균 가중치 a(1-a)^k, a = 1-β')
w.set_xlabel('몇 시간 전 온도인가 (h)'); w.set_ylabel('가중치'); w.set_xlim(-1,96); w.legend(fontsize=11)
w.set_title(f'(다) 과거 온도에 주는 가중치: τ = {tau} h에서 같은 지수 모양 (ISO는 1시간 전부터)',loc='left',fontsize=13)
# (라) 비교 표
t=fig.add_subplot(gs[1,1]); t.axis('off')
rows=[['','ISO 9869-1 부속서 B','우리 식'],
      ['무엇을 나타내나','열류 q (U값 측정)','표면온도차 ΔTs (Ψ 추정 입력)'],
      ['과거 온도','실내, 바깥 모두\n지수 가중 합','실내, 바깥 모두\n이동평균 (같은 가중)'],
      ['시정수 정하는 법','제곱 차이 최소','τ_i: 제곱 차이 최소 (같음)\nτ_o: 야간 비율 흔들림 최소'],
      ['계수 정하는 곳','측정마다 새로 맞춤','설계 시뮬레이션 계단 실험에서\n미리 정함 (β, 30벽 중앙값)'],
      ['계수의 의미','"특별한 의미 없음"','β + 1 = E / S\n(난방 직후 대비 / 정상 대비)'],
      ['변화 속도 항 K','있음','없음']]
tb=t.table(cellText=rows,loc='center',cellLoc='left',colWidths=[0.23,0.31,0.46]); tb.auto_set_font_size(False); tb.set_fontsize(11.5); tb.scale(1,2.6)
for (i,j),c in tb.get_celld().items():
    if i==0: c.set_facecolor('#e8e8e8'); c.set_text_props(fontweight='bold')
t.set_title('(라) 같은 점과 다른 점',loc='left',fontsize=13)
fig.suptitle('ISO 9869-1 동적 분석법과 실내 튐 보정 식의 대응 (색이 같은 항끼리 같은 역할)',fontsize=16,y=0.99)
fig.savefig(OUT+'실내튐보정_ISO9869대응.png',dpi=200,bbox_inches='tight'); print('ok')
