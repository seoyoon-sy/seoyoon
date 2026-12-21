"""β(조건부 실내 변동 보정)의 물리 원리 그림. 설명용, 검증 아님.
데이터: 3D 모사기 계단 시험(외기 0 ℃, 일사 0, 실내 13 ℃ 240 h 후 20 ℃), 학습벽 2개.
대표점은 그 벽의 VOLTRA 20 ℃ 1월 자료(14 h)로 정한 점. β 0.852, τ_i 22 h(β_3D모사기_재계산_결과.xlsx)."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'font.size':12})
st=pd.read_pickle('/tmp/claude-0/s/676462878000/scratchpad/g/step/step30_3d.pkl')
B,TAU=0.852,22
W=[('단열재 조정 0.01+결로 방지 단열재 7.4','열교 강한 벽 (결로 방지 단열재 없음과 비슷)'),
   ('결로 방지 단열재 0.009','결로 방지 단열재가 모서리를 가린 벽')]
C=dict(ti='#666666',tp='#257de0',tr='#f47230',ss='#191919')
fig,ax=plt.subplots(3,2,figsize=(13,11),sharex=True)
for j,(nm,lab) in enumerate(W):
    c=st[(nm,'TIstep.FTE')]; r=rep_of(VD['normal'][nm],'14h')
    Ti,To,Tp,Tr=c['Tin'],c['Tout'],c['Tp'],c['T'][:,r]; dT=Ti-To; dTs=Tp-Tr; q=dTs/dT; qs=q[600:].mean()
    x=(Ti-emaf(Ti,TAU))/dT; h=np.arange(228,313); t=h-240
    a=ax[0,j]; a.plot(t,Ti[h],color=C['ti'],lw=2,label='실내 공기'); a.plot(t,Tp[h],color=C['tp'],lw=2,label='가운데(일반부) 표면')
    a.plot(t,Tr[h],color=C['tr'],lw=2,label='접합부 대표점 표면'); a.set_ylabel('온도 (℃)'); a.set_title(f'{lab}\n{nm}, Ψ = {PSI[nm]:.3f} W/(m·K)',fontsize=12)
    a.legend(fontsize=10,loc='lower right',frameon=False)
    a=ax[1,j]; a.plot(t,dTs[h],color=C['tp'],lw=2,label='실제 표면온도차 ΔTs')
    a.plot(t,qs*dT[h],color=C['ss'],lw=1.5,ls='--',label='안정됐다면 나올 ΔTs (= q_ss × ΔT)')
    a.fill_between(t,qs*dT[h],dTs[h],where=dTs[h]>qs*dT[h],color=C['tp'],alpha=0.15,lw=0)
    a.fill_between(t,qs*dT[h],dTs[h],where=dTs[h]<qs*dT[h],color=C['tr'],alpha=0.15,lw=0)
    a.set_ylabel('표면온도차 (℃)'); a.legend(fontsize=10,loc='lower right',frameon=False)
    a=ax[2,j]; a.plot(t,100*(q[h]/qs-1),color=C['tp'],lw=2,label='실제 부풂: ΔTs/ΔT 가 안정값보다 큰 정도')
    a.plot(t,100*B*x[h],color=C['tr'],lw=2,ls='--',label=f'보정식이 보는 부풂: {B} × (Ti - 실내 22 h 평균)/ΔT')
    a.axhline(0,color='#9c9c9c',lw=0.8); a.set_ylim(-16,42); a.set_ylabel('부풂 (%)'); a.set_xlabel('실내를 13 → 20 ℃로 올린 뒤 경과 시간 (h)')
    a.legend(fontsize=10,loc='upper right',frameon=False)
for a in ax.ravel(): a.axvline(0,color='#9c9c9c',lw=0.8,ls=':'); a.grid(alpha=0.25,lw=0.5)
fig.suptitle('3D 모사기 계단 시험: 외기 0 ℃ 고정, 일사 0, 실내만 240 h째에 13 → 20 ℃',fontsize=13)
fig.tight_layout(); O='/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/β_원리_계단응답_3D.png'
fig.savefig(O,dpi=200); print(O)
