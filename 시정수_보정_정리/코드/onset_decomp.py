"""난방 직후가 τ 없이 잘 맞는 이유 분해. VOLTRA 비난방 시나리오(엑셀) 학습 30벽.
밤별 비율 r = 야간평균 ΔTs / 야간평균 ΔT 를 같은 벽의 VOLTRA 20 ℃ 30일 평균 비율로 나눔(1이면 정상 상태와 같은 비율 = Ψ를 맞게 읽음)."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
win='14h'; I=np.array(idx(win))
def parts(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    k=dT/(c['Tin']-emaf(c['Tout'],t)) if t else np.ones_like(dT)
    return (dTs*k)[I].mean(1)/dT[I].mean(1), k[I].mean(1)
rows=[]
for s in TRAIN:
    for lab,t in [('τ 없음',None),('τ 22 h',22)]:
        ref=parts(VD['normal'][s],t)[0].mean(); r,k=parts(VD['nh'][s],t)
        for n in range(30): rows.append((s,lab,n+1,r[n]/ref,k[n]))
D=pd.DataFrame(rows,columns=['벽','τ','밤','비율/정상','k'])
ph=lambda n:'비난방(1-2)' if n<=2 else ('난방 직후(3)' if n==3 else '안정(4-30)')
D['단계']=D.밤.map(ph)
print(D.groupby(['단계','τ'])['비율/정상'].agg(['median','min','max']).round(3).to_string())
c=VD['nh'][TRAIN[0]]
for n in [1,2,3,4,5]:
    h=I[n-1]; print(f'밤{n}: Ti {c["Tin"][h].mean():.1f}, To {c["Tout"][h].mean():.1f}, To_eff22 {emaf(c["Tout"],22)[h].mean():.1f}, k22 {D[(D.밤==n)&(D.τ=="τ 22 h")].k.iloc[0]:.3f}, Ti 24h전 {c["Tin"][h-24].mean():.1f}')
st=D[(D.단계=='안정(4-30)')].groupby(['벽','τ'])['비율/정상'].std().groupby('τ').median()
print('안정 구간 밤별 흔들림(벽별 표준편차 중앙값)',st.round(3).to_dict())
# 학습 데이터(VOLTRA 20 ℃)에서 야간 ΔT 수준별 τ 없음 비율/정상: 모델이 무엇을 배웠는지
rows=[]
for s in TRAIN:
    c=VD['normal'][s]; r,_=parts(c,None); ref=r.mean(); dT=(c['Tin']-c['Tout'])[I].mean(1)
    for n in range(30): rows.append((s,n+1,dT[n],r[n]/ref))
T=pd.DataFrame(rows,columns=['벽','밤','ΔT','비율/정상'])
T['ΔT구간']=pd.cut(T.ΔT,[0,18,21,24,27,40])
print(T.groupby('ΔT구간')['비율/정상'].agg(['median','count']).round(3).to_string())
c=VD['nh'][TRAIN[0]]; print('비난방 밤3 야간 ΔT',((c['Tin']-c['Tout'])[I[2]]).mean().round(2))
