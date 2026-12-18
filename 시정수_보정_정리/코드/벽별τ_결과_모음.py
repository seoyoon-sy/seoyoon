"""벽별 τ 결과 모음: τ 값(VOLTRA 20 ℃ 학습 30벽, 독립 VOLTRA 10벽, 모사기 실내 18~22 ℃, 열용량 변형), 밤 수 시험, 성능 비교표."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import pick, emaf, TAUS
import scipy.stats as st
R='/home/user/seoyoon/시정수_보정_정리/'
rows=[]
for s in TRAIN: rows.append(('학습 30벽','VOLTRA 20 ℃',s,PSI[s],pick(VD['normal'][s],'14h')))
for s in TEST: rows.append(('독립 10벽','VOLTRA 20 ℃',s,PSI[s],pick(VD['test'][s],'14h')))
for s in TRAIN:
    for l in [18,19,20,21,22]: rows.append(('학습 30벽',f'모사기 {l} ℃',s,PSI[s],pick(EM[(s,l)],'14h')))
T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index)
for s in T9E:
    for l in [18,20,22]: rows.append(('독립 9벽',f'모사기 {l} ℃',s,PSI[s],pick(EM[(s,l)],'14h')))
V=pd.DataFrame(rows,columns=['구분','데이터','벽','Ψ','벽별 τ (h)'])
hc=pd.read_pickle('/tmp/claude-0/s/676462878000/scratchpad/g/hc2_tau.pkl'); hc['Ψ']=hc.벽.map(PSI)
S=V.groupby(['구분','데이터'])['벽별 τ (h)'].describe()[['count','min','25%','50%','75%','max']]
sp=V.groupby(['구분','데이터']).apply(lambda x:st.spearmanr(x.Ψ,x['벽별 τ (h)'])[0]); S['Spearman(Ψ, τ)']=sp
xl=pd.ExcelWriter(R+'결과_벽별τ/벽별τ_결과_모음.xlsx')
pd.DataFrame({'설명':[
 '벽별 τ: τ 후보 4~120 h(2 h 간격) 중 30밤의 밤별 비율(ΔTs 보정 / ΔT) 변동계수가 가장 작은 값. 입력 온도만 쓰고 Ψ와 열전도율은 쓰지 않음.',
 '시트 τ값: 벽마다 고른 τ. 시트 τ요약: 데이터별 분포와 Ψ와의 순위 상관.',
 '시트 열용량τ: 재료 밀도 배수별 벽별 τ (모사기).',
 '시트 밤수시험: 연속 N밤만으로 고른 τ가 30밤 τ와 25 % 이내인 비율 (VOLTRA 20 ℃, 탐색, 사전등록 아님).',
 '시트 성능_VOLTRA20, 성능_열용량, 성능_실내온도: 22 h 고정과 벽별 τ의 Ψ 예측 성능 비교 (기존 결과 모음).',
 '비난방 시나리오의 벽별 τ는 같은 벽의 VOLTRA 20 ℃ 30일 데이터로 정함. 비난방 데이터로 τ를 고른 이전 판은 시험 데이터 사용이라 폐기.']}).to_excel(xl,sheet_name='설명',index=False)
V.to_excel(xl,sheet_name='τ값',index=False); S.round(3).to_excel(xl,sheet_name='τ요약'); hc.to_excel(xl,sheet_name='열용량τ',index=False)
def pickN(c,r,nights):
    dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; I=idx('14h'); best=None
    for t in TAUS:
        q=(dTs*dT/(c['Tin']-emaf(c['Tout'],t)))[I][nights].mean(1)/dT[I][nights].mean(1); cv=q.std()/q.mean()
        if best is None or cv<best[1]: best=(t,cv)
    return best[0]
nr=[]
for grp,keys in [('학습 30벽',[('normal',s) for s in TRAIN]),('독립 10벽',[('test',s) for s in TEST])]:
    for k,s in keys:
        c=VD[k][s]; r=rep_of(c,'14h'); t30=pickN(c,r,np.arange(30))
        for N in [3,5,7,10,14,21]:
            for a in range(0,30-N+1): nr.append((grp,s,N,a+1,t30,pickN(c,r,np.arange(a,a+N))))
D=pd.DataFrame(nr,columns=['구분','벽','밤 수','시작 밤','τ30','τN']); D['비']=D.τN/D.τ30
NS=D.groupby(['구분','밤 수']).apply(lambda x:pd.Series({'25 % 이내 비율':(abs(x.비-1)<=0.25).mean(),'비 중앙':x.비.median(),'비 p10':x.비.quantile(.1),'비 p90':x.비.quantile(.9),'끝값(4 또는 120 h) 비율':x.τN.isin([4,120]).mean()}))
NS.round(3).to_excel(xl,sheet_name='밤수시험')
for nm,f in [('성능_VOLTRA20','결과_두트랙비교/VOLTRA20_두트랙_비교.xlsx'),('성능_열용량','결과_두트랙비교/열용량_두트랙_결과.xlsx'),('성능_실내온도','결과_실내온도18_22/실내온도18_22_고정τ_vs_벽별τ.xlsx')]:
    for k,v in pd.read_excel(R+f,sheet_name=None).items(): v.to_excel(xl,sheet_name=(nm+'_'+k)[:31],index=False)
xl.close(); print(S.round(3).to_string()); print(NS.round(2).to_string())
