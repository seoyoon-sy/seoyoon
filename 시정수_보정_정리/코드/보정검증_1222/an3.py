"""분석 3: 열용량(밀도)이 달라질 때 β, τ_i와 난방 직후 성능. 학습 30벽, 3D 모사기. 학습은 VOLTRA 설계 밀도 30벽(저장한 모델), 벽 하나 빼기."""
from common import *
from an12 import fitb
R3=pd.read_pickle(O+'emu3d_bchk.pkl'); E3=pd.read_pickle(G+'emu3d_all.pkl') if os.path.exists(G+'emu3d_all.pkl') else pd.read_pickle(G+'v2/emu3d_all.pkl'); F30=pd.read_pickle(G+'step/fit30_3d_10.pkl')
rows=[]
for f in (0.5,0.8,1.2,2):
    for s in TRAIN: ti,b,r2=fitb(R3[(s,'step',f)],RT[s]); rows.append((f,s,PSI[s],b,ti,r2))
for s in TRAIN: rows.append((1,s,PSI[s],F30.loc[s,'β'],int(F30.loc[s,'τ_i']),F30.loc[s,'맞춤 R2']))
pd.DataFrame(rows,columns=['밀도배','벽','Ψ','β','τ_i','맞춤 R2']).sort_values(['밀도배','Ψ']).to_pickle(O+'an3_beta.pkl')
out=[]
for n in MOD:
    M=load(n)
    for f in (0.8,1,1.2):
        for s in TRAIN:
            c=E3[(s,'nh')] if f==1 else R3[(s,'nh',f)]
            for lab,m,b in (('보정 없음','A',0),('외기 이력만','H',0),('외기 이력 + β','H',B0)):
                p=M[(m,s)].predict(feat(c,RT[s],m,b)); out+=[(f,lab,n,s,k+1,PH[k],PSI[s],p[k]) for k in range(30)]
pd.DataFrame(out,columns=['밀도배','방법','모델','벽','밤','구간','정답','예측']).to_pickle(O+'an3_pred.pkl')
