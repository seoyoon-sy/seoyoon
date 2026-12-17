import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
from scipy.stats import spearmanr
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
P=pd.read_pickle(O+'phys.pkl'); st=pd.read_pickle(O+'step30.pkl')
P['τ_o']=[pick(VD['normal'][s],'14h') for s in P.index]
P['E=(β+1)q_ss']=(P['β']+1)*P['q_ss']
P['S=Tp_ss-Tb_ss']=P['Tp_ss']-P['Tb_ss']
# 표면별 계단응답 (ΔTi 대비 상승 비율)
hs=[1,3,6,12,24,48,96,300]; R=[]
for (nm,_),c in st.items():
    r=rep_of(VD['normal'][nm],'14h'); Tp=c['Tp']; Tb=c['T'][:,r]
    R.append([nm]+[ (Tp[240+h]-Tp[239])/7 for h in hs]+[(Tb[240+h]-Tb[239])/7 for h in hs])
S=pd.DataFrame(R,columns=['벽']+[f'p{h}' for h in hs]+[f'b{h}' for h in hs]).set_index('벽')
pd.set_option('display.width',250)
print(P[['Ψ','q_ss','τ_o','τ_i','β','맞춤 R2','E=(β+1)q_ss','S=Tp_ss-Tb_ss']].round(3).to_string())
print(S.round(3).to_string())
g=P['맞춤 R2']>0.95
print('맞춤 R2>0.95 벽 수',g.sum())
print('E (R2>0.95):',P.loc[g,'E=(β+1)q_ss'].describe().round(4).to_dict())
pr=P['E=(β+1)q_ss'][g].median()/P['q_ss']-1
print('β 예측(E중앙값/q_ss-1) vs 맞춤 β, R2>0.95 벽:')
print(pd.DataFrame({'β맞춤':P['β'],'β예측':pr})[g].round(3).to_string())
print('Spearman β vs q_ss (all):',spearmanr(P['β'],P['q_ss']))
print('Spearman τ_i vs τ_o (R2>.95):',spearmanr(P.loc[g,'τ_i'],P.loc[g,'τ_o']))
P.to_pickle(O+'phys2.pkl'); S.to_pickle(O+'phys_surf.pkl')
