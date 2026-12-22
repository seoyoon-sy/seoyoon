"""β만_외기이력없이_PREREG.txt. 저장한 모델로 예측만 한다."""
from common import *
IND=pd.read_pickle(G+'indnh/emu3d_indnh.pkl'); rows=[]
CASE=[('보정 없음','A',lambda c,r:feat(c,r,'A')),('β만','A',lambda c,r:feat(c,r,'H',Eo=c['Tout'][I])),('외기 이력만','H',lambda c,r:feat(c,r,'H',0.0)),('외기 이력 + β','H',lambda c,r:feat(c,r,'H'))]
for n in MOD:
    M=load(n)
    for T_,S,src,rep in (('T1 학습 30벽 (VOLTRA)',TRAIN,VD['nh'],RT),('T2 독립 9벽 (3D 모사기)',TE9,{s:IND[(s,'nh')] for s in TE9},RX)):
        for s in S:
            for lab,m,f in CASE: p=M[(m,s if s in TRAIN else None)].predict(f(src[s],rep[s])); rows+=[(T_,lab,n,s,k+1,PH[k],PSI[s],p[k]) for k in range(30)]
d=pd.DataFrame(rows,columns=['시험','방법','모델','벽','밤','구간','정답','예측'])
w=d[d['구간']!='난방 직후'].pivot_table(index=['시험','모델','벽','밤'],columns='방법',values='예측'); print('게이트 꺼진 밤 β만 = 보정 없음, 최대 차이',(w['β만']-w['보정 없음']).abs().max())
M=d.groupby(['시험','구간','방법','모델'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False).reset_index(); A=M.groupby(['시험','구간','방법'],sort=False)[['R2','RMSE','평균차이']].mean().reset_index()
o=A[A['구간']=='난방 직후']; print(o.round(4).to_string()); print(M[M['구간']=='난방 직후'].pivot_table(index=['시험','방법'],columns='모델',values=['R2','RMSE'],sort=False).round(3).to_string())
x=o.set_index(['시험','방법'])['R2']; g={t:x[(t,'β만')]-x[(t,'외기 이력 + β')] for t in o['시험'].unique()}; v='β만으로는 부족하고 외기 이력과 함께 써야 한다' if all(a<-0.02 for a in g.values()) else ('난방 직후 밤에는 β만으로도 된다' if all(a>=-0.02 for a in g.values()) else '두 시험이 엇갈린다'); print(g,v)
# 이 밤의 외기 상황
c=VD['nh'][TRAIN[0]]; E=emaf(c['Tout'],TAU); print('밤 3 평균: 외기',c['Tout'][I[2]].mean().round(2),'외기 이력 평균',E[I[2]].mean().round(2),'실내',c['Tin'][I[2]].mean().round(2),'실내 이력 평균',nema(c['Tin'],TAU)[2].mean().round(2))
with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/β만_외기이력없이_결과.xlsx') as e:
    pd.DataFrame({'설명':['β만_외기이력없이_PREREG.txt 결과. RMSE, 평균차이(예측 Ψ − 정답 Ψ) 단위 W/(m·K).',f'판정: {v}. (β만 − 외기 이력 + β) R²: '+', '.join(f'{k} {a:+.4f}' for k,a in g.items())]}).to_excel(e,sheet_name='설명',index=False); A.round(4).to_excel(e,sheet_name='5모델평균',index=False); M.round(4).to_excel(e,sheet_name='모델별',index=False)
