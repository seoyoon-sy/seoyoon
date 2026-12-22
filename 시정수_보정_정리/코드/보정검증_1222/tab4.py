from common import *
d=pd.concat([pd.read_pickle(O+f'an4_{m}.pkl') for m in MOD]); K=['시험','구간','방식','종류','크기']
S=d.groupby(['모델']+K,sort=False)[['R2','RMSE','평균차이']].mean().reset_index()               # 시드 평균
A=S.groupby(K,sort=False)[['R2','RMSE','평균차이']].mean().reset_index(); A['시험구간']=A['시험']+' '+A['구간']
A.to_pickle(O+'an4_avg.pkl'); S.to_pickle(O+'an4_model.pkl')
base12=A[A['방식']=='방식 1, 2 기준'].set_index('시험구간')['R2']
b3=A[A['방식']=='방식 3 기준'].set_index(['시험구간','종류','크기'])['R2']
ex=A[(A['종류']=='없음')&A['방식'].isin(['방식 1'])].set_index('시험구간')['R2']
R=A[A['방식'].isin(['방식 1','방식 2','방식 3'])].copy()
R['보정 없음']=[base12[t] if w!='방식 3' else b3[(t,k,l)] for t,w,k,l in zip(R['시험구간'],R['방식'],R['종류'],R['크기'])]
R['어긋남 없음']=R['시험구간'].map(ex); R['가']=R['R2']>R['보정 없음']; R['나']=R['R2']>=R['어긋남 없음']-0.05
J=R[~R['종류'].isin(['없음','겹친 경우 (℃)'])&~R['크기'].isin(['-3','+3'])|((R['종류']=='시간 어긋남 (h)'))]
J=J[J['구간'].isin(['전체','안정'])]; 
if __name__=='__main__':
    pd.set_option('display.width',250)
    print('기준',base12.round(4).to_dict(),'\n어긋남 없음',ex.round(4).to_dict())
    for w,g in J.groupby('방식'):
        bad=g[~(g['가']&g['나'])]; print(w,'판정 항목',len(g),'통과',len(g)-len(bad)); print(bad[['시험구간','종류','크기','R2','보정 없음','어긋남 없음','가','나']].round(4).to_string())
    P=R.pivot_table(index=['종류','크기'],columns=['시험구간','방식'],values='R2',sort=False); print(P.round(3).to_string())
    print('방식3 기준'); print(b3.unstack(0).round(3).to_string())
    P=R.pivot_table(index=['종류','크기'],columns=['시험구간','방식'],values='평균차이',sort=False); print(P[['교차검증 30벽 전체','독립 10벽 전체']].round(3).to_string())
