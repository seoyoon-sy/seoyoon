"""분석 1~3 결과표와 판정: β_민감도_벽별_열용량_PREREG.txt"""
from common import *
pd.set_option('display.width',250)
OUT='/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/β_민감도_벽별_열용량_결과.xlsx'
def tab(d,K):
    M=d.groupby(K+['모델'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False).reset_index()
    return M,M.groupby(K,sort=False)[['R2','RMSE','평균차이']].mean().reset_index()
d=pd.read_pickle(O+'an12.pkl'); M,A=tab(d,['시험','구간','방법']); on=A[A['구간']=='난방 직후'].pivot(index='시험',columns='방법',values='R2')
B8,B0_,BL,BH,BW='β 0.839 (본 방법)','β 0 (외기 이력만)','β 0.695','β 1.156','벽별 β, τ_i'; V=[]
ok=all(on.loc[t,b]>=on.loc[t,B8]-0.05 and on.loc[t,b]>on.loc[t,B0_] for t in on.index for b in (BL,BH))
V.append(('분석 1',"; ".join(f"{t}: β 0.695 {on.loc[t,BL]:.4f}, 0.839 {on.loc[t,B8]:.4f}, 1.156 {on.loc[t,BH]:.4f}, β 0 {on.loc[t,B0_]:.4f}" for t in on.index),'대표 β가 사분위 범위 안에서 달라져도 결론이 유지된다' if ok else '민감하다'))
g=on[BW]-on[B8]; V.append(('분석 2',"; ".join(f"{t}: 벽별 {on.loc[t,BW]:.4f} − 대표 {on.loc[t,B8]:.4f} = {g[t]:+.4f}" for t in on.index),'대표값 하나를 써서 잃는 성능이 작다' if (g<=0.03).all() else '기준(0.03 이하) 미달: '+', '.join(t for t in on.index if g[t]>0.03)))
F9=pd.read_pickle(O+'fit9_10.pkl'); F30=pd.read_pickle(G+'step/fit30_3d_10.pkl')
X={}
if os.path.exists(O+'an3_beta.pkl'):
    b=pd.read_pickle(O+'an3_beta.pkl'); q=b.groupby('밀도배')[['β','τ_i']].quantile([.25,.5,.75]).unstack(); q.columns=[f'{a} {int(c*100)}%' for a,c in q.columns]; q=q.reset_index(); m=q.set_index('밀도배')
    t=[m.loc[f,'τ_i 50%'] for f in (0.5,0.8,1,1.2,2)]; okA=all(x<y for x,y in zip(t,t[1:])); okB=all(0.695<=m.loc[f,'β 50%']<=1.156 for f in (0.8,1.2))
    V.append(('분석 3-1 (가)','τ_i 중앙값 ×0.5, 0.8, 1, 1.2, 2: '+', '.join(f'{x:g}' for x in t),'실내 쪽 시정수도 열용량을 반영한다' if okA else '기준 미달'))
    V.append(('분석 3-1 (나)','β 중앙값 '+', '.join(f"×{f:g} {m.loc[f,'β 50%']:.3f}" for f in (0.5,0.8,1,1.2,2)),'열용량 ±20 %에서 대표 β의 범위를 벗어나지 않는다' if okB else '기준 미달'))
    p=pd.read_pickle(O+'an3_pred.pkl'); M3,A3=tab(p,['밀도배','구간','방법']); h=A3[A3['방법']=='외기 이력 + β'].pivot(index='밀도배',columns='구간',values='R2')
    for k in ('난방 직후','난방 전','안정'):
        o=all(h.loc[f,k]>=h.loc[1,k]-0.05 for f in (0.8,1.2)); V.append((f'분석 3-2 {k}',', '.join(f'×{f:g} {h.loc[f,k]:.4f}' for f in (0.8,1,1.2)),('열용량 ±20 %까지 쓸 수 있다' if k=='난방 직후' else '기준 0.05 안') if o else '기준 미달'))
    X={'3-1 밀도별 β 요약':q.round(3),'3-1 벽별':b.round(4),'3-2 5모델평균':A3.round(4),'3-2 모델별':M3.round(4)}
    print(q.round(3).to_string()); print(A3.pivot_table(index=['구간','방법'],columns='밀도배',values=['R2','RMSE','평균차이'],sort=False).round(4).to_string())
V=pd.DataFrame(V,columns=['분석','계산값 (5개 모델 평균 R² 등)','판정']); print(V.to_string())
with pd.ExcelWriter(OUT) as x:
    pd.DataFrame({'설명':['β_민감도_벽별_열용량_PREREG.txt 결과. β 0.839, 실내 쪽 22 h, 게이트 2 ℃는 결과와 상관없이 바꾸지 않았다.',
      '학습: VOLTRA 1월 실내 20 ℃ 학습 30벽. T1 = VOLTRA 비난방 밤 3, 학습 30벽 벽 하나 빼기(30점). T2 = 3D 모사기 비난방 밤 3, 독립 9벽(9점).',
      '평균차이 = 예측 Ψ − 정답 Ψ (W/(m·K)). RMSE 단위 W/(m·K). 모델 5개, RF random_state 0.',
      '한계: T1과 T2는 같은 실내 장면의 하룻밤이다. 다른 난방 장면에서의 성능은 이 분석으로 확인되지 않는다.']}).to_excel(x,sheet_name='설명',index=False)
    V.to_excel(x,sheet_name='판정',index=False); A.round(4).to_excel(x,sheet_name='1-2 5모델평균',index=False); M.round(4).to_excel(x,sheet_name='1-2 모델별',index=False)
    f=F30.copy(); f['구분']='학습'; k=F9.copy(); k['구분']='독립'; k['τ_i']=k['τ_i'].astype(int); pd.concat([f,k]).to_excel(x,sheet_name='2 벽별 β')
    for n,t in X.items(): t.to_excel(x,sheet_name=n,index=False)
print('saved')
