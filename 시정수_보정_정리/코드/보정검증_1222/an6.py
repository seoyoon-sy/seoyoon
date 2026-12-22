"""안정적인밤_보정없음_PREREG.txt: 외기가 안정적인 밤과 변화가 큰 밤에서 보정 없음과 외기 이력 보정 비교. 저장한 모델로 예측만 한다."""
from common import *
WX=pd.read_pickle(G+'emu_wx.pkl'); N=np.arange(3,30)
SETS=[('같은 날씨: 교차검증 30벽',TRAIN,VD['normal'],RT),('같은 날씨: 독립 10벽',TEST,VD['test'],RX),('다른 날씨: 순서 거꾸로 30벽',TRAIN,{s:WX[(s,'rev')] for s in TRAIN},RT),
      ('다른 날씨: 순서 무작위 30벽',TRAIN,{s:WX[(s,'perm')] for s in TRAIN},RT),('참고: 비난방 안정 구간 30벽',TRAIN,VD['nh'],RT)]
rows=[]
for n in MOD:
    M=load(n)
    for lab,S,src,rep in SETS:
        for s in S:
            c=src[s]; To=c['Tout']; d=np.array([To[I[k]].mean()-To[I[k][0]-72:I[k][0]].mean() for k in N])
            for m,nm in (('A','보정 없음'),('H','외기 이력 보정')):
                p=M[(m,s if s in TRAIN else None)].predict(feat(c,rep[s],m,0.0)[N]); rows+=[(lab,nm,n,s,k+1,d[i],PSI[s],p[i]) for i,k in enumerate(N)]
D=pd.DataFrame(rows,columns=['시험','방법','모델','벽','밤','외기 변화 d','정답','예측']); D.to_pickle(O+'an6.pkl')
out=[]
for t in (1,2,3):
    for q,z in ((f'안정적인 밤 (|d| ≤ {t} ℃)',D['외기 변화 d'].abs()<=t),(f'변화가 큰 밤 (|d| > {t} ℃)',D['외기 변화 d'].abs()>t)):
        for (a,b,m),g in D[z].groupby(['시험','방법','모델'],sort=False): out.append(dict(기준=t,밤구분=q,밤수=g['밤'].nunique(),시험=a,방법=b,모델=m,**met(g['정답'],g['예측'])))
M=pd.DataFrame(out); A=M.groupby(['기준','밤구분','시험','방법','밤수'],sort=False)[['R2','RMSE','평균차이']].mean().reset_index()
pd.set_option('display.width',250); P=A.pivot_table(index=['기준','밤구분','시험','밤수'],columns='방법',values=['R2','RMSE'],sort=False); print(P.round(3).to_string())
x=A[A['기준']==2].set_index(['시험','밤구분','방법'])['R2']; st,dy='안정적인 밤 (|d| ≤ 2 ℃)','변화가 큰 밤 (|d| > 2 ℃)'; T=[s[0] for s in SETS[:4]]
ga={t:x[(t,st,'외기 이력 보정')]-x[(t,st,'보정 없음')] for t in T}; na={t:x[(t,st,'보정 없음')]-x[(t,dy,'보정 없음')] for t in T}
V=pd.DataFrame([dict(시험=t,**{'(가) 안정적인 밤: 보정 − 보정 없음 R²':round(ga[t],4),'(가) 0.05 이하':ga[t]<=0.05,'(나) 보정 없음: 안정 − 변화 큼 R²':round(na[t],4),'(나) 안정이 높음':na[t]>0}) for t in T]); print(V.to_string())
print(M[(M['기준']==2)&M['밤구분'].str.startswith('안정')].pivot_table(index=['시험','방법'],columns='모델',values='R2',sort=False).round(3).to_string())
with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/안정적인밤_보정없음_결과.xlsx') as w:
    pd.DataFrame({'설명':['안정적인밤_보정없음_PREREG.txt 결과. d = 측정한 밤 평균 외기 − 직전 72 h 평균 외기. 밤 4~30.','학습: VOLTRA 1월 실내 20 ℃ 학습 30벽. 다른 날씨는 2D 모사기. 모델 5개 평균.','평균차이 = 예측 Ψ − 정답 Ψ, RMSE 모두 W/(m·K). 판정은 기준 2 ℃만 쓴다.']}).to_excel(w,sheet_name='설명',index=False)
    V.to_excel(w,sheet_name='판정',index=False); A.round(4).to_excel(w,sheet_name='5모델평균',index=False); M.round(4).to_excel(w,sheet_name='모델별',index=False)
