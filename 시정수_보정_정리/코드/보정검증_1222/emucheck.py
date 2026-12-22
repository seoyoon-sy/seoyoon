"""설명용: 2D 모사기에 원래 순서 1월을 넣었을 때 VOLTRA로 학습한 모델(보정 없음)의 성능. 모사기 때문에 떨어진 것인지 확인."""
from common import *
import glob
E=pd.read_pickle(G+'emu_all.pkl'); k0=[k for k in E if TRAIN[0] in str(k)]; print(k0[:8])
key=next(k for k in ((TRAIN[0],20),(TRAIN[0],20.0),(TRAIN[0],'20')) if k in E); WX=pd.read_pickle(G+'emu_wx.pkl'); out=[]
for lab,src in (('VOLTRA 1월 원래 순서',lambda s:VD['normal'][s]),('모사기 1월 원래 순서',lambda s:E[(s,key[1])]),('모사기 순서 거꾸로',lambda s:WX[(s,'rev')]),('모사기 순서 무작위',lambda s:WX[(s,'perm')])):
    for n in MOD:
        M=load(n)
        for m in 'AH':
            p=np.concatenate([M[(m,s)].predict(feat(src(s),RT[s],m,0.0)) for s in TRAIN]); y=np.repeat([PSI[s] for s in TRAIN],30); out.append((lab,n,'보정 없음' if m=='A' else '외기 이력',met(y,p)['R2'],met(y,p)['RMSE']))
d=pd.DataFrame(out,columns=['자료','모델','방법','R2','RMSE']); x=d.pivot_table(index=['방법','자료'],columns='모델',values=['R2','RMSE'],sort=False); x[('R2','평균')]=x['R2'].mean(axis=1); x[('RMSE','평균')]=x['RMSE'].mean(axis=1); pd.set_option('display.width',250); print(x.round(3).to_string())
