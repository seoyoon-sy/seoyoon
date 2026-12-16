"""여러 회귀/분류 모델 비교. 학습은 모사기(2D) 데이터만, 스케일러 등 전처리는 파이프라인 안에서 학습 데이터로만 맞춤.
비난방(볼트라)과 독립은 보고용 검증만."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from analysis import *
import time
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, FunctionTransformer
from sklearn.linear_model import LinearRegression, RidgeCV, HuberRegressor, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.compose import TransformedTargetRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
R=0
def ratio(X): return np.c_[X[:,1]/X[:,0]]
def dt_ratio(X): return np.c_[X[:,0],X[:,1]/X[:,0]]
class ClsExp(BaseEstimator,RegressorMixin):
    """분류 모델: 벽(Ψ 값)을 범주로 학습, 예측 Ψ = 확률 가중 평균(exp) 또는 최빈 범주(arg)."""
    def __init__(self,clf=None,mode='exp'): self.clf=clf; self.mode=mode
    def fit(self,X,y):
        self.v_,lab=np.unique(np.round(y,6),return_inverse=True); self.c_=clone(self.clf).fit(X,lab); return self
    def predict(self,X):
        p=self.c_.predict_proba(X); v=self.v_[self.c_.classes_]
        return p@v if self.mode=='exp' else v[p.argmax(1)]
def ft(f): return FunctionTransformer(f)
def std_y(m): return TransformedTargetRegressor(m,transformer=StandardScaler())
MODELS={
 '선형(ΔT,ΔTs)':lambda: make_pipeline(StandardScaler(),LinearRegression()),
 '선형(ΔTs/ΔT)':lambda: make_pipeline(ft(ratio),LinearRegression()),
 '2차다항':lambda: make_pipeline(StandardScaler(),PolynomialFeatures(2),LinearRegression()),
 '3차다항_Ridge':lambda: make_pipeline(StandardScaler(),PolynomialFeatures(3),StandardScaler(),RidgeCV(np.logspace(-4,3,15))),
 '2차다항(ΔT,비율)':lambda: make_pipeline(ft(dt_ratio),StandardScaler(),PolynomialFeatures(2),LinearRegression()),
 'Huber(ΔTs/ΔT)':lambda: make_pipeline(ft(ratio),StandardScaler(),HuberRegressor()),
 'KNN3':lambda: make_pipeline(MinMaxScaler(),KNeighborsRegressor(3,weights='distance')),
 'KNN15':lambda: make_pipeline(MinMaxScaler(),KNeighborsRegressor(15,weights='distance')),
 'KNN50_uniform':lambda: make_pipeline(MinMaxScaler(),KNeighborsRegressor(50)),
 'RF':lambda: RandomForestRegressor(300,random_state=R,n_jobs=1),
 'RF_leaf20':lambda: RandomForestRegressor(300,min_samples_leaf=20,random_state=R,n_jobs=1),
 'ExtraTrees_leaf10':lambda: ExtraTreesRegressor(300,min_samples_leaf=10,random_state=R,n_jobs=1),
 'HistGB':lambda: HistGradientBoostingRegressor(random_state=R),
 'SVR':lambda: make_pipeline(StandardScaler(),SVR(C=10,gamma=2,epsilon=0.01)),
 'SVR_부드러움':lambda: make_pipeline(StandardScaler(),SVR(C=1,gamma=0.5,epsilon=0.01)),
 'ANN':lambda: make_pipeline(StandardScaler(),std_y(MLPRegressor(hidden_layer_sizes=(32,16),alpha=1e-3,max_iter=3000,tol=1e-7,n_iter_no_change=50,random_state=R))),
 'GPR':lambda: make_pipeline(StandardScaler(),std_y(GaussianProcessRegressor(ConstantKernel()*RBF([1,1])+WhiteKernel(),normalize_y=False,random_state=R))),
 '분류_RF_기댓값':lambda: ClsExp(RandomForestClassifier(300,min_samples_leaf=5,random_state=R,n_jobs=1),'exp'),
 '분류_RF_최빈':lambda: ClsExp(RandomForestClassifier(300,min_samples_leaf=5,random_state=R,n_jobs=1),'arg'),
 '분류_로지스틱_기댓값':lambda: make_pipeline(StandardScaler(),PolynomialFeatures(2),ClsExp(LogisticRegression(C=10,max_iter=5000),'exp')),
}
FC={}
def F(k,win):
    if (k,win) not in FC: FC[(k,win)]=feats(get(*k),win)
    return FC[(k,win)]
def fitm(name,trainsets,win):
    assert all(k[0] in ('V','E') for k in trainsets), '비난방 데이터는 학습 금지'
    assert len({k[0] for k in trainsets})==1, '출처 혼합 금지'
    X=np.vstack([F(k,win) for k in trainsets]); y=np.repeat([PSI[k[1]] for k in trainsets],30)
    if name=='GPR' and len(X)>1500:   # 계산량 때문에 학습점 매 3번째 밤만 사용(벽, 수준은 모두 포함)
        X,y=X[::3],y[::3]
    return MODELS[name]().fit(X,y)
TRS={'20 ℃만':[20],'18~22 ℃':LV5}
if __name__=='__main__':
    names=sys.argv[1].split(',') if len(sys.argv)>1 else list(MODELS)
    for name in names:
        t=time.time(); rows=[]
        for win in ['14h','8h']:
            for trn,lv in TRS.items():
                for s in TRAIN:
                    m=fitm(name,[('E',x,l) for x in TRAIN if x!=s for l in lv],win)
                    for x in LVALL: rows+=[(win,trn,f'LOCO {x:g} ℃',s,n,PSI[s],p) for n,p in enumerate(m.predict(F(('E',s,x),win)))]
                    rows+=[(win,trn,'비난방(볼트라)',s,n,PSI[s],p) for n,p in enumerate(m.predict(F(('VNH',s),win)))]
                m=fitm(name,[('E',x,l) for x in TRAIN for l in lv],win)
                for s in TEST: rows+=[(win,trn,'독립(볼트라 10)',s,n,PSI[s],p) for n,p in enumerate(m.predict(F(('V',s),win)))]
                for s in T9:
                    for x in LVALL: rows+=[(win,trn,f'독립(모사 9) {x:g} ℃',s,n,PSI[s],p) for n,p in enumerate(m.predict(F(('E',s,x),win)))]
        P=pd.DataFrame(rows,columns=['구간','학습','검증','벽','밤','정답','예측']); P['모델']=name; P['차이']=P.예측-P.정답
        P.to_pickle(G+'zoo/'+name.replace('/','÷')+'.pkl'); print(name,f'{time.time()-t:.0f}s',flush=True)
