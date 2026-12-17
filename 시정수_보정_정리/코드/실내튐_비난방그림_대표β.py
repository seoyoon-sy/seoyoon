import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import paper2 as P, pandas as pd, glob
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
d=pd.concat([pd.read_pickle(f) for f in glob.glob(O+'evalC_*.pkl')]); d=d[(d.시험=='VOLTRA 비난방')&(d.방법=="C대표")].copy()
mm={'SVR':'SVR','ANN':'ANN(MLP)','RF':'Random forest','KNN3':'KNN','2차다항':'Regression'}
d['모델']=d.모델.map(mm); d['밤']=d.밤-1; d['τ']='벽별 τ + 실내 튐(대표 β)'; d['학습']='VOLTRA 20 ℃만'; d['구간']='14h'; d['검증']='비난방 (VOLTRA)'
P.ALL=d; P.TAG['벽별 τ + 실내 튐(대표 β)']='tauWall_indoorC_repBeta'; P.TRN['VOLTRA 20 ℃만']='trainVOLTRA20'
P.O='/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/'
P.phase('벽별 τ + 실내 튐(대표 β)','14h','VOLTRA 20 ℃만',[('SVR','SVR'),('ANN','ANN(MLP)'),('RF','Random forest'),('KNN (k = 3)','KNN')],'SVR_ANN_RF_KNN')
