import sys; sys.argv=['x']
from an_asis import *
G0=cat(lambda b:np.asarray(b.G)); D0=cat(lambda b:np.asarray(b.D)); z=dict(전일사=G0,확산일사=D0,동쪽벽=I0,외기=T0,대류=HO); pd.to_pickle(z,O+'sun_in.pkl'); d=(20-T0)[II].mean(1)
for k,x in z.items(): a,b=x[:744],x[744:]; f=24/1000 if k in ('전일사','확산일사','동쪽벽') else 1; print(k,'1월',(a.mean()*f).round(3),'2월',(b.mean()*f).round(3),'비',(b.mean()/a.mean()).round(3),'최대',a.max().round(1),b.max().round(1))
print('밤 평균 온도차',d[:30].mean().round(2),d[30:].mean().round(2)); dd=I0.reshape(-1,24).sum(1)/1000; print('하루 동쪽 벽 중앙값',np.median(dd[:31]).round(2),np.median(dd[31:]).round(2),'최소 최대',dd[:31].min().round(2),dd[:31].max().round(2),dd[31:].min().round(2),dd[31:].max().round(2)); print('해 있는 시간 하루 평균(전일사>5)',(G0[:744]>5).sum()/31,(G0[744:]>5).sum()/28)
for k in ('전일사','동쪽벽','외기'): x=z[k]; print(k,x[:744].reshape(-1,24).mean(0).round(1).tolist(),x[744:].reshape(-1,24).mean(0).round(1).tolist())
