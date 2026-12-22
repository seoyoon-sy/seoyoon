"""P2, P3가 폭주한 이유: 분모, 시간별 h_o, 선형 겹침 점검."""
import sys; sys.argv=['x']
from an_ostep import *
z=pd.read_pickle(O+'an_ostep.pkl'); dm,tm,G_=z['dm'],z['tm'],z['G']; ho=np.asarray(b.h_out)[:1416]; SC=To+0.9*IR/16.032; d1,d2=slice(24*3,744),slice(744,1416)
print('dm',dm,'tm',tm,'(중앙값 16.5를 정수로 자름)'); sun=IR>50
print('h_o 평균 1월',ho[:744].mean().round(2),'2월',ho[744:].mean().round(2),'| 해 있을 때',ho[:744][sun[:744]].mean().round(2),ho[744:][sun[744:]].mean().round(2),'해 있을 때 h_o<6 비율',(ho[:744][sun[:744]]<6).mean().round(2),(ho[744:][sun[744:]]<6).mean().round(2))
print('일사 항 평균 ℃: 시간별 h_o',(SA-To)[:744].mean().round(2),(SA-To)[744:].mean().round(2),'| h 16.032 일정',(SC-To)[:744].mean().round(2),(SC-To)[744:].mean().round(2))
for lab,e in {'P0':emaf(To,TAU),'P1':emaf(sh(To,dm),tm),'P2':emaf(sh(SA,dm),tm),'P3':conv(SA,G_),'P2 h일정':emaf(sh(SC,dm),tm),'P3 h일정':conv(SC,G_)}.items(): D=20-e; print(lab,'분모 (Ti-이력) 밤 최소: 1월',D[II[:30]].min().round(2),'2월',D[II[30:]].min().round(2),'| 밤평균 최소 2월',D[II[30:]].mean(1).min().round(2),'| 분모<3 ℃ 시간 2월',int((D[II[30:]]<3).sum()))
# 선형 겹침: 벽마다 자기 반응 곡선으로 q를 예측해 모사기 q와 비교 (시정수나 대표값 근사가 없는 참고)
rows=[]
for s in TRAIN:
    c=E9[s]; r=RT[s]; q=(c['Tp']-c['T'][:,r]); o=OS[s]; g=resp(o,r); K=(o['Tp']-o['T'][:,r])[600:].mean()/10; g=g/1.0
    for lab,x in (('기온만',To),('일사, 시간별 h_o',SA),('일사, h 16.032',SC)):
        p=K*(20-conv(x,g)); rows.append((lab,s,(q[II[2:30]].mean()/p[II[2:30]].mean()),(q[II[30:]].mean()/p[II[30:]].mean()),np.corrcoef(q[II[30:]].mean(1),p[II[30:]].mean(1))[0,1]))
L=pd.DataFrame(rows,columns=['바깥 입력','벽','1월 실제/예측','2월 실제/예측','2월 밤평균 상관']); print(L.groupby('바깥 입력',sort=False).median(numeric_only=True).round(3).to_string())
