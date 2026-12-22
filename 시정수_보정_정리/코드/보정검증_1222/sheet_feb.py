import os; os.environ['HB_VARIANT']='3d'
import sys; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G+'../emu/examples')
from common import *
import gen
from hbcalc import Boundary
P=O+'feb/'; q=[]
for sh in (0.0,0.5):
    bJ=Boundary.from_voltra_files(gen.D+'wall_TO.FTE',gen.TIF[20],gen.D+'Wall_HO.FHT',gen.D+'Wall_HI.FHT',gen.D+'Wall_IG2.FSG',gen.D+'Wall_ID2.FSD',solar_shift_h=sh)
    bF=Boundary.from_voltra_files(*[P+f'rule_{i}.{t}' for i,t in enumerate(('FTE','FTE','FHT','FHT','FSG','FSD'))],solar_shift_h=sh,day0=22)
    a,b=bJ.irradiance()[:744],bF.irradiance()[240:912]; q.append(dict(태양위치시각=f'+{sh} h',**{'1월 하루 일사 kWh/m2':a.sum()/31000,'2월 하루 일사 kWh/m2':b.sum()/28000,'1월 최대 W/m2':a.max(),'2월 최대 W/m2':b.max()}))
q=pd.DataFrame(q); print(q.round(2).to_string())
z=pd.read_pickle(O+'an_feb.pkl'); s=pd.read_pickle(O+'an_sun.pkl'); N='W/(m·K)'
R='/home/user/seoyoon/시정수_보정_정리/결과_외기조건/'
info=pd.DataFrame({'설명':['외기조건_2월_모사기_PREREG.txt, 2월_일사원인_PREREG.txt 결과. RMSE와 평균차이(예측 Ψ − 정답 Ψ) 단위 '+N,
'판정 1: 두 방법, 5개 모델 모두 탈락. 2월 기상에는 쓸 수 없다.',f"판정 2: 탈락 (2차 다항, 안정적인 밤, 보정 없음 − 외기 이력 R²: {', '.join(f'{k} {v:+.3f}' for k,v in z['g2'].items())}). 두 방법 모두 R²가 낮다.",
f"판정 3: 통과 (1월 실내 대류계수 − 규칙 값, 5개 모델 평균 R²: {', '.join(f'{k} {v:+.3f}' for k,v in z['g3'].items())}).",
'원인 확인: 통과. 일사를 0으로 하면 2월/1월 비율이 4벽 모두 1.00~1.01, 일사가 있으면 0.81~0.83.','일사를 넣은 외기 이력: 통과 모델 0개로 탈락. 평균 차이는 줄지만 밤마다 흔들림이 크게 남는다.',
'일사 입력 점검(사후): 전일사 파일의 h시 값은 기상청 h+1시 기록(h~h+1시 합)인데 태양 위치는 h시로 계산된다. 거꾸로 구한 법선 직달이 1,400 W/m2를 넘는 시간이 1월 25시간, 2월 8시간. 태양 위치를 +0.5 h로 보면 0시간. 모사기 계산 방식 기준이며 VOLTRA 내부 처리는 확인이 필요하다.']})
with pd.ExcelWriter(R+'외기조건_2월_모사기_결과.xlsx') as e:
    info.to_excel(e,sheet_name='설명',index=False); z['C'].reset_index().round(4).to_excel(e,sheet_name='판정1_모델별',index=False); z['SA'].reset_index().round(4).to_excel(e,sheet_name='밤구분_5모델평균',index=False); z['S'].reset_index().round(4).to_excel(e,sheet_name='밤구분_모델별',index=False); z['H'].reset_index().round(4).to_excel(e,sheet_name='1월실내대류_모델별',index=False)
    pd.DataFrame({'밤':range(1,28),'ΔT 밤 평균 (℃)':z['dt2'].round(2),'직전 72 h와 차이 (℃)':z['d2'].round(2),'안정적인 밤':z['st'],'1월 ΔT 범위 밖':z['out']}).to_excel(e,sheet_name='2월_밤목록',index=False)
    pd.DataFrame(s['ck'],columns=['벽','일사 있음 2월/1월','일사 0 2월/1월','일사 넣은 이력 2월/1월']).round(4).to_excel(e,sheet_name='원인확인_4벽',index=False); s['M'].reset_index().round(4).to_excel(e,sheet_name='일사넣은이력_모델별',index=False); s['Q'].round(4).to_excel(e,sheet_name='일사넣은이력_밤구분',index=False); q.round(3).to_excel(e,sheet_name='일사_시각점검',index=False)
