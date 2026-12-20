# 한양대 PV 누적발전량 -> 시간별 발전량(kWh) -> 하계 맑은날/흐린날 정규화 곡선
import pandas as pd, numpy as np
D='/root/.claude/uploads/01200974-c00d-5ff1-bada-c315cef4e189/'
pv=pd.read_csv(D+'4de2c52b-HYU_PV_251001_260811.csv',encoding='cp949')
pv['dev']=pv.V_DEVICE_NM.str.extract(r'#(\d+)')[0]          # 이름이 중간에 바뀌어서 번호로 통일
pv['t']=pd.to_datetime(pv.V_TIME.astype(str),format='%Y%m%d%H')
w=pv.pivot_table(index='t',columns='dev',values='D_TOT_GEN_KWH',aggfunc='last').sort_index()
inc=w.diff()                                                  # 누적 -> 증분
inc=inc.where((inc>=0)&(inc<2000))                            # 리셋/이상치 제거
tot=inc.sum(axis=1,min_count=1)
print('시간 수',len(tot),'결측',tot.isna().sum(),' 최대시간발전(kWh)',tot.max())
print('인버터 수',w.shape[1], '인버터별 평균시간발전', inc.mean().round(1).to_dict())
tot.to_csv('pv_hourly_total.csv',header=['kWh'])
s=tot['2026-06-01':'2026-08-11']
daily=s.resample('D').sum()
print(daily.describe())
print('상위 5일',daily.nlargest(5).round(0).to_dict()); print('하위 5일',daily.nsmallest(5).round(0).to_dict())
hod=s.groupby(s.index.hour).mean()
print((hod/hod.max()).round(2).to_dict())
clear=daily.nlargest(10).index; cloud=daily[daily<daily.quantile(.25)].index
def prof(days): 
    x=s[s.index.normalize().isin(days)]; return x.groupby(x.index.hour).mean()
c,l=prof(clear),prof(cloud); m=c.max()
out=pd.DataFrame({'clear':c/m,'cloudy':l/m}); out.index.name='hour_end'
out.to_csv('pv_profile_normalized.csv'); print(out.round(2).T.to_string())
