"""햇빛이 실내 표면온도를 몇 도 바꾸나: 모사기 일사 있음 - 없음 (이미 있는 4벽), 밤 14 h 평균."""
import sys; sys.argv=['x']
from an_asis import *
ALL=pd.read_pickle('../emu3d_all.pkl')
rows=[]
for s in NS:
    r=RT[s]; a=ALL[(s,20)]; f=FB[(s,'rule')]; n=NS[s]
    Tp=np.r_[a['Tp'][:744],f['Tp']]; Tj=np.r_[a['T'][:744,r],f['T'][:,r]]
    if len(Tp)!=len(n['Tp']): print(s,'len',len(Tp),len(n['Tp']))
    for mo,sl in (('1월',slice(0,30)),('2월',slice(30,57))):
        ix=II[sl]; g=lambda x:x[ix].mean()
        d=20-T0[ix].mean()
        rows.append((mo,s,PSI[s],d,g(n['Tp']),g(Tp)-g(n['Tp']),g(n['T'][:,r]),g(Tj)-g(n['T'][:,r]),g(n['Tp'])-g(n['T'][:,r]),g(Tp)-g(Tj)))
D=pd.DataFrame(rows,columns=['달','벽','Ψ','온도차','일반벽 표면(햇빛0)','햇빛이 올린 일반벽','열교 표면(햇빛0)','햇빛이 올린 열교','ΔTs 햇빛0','ΔTs 햇빛있음'])
D['ΔTs 변화 %']=100*(D['ΔTs 햇빛있음']/D['ΔTs 햇빛0']-1)
D['일반벽 손실비(20-Tp)/ΔT %']=100*(20-D['일반벽 표면(햇빛0)'])/D['온도차']; D['열교 (20-Tj)/ΔT %']=100*(20-D['열교 표면(햇빛0)'])/D['온도차']
print(D.round(3).T.to_string())
D.round(4).to_csv('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/햇빛이_올린_실내표면온도_4벽.csv',index=False,encoding='utf-8-sig')
