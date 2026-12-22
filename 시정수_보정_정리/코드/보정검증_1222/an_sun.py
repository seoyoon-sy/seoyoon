"""2월_일사원인_PREREG.txt. 1 원인 확인, 2~4 일사를 넣은 외기 이력(학습은 VOLTRA 1월 20 ℃ 30벽만)."""
import os; os.environ['HB_VARIANT']='3d'
import sys; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G+'../emu/examples'); STEP=sys.argv[1] if len(sys.argv)>1 else 'all'
from common import *
import gen
from hbcalc import Boundary
FB=pd.read_pickle(O+'emu3d_feb.pkl'); NS=pd.read_pickle(O+'emu3d_nosun.pkl'); J=I[:27]; P=O+'feb/'
JO=VD['normal'][TRAIN[0]]['Tout']; FO=FB[(TRAIN[0],'rule')]['Tout']
bJ=Boundary.from_voltra_files(gen.D+'wall_TO.FTE',gen.TIF[20],gen.D+'Wall_HO.FHT',gen.D+'Wall_HI.FHT',gen.D+'Wall_IG2.FSG',gen.D+'Wall_ID2.FSD',solar_shift_h=0.0)
bF=Boundary.from_voltra_files(*[P+f'rule_{i}.{t}' for i,t in enumerate(('FTE','FTE','FHT','FHT','FSG','FSD'))],solar_shift_h=0.0,day0=22)
AB=1-gen.wall(TRAIN[0])[1].materials[1].refl; IR=np.r_[bJ.irradiance()[:744],bF.irradiance()[240:912]]; HO=np.r_[bJ.h_out[:744],bF.h_out[240:912]]
ALL=np.r_[JO,FO]; assert np.abs(bJ.T_out[:744]-JO).max()<0.02 and len(IR)==1416; SA=ALL+AB*IR/HO; E=emaf(ALL,TAU); ES=emaf(SA,TAU)
print('흡수율',AB,'일사가 올린 이력 평균(밤 평균) 1월',(ES-E)[I].mean().round(2),'2월',(ES-E)[744+J].mean().round(2),'2월 최대',(ES-E)[744+J].mean(1).max().round(2))
def rat(c,r,II,e): dT=c['Tin'][II]-c['Tout'][II]; return ((c['Tp']-c['T'][:,r])[II]/(c['Tin'][II]-e)).mean(1)
print('원인 확인: 보정 후 비율 2월/1월'); ck=[]
for s,c in NS.items():
    r=RT[s]; ns=rat(c,r,744+J,E[744+J]).mean()/rat(c,r,I[3:],E[I[3:]]).mean(); w1=rat(VD['normal'][s],r,I[3:],E[I[3:]]).mean(); f=FB[(s,'rule')]
    su=rat(f,r,J,E[744+J]).mean()/w1; sa=rat(f,r,J,ES[744+J]).mean()/rat(VD['normal'][s],r,I[3:],ES[I[3:]]).mean(); ck.append((s,su,ns,sa)); print(s,'일사 있음',round(su,3),'일사 0',round(ns,3),'| 일사 넣은 이력',round(sa,3))
print('판정 1',all(0.95<=x[2]<=1.05 for x in ck) and all(x[1]<0.90 for x in ck))
if STEP=='1': raise SystemExit
def fs(c,r,II,e,b=0.0):
    Ti=c['Tin'][II]; dT=Ti-c['Tout'][II]; q=(c['Tp']-c['T'][:,r])[II]; g=(Ti.max(1)-Ti[:,0])>=GTH
    D=Ti-e+np.where(g[:,None],b*(Ti-np.array([emaf(c['Tin'][h],TAU) for h in II])),0.0); return np.c_[dT.mean(1),(q*dT/D).mean(1)]
IND=pd.read_pickle(G+'indnh/emu3d_indnh.pkl')
def one(n):
    X={s:fs(VD['normal'][s],RT[s],I,ES[I]) for s in TRAIN}; assert all(np.ptp(VD['normal'][s]['Tin'])==0 for s in TRAIN); MH=load(n); rows=[]
    for s in [None]+TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[n]().fit(np.vstack([X[x] for x in tr]),np.concatenate([np.full(30,PSI[x]) for x in tr])); old=MH[('H',s)]
        for w in (TE9 if s is None else [s]):
            r=RT[w] if s else RX[w]; ja=VD['normal' if s else 'test'][w]; nh=VD['nh'][w] if s else IND[(w,'nh')]
            for t,c,II,o in (('1월',ja,I,0),('비난방',nh,I,0),('2월',FB[(w,'rule')],J,744)):
                for lab,mm,e in (('외기 이력',old,E),('일사 넣은 이력',m,ES)):
                    p=mm.predict(fs(c,r,II,e[o+II],B0)); rows+=[(t,'독립 9벽' if s is None else '학습 30벽',n,lab,w,i+1,PSI[w],q) for i,q in enumerate(p)]
    pd.DataFrame(rows,columns=['자료','시험','모델','방법','벽','밤','정답','예측']).to_pickle(O+f'sun_{n}.pkl'); print(n,flush=True)
if STEP!='sum': one(STEP) if STEP in MOD else [one(n) for n in MOD]
if STEP in ('all','sum'):
    D=pd.concat([pd.read_pickle(O+f'sun_{n}.pkl') for n in MOD]); D['구간']=np.where(D['자료']=='비난방',PH[D['밤']-1],'전체')
    dd=np.array([IR[max(0,h[0]-18):h[0]].sum()/1000 for h in np.vstack([I,744+J])]); d1,d2=dd[:30],dd[30:]; dt2=(20-FO[J]).mean(1); dt1=(20-JO[I]).mean(1)
    T=lambda g:g.groupby(['자료','구간','시험','방법','모델'],sort=False).apply(lambda x:pd.Series(met(x['정답'],x['예측'])),include_groups=False)
    M=T(D); print(M.groupby(level=[0,1,2,3],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string()); K=M.reset_index()
    a=K[K['자료']=='1월'].set_index(['시험','방법','모델']); f=K[K['자료']=='2월'].set_index(['시험','방법','모델']); C=pd.DataFrame({'1월 R2':a['R2'],'1월 RMSE':a['RMSE'],'2월 R2':f['R2'],'2월 RMSE':f['RMSE'],'2월 평균차이':f['평균차이']}); C['통과']=(C['2월 R2']>=C['1월 R2']-0.05)&(C['2월 평균차이'].abs()<=0.02); print(C.round(3).to_string())
    ok=[n for n in MOD if all(C.loc[(l,'일사 넣은 이력',n),'통과'] for l in ('학습 30벽','독립 9벽'))]; mm=M['R2'].groupby(level=[0,1,2,3]).mean(); g=[mm[(x,y,'학습 30벽','일사 넣은 이력')]-mm[(x,y,'학습 30벽','외기 이력')] for x,y in (('1월','전체'),('비난방','난방 직후'))]; print('판정 (가)',ok,'(나)',g,all(v>=-0.02 for v in g))
    fe=D[D['자료']=='2월']; inn=(dt2>=dt1.min())&(dt2<=dt1.max()); lo=d2<=d1.max(); print('일사 1월 이하인 밤',int(lo.sum()),'ΔT 범위 안',int(inn.sum()),'둘 다',int((lo&inn).sum()),'1월 최대 일사',d1.max().round(2)); Q=[]
    for l,k in (('ΔT 범위 안',inn),('ΔT 범위 밖',~inn),('일사 1월 이하',lo),('일사 1월 초과',~lo),('둘 다 1월 범위 안',lo&inn)):
        x=T(fe[fe['밤'].isin(np.where(k)[0]+1)]).reset_index(); x['밤 구분']=l; Q.append(x)
    Q=pd.concat(Q); print(Q.groupby(['밤 구분','시험','방법'],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string()); print(Q[(Q['모델']=='2차다항')&(Q['시험']=='독립 9벽')][['밤 구분','방법','R2','RMSE','평균차이','n']].round(3).to_string())
    pd.to_pickle(dict(ck=ck,M=M,C=C,Q=Q,D=D,ok=ok,g=g),O+'an_sun.pkl')
