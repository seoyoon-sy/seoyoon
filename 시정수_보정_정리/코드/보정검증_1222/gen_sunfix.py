"""2월_일사시각수정_PREREG: 태양 위치와 시각을 맞춘 일사로 1월 1일~2월 28일(1416 h) 연속 계산, 학습 30벽 + 독립 9벽. 이어서 돌리기 가능."""
from gen_feb import *
from hbcalc import solar
import gen_feb; G_=gen_feb.G
def sunfix(n=1416,lat=37.477,lon=126.624,tz=9):
    g=np.r_[[float(l.split()[1]) for l in lines(JAN[4])[2][:744]],[float(l.split()[1]) for l in lines(FEB[4])[2]]]       # g[h] = h~h+1시 평균(기상청 h+1시 기록)
    G=0.5*(np.r_[0,g[:-1]]+g); a=solar.sun_position(n,lat,lon,tz,shift=0.0,day0=1)[0]; sa=np.maximum(np.sin(a),0); dn=1+np.arange(n)//24
    kt=np.where(sa>0,G/np.maximum(1367*(1+0.033*np.cos(2*np.pi*dn/365))*np.maximum(sa,1e-3),1e-9),0)
    f=np.where(kt<=0.3,np.clip(1.02-0.254*kt+0.0123*sa,0,1),np.where(kt<0.78,np.clip(1.4-1.749*kt+0.177*sa,0.1,0.97),np.maximum(0.486*kt-0.182*sa,0.1))); f=np.where(kt>=1,1.0,np.clip(f,0,1))   # Reindl (TRNSYS Type16과 같은 식)
    return G,np.where(sa>0,f*G,G),sa
def files2():
    G,D,_=sunfix(); fs=[]
    for i,(a,b) in enumerate(zip(JAN,FEB)):
        t,_,x=lines(a); _,head,y=lines(b); L=x[:744]+y; L=[f'{t}\t{v:.2f}' for v in (G if i==4 else D)] if i>=4 else L
        f=P+f'fix_{i}.{t}'; open(f,'w',encoding='utf-8').write('\n'.join([l for l in head if not l.startswith('TIM')][:1]+['TIM 0 3600 1416']+[l for l in head if not l.startswith(('TIM','COM'))]+L)+'\n'); fs.append(f)
    return tuple(fs)
def job3(a):
    nm,fs=a; t=time.time(); m,pm=gen.wall(nm); s=V.solver(m); s.run(V.bc(*fs,solar_shift_h=0.0,day0=1)); T=np.array([s.series(f'surf_{p}')[:1416] for p in SIM_POS_VOLTRA_ORDER]).T
    sp=Solver(pm); sp.run(Boundary.from_voltra_files(*fs,solar_shift_h=0.0,day0=1),nsteps=1416); pd.to_pickle((nm,dict(T=T,Tp=sp.series('surf')[:1416].copy(),Tin=np.asarray(s.bc.T_in)[:1416].copy(),Tout=np.asarray(s.bc.T_out)[:1416].copy())),pf((nm,'fix'))); print(nm,round(time.time()-t),flush=True)
if __name__=='__main__':
    fs=files2(); b=Boundary.from_voltra_files(*fs,solar_shift_h=0.0,day0=1); ir=b.irradiance()[:1416]; G,D,sa=sunfix(); dni=np.where(sa>0.01,(G-D)/np.maximum(sa,0.01),0)
    print('하루 벽면 일사 kWh/m2 1월',round(ir[:744].sum()/31000,2),'2월',round(ir[744:].sum()/28000,2),'벽면 최대',round(ir[:744].max()),round(ir[744:].max()),'법선 직달 최대',round(dni.max()),'1,000 초과 시간',int((dni>1000).sum()),'확산비율 1월',round(D[:744].sum()/G[:744].sum(),3),'2월',round(D[744:].sum()/G[744:].sum(),3),flush=True)
    if ARG==['test']: raise SystemExit
    J0=jobs(); W=[a for a,b_,f in J0[1:10]]+[a for a,b_,f in J0 if b_=='nh' and f==0.8]; assert len(W)==39; L=[w for w in W if not os.path.exists(pf((w,'fix')))]; print('남은 작업',len(L),flush=True)
    with mp.Pool(4) as p: list(p.imap_unordered(job3,[(w,fs) for w in L],chunksize=1))
    pd.to_pickle(dict(pd.read_pickle(pf((w,'fix'))) for w in W),G_+'bchk/emu3d_sunfix.pkl'); print('done',flush=True)
