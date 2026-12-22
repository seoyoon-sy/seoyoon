"""외기조건_2월_모사기_PREREG 계산(3D 모사기). 1월 22일부터 예열 240 h + 2월 672 h. h='rule': Wall_HI_Feb, 'jan': 1월 실내 대류계수를 같은 시각에 넣음(독립 9벽). 이어서 돌리기 가능."""
import os; os.environ['HB_VARIANT']='3d'
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import sys; ARG=sys.argv[1:]; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G); sys.path.insert(0,G+'../emu/examples'); sys.path.insert(0,G+'bchk')
import gen, numpy as np, pandas as pd, multiprocessing as mp, time, hashlib
from hbcalc import Boundary, Solver
from hbcalc.validate import SIM_POS_VOLTRA_ORDER
from gen_bchk import jobs
V=gen.V; assert V.IS3D
P=G+'bchk/feb/'; os.makedirs(P,exist_ok=True); F='/home/user/seoyoon/시정수_보정_정리/결과_외기조건/2월_입력파일/'; W=240
JAN=(gen.D+'wall_TO.FTE',gen.TIF[20],gen.D+'Wall_HO.FHT',gen.D+'Wall_HI.FHT',gen.D+'Wall_IG2.FSG',gen.D+'Wall_ID2.FSD')
FEB=tuple(F+x for x in ('wall_TO_Feb.FTE','Wall_TI_Feb.FTE','Wall_HO_Feb.FHT','Wall_HI_Feb.FHT','Wall_IG2_Feb.FSG','Wall_ID2_Feb.FSD'))
def tag(l): return l.replace('"','').split()[:1]
def lines(f): t=f.split('.')[-1]; L=open(f,encoding='utf-8',errors='replace').read().splitlines(); return t,[l for l in L if tag(l)!=[t]],[l for l in L if tag(l)==[t]]
def make():
    out={}
    for k in ('rule','jan'):
        fs=[]
        for i,(a,b) in enumerate(zip(JAN,FEB)):
            t,_,x=lines(a); _,head,y=lines(b); assert len(x)>=744 and len(y)==672,(a,len(x),len(y)); x=x[:744]
            if i==3 and k=='jan': y=x[:672]
            f=P+f'{k}_{i}.{t}'; open(f,'w',encoding='utf-8').write('\n'.join([l for l in head if not l.startswith('TIM')][:1]+[f'TIM 0 3600 {W+672}']+[l for l in head if not l.startswith(('TIM','COM'))]+x[744-W:]+y)+'\n'); fs.append(f)
        out[k]=tuple(fs)
    return out
def pf(k): return P+hashlib.md5(repr(k).encode()).hexdigest()[:12]+'.pkl'
def job(a):
    k,fs=a; nm,h=k; t=time.time(); m,pm=gen.wall(nm); n=W+672
    s=V.solver(m); s.run(V.bc(*fs,solar_shift_h=0.0,day0=22)); T=np.array([s.series(f'surf_{p}')[:n] for p in SIM_POS_VOLTRA_ORDER]).T
    sp=Solver(pm); sp.run(Boundary.from_voltra_files(*fs,solar_shift_h=0.0,day0=22),nsteps=n); c=slice(W,n)
    pd.to_pickle((k,dict(T=T[c],Tp=sp.series('surf')[c].copy(),Tin=np.asarray(s.bc.T_in)[c].copy(),Tout=np.asarray(s.bc.T_out)[c].copy())),pf(k)); print(k,round(time.time()-t),flush=True)
if __name__=='__main__':
    FS=make(); J0=jobs(); TR=[a for a,b,f in J0 if b=='nh' and f==0.8]; TE=[a for a,b,f in J0[1:10]]; assert len(TR)==30 and len(TE)==9
    J=[(s,'rule') for s in TE+TR]+[(s,'jan') for s in TE]
    if ARG==['test']:
        from hbcalc.solar import sun_position
        b=Boundary.from_voltra_files(*FS['rule'],solar_shift_h=0.0,day0=22); j=Boundary.from_voltra_files(*JAN,solar_shift_h=0.0)
        print('시간 수',b.n,'예열 외기가 1월 끝과 같은가',np.abs(b.T_out[:W]-j.T_out[744-W:744]).max(),'예열 일사가 1월 계산과 같은가',np.abs(b.irradiance()[:W]-j.irradiance()[744-W:744]).max(),'위도 등',b.lat,b.lon,b.tz,'2월 벽면 일사 최대',b.irradiance()[W:].max()); raise SystemExit
    L=[k for k in J if not os.path.exists(pf(k))]; print('남은 작업',len(L),'/',len(J),flush=True)
    with mp.Pool(4) as p: list(p.imap_unordered(job,[(k,FS[k[1]]) for k in L],chunksize=1))
    res=dict(pd.read_pickle(pf(k)) for k in J); pd.to_pickle(res,G+'bchk/emu3d_feb.pkl'); print('done',len(res),flush=True)
