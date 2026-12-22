"""2월_일사원인_PREREG 1: 일사 0, 1월 1일~2월 28일(1416 h) 연속, 벽 4개."""
from gen_feb import *
W4=['결로 방지 단열재 1.6','단열재 조정 0.01+결로 방지 단열재 4.3','단열재 조정 0.01+결로 방지 단열재 7.4','단열재 조정 라등급(0.06)']
def files():
    fs=[]
    for i,(a,b) in enumerate(zip(JAN,FEB)):
        t,_,x=lines(a); _,head,y=lines(b); L=x[:744]+y; L=[f'{t}\t0.0']*len(L) if i>=4 else L
        f=P+f'nosun_{i}.{t}'; open(f,'w',encoding='utf-8').write('\n'.join([l for l in head if not l.startswith('TIM')][:1]+['TIM 0 3600 1416']+[l for l in head if not l.startswith(('TIM','COM'))]+L)+'\n'); fs.append(f)
    return tuple(fs)
def job2(a):
    nm,fs=a; m,pm=gen.wall(nm); s=V.solver(m); s.run(V.bc(*fs,solar_shift_h=0.0,day0=1)); T=np.array([s.series(f'surf_{p}')[:1416] for p in SIM_POS_VOLTRA_ORDER]).T
    sp=Solver(pm); sp.run(Boundary.from_voltra_files(*fs,solar_shift_h=0.0,day0=1),nsteps=1416); return nm,dict(T=T,Tp=sp.series('surf')[:1416].copy(),Tin=np.asarray(s.bc.T_in)[:1416].copy(),Tout=np.asarray(s.bc.T_out)[:1416].copy())
if __name__=='__main__':
    fs=files(); b=Boundary.from_voltra_files(*fs,solar_shift_h=0.0,day0=1); assert np.abs(b.irradiance()).max()==0
    with mp.Pool(4) as p: pd.to_pickle(dict(p.map(job2,[(w,fs) for w in W4],chunksize=1)),G+'bchk/emu3d_nosun.pkl'); print('done')
