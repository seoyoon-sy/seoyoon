import numpy as np
D='/home/user/seoyoon/'; O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
def mk(src,tag,vals,out):
    L=open(D+src,encoding='utf-8').read().splitlines(); ix=[i for i,l in enumerate(L) if l.replace('"','').split()[:1]==[tag]]
    assert len(ix)>=744, (src,len(ix)); vals=list(vals)+[vals[-1]]*(len(ix)-744)
    for i,v in zip(ix,vals): L[i]=f'{tag}\t{v:.3f}'
    open(O+out,'w').write('\n'.join(L)+'\n')
ho=np.array([float(l.split()[1]) for l in open(D+'Wall_HO.FHT').read().splitlines() if l.startswith('FHT')])
mk('wall_TO.FTE','FTE',np.zeros(744),'TO0.FTE')
mk('Wall_TI.FTE','FTE',np.r_[np.full(240,13.0),np.full(504,20.0)],'TIstep.FTE')
mk('Wall_TI.FTE','FTE',np.full(744,20.0),'TI20.FTE')
mk('Wall_HO.FHT','FHT',np.full(744,ho.mean()),'HOc.FHT')
mk('Wall_IG2.FSG','FSG',np.zeros(744),'G0.FSG')
mk('Wall_ID2.FSD','FSD',np.zeros(744),'D0.FSD')
print('HO 평균',ho.mean())
