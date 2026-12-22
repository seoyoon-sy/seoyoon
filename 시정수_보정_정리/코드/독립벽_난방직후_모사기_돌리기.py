"""독립벽_난방직후_PREREG: 독립 9벽 3D 모사기 비난방 장면 계산."""
import os; os.environ['HB_VARIANT']='3d'
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import sys, multiprocessing as mp, pandas as pd
sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import gen
if __name__=='__main__':
    assert gen.V.IS3D
    src=open(gen.D+'테스트_비난방까지.py',encoding='utf-8').read(); ns={}
    exec(src[src.index('DEPTHS = '):src.index('MODEL_NAMES =')],ns)
    TEST=[a for a,b in ns['TEST_CASES'] if a!='Model A']
    jobs=[(nm,'nh',gen.TIF['nh'],gen.D+'wall_TO.FTE') for nm in TEST]
    with mp.Pool(3) as p: res=dict(p.map(gen.run,jobs))
    pd.to_pickle(res,'/tmp/claude-0/s/676462878000/scratchpad/g/indnh/emu3d_indnh.pkl'); print('done',len(res))
