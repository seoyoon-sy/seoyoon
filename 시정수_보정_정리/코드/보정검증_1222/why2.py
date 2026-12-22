import sys; sys.argv=['x']
from an_ostep import *
z=pd.read_pickle(O+'an_ostep.pkl'); NS=pd.read_pickle(O+'emu3d_nosun.pkl'); print('일사 0 자료',len(NS),list(NS)[:4]); SC=0.9*IR/16.032; rows=[]
for k in NS:
    s=k[0] if isinstance(k,tuple) else k
    if s not in OS: print('학습 벽 아님',s); continue
    r=RT[s]; g=resp(OS[s],r); K=(OS[s]['Tp']-OS[s]['T'][:,r])[600:].mean()/10; qn=NS[k]['Tp']-NS[k]['T'][:,r]; qs=E9[s]['Tp']-E9[s]['T'][:,r]; p=K*(20-conv(To,g)); d=K*conv(SC,g); 
    for lab,ix in (('1월',II[2:30]),('2월',II[30:])): rows.append((s,lab,qn[ix].mean()/p[ix].mean(),(qn-qs)[ix].mean()/d[ix].mean(),np.corrcoef((qn-qs)[ix].ravel(),d[ix].ravel())[0,1]))
print(pd.DataFrame(rows,columns=['벽','달','일사 0: 실제/예측','햇빛 몫: 실제/예측','햇빛 몫 시간별 상관']).round(3).to_string())
