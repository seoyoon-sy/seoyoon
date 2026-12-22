import sys; sys.argv=['x']
from common import *
import openpyxl
S=pd.read_pickle(O+'step_keep.pkl'); st={k[0]:v for k,v in pd.read_pickle(G+'step/step30_3d_10.pkl').items()}; P='/tmp/claude-0/s/676462878000/scratchpad/pv/'
for s,c,v in S: t=v['T'][:,RT[s]]; print(c,'| Tj 600 h 이후 흔들림',np.ptp(t[600:]).round(3),'Tp',np.ptp(v['Tp'][600:]).round(3),'| 743/239',(t[743]/t[239]).round(3),'| Tj 상승 폭',(t[240]-t[239]).round(2))
print('일사 0인 30벽: Tj 흔들림 최대',max(np.ptp(st[s]['T'][600:,RT[s]]) for s in TRAIN).round(4),'Tp',max(np.ptp(st[s]['Tp'][600:]) for s in TRAIN).round(4),'0.01 반올림 후 Tp',max(np.ptp(np.round(st[s]['Tp'][600:],2)) for s in TRAIN).round(3),'Tj',max(np.ptp(np.round(st[s]['T'][600:,RT[s]],2)) for s in TRAIN).round(3))
for n,(a,b) in {'일사켠자료시험':(2,2),'실외대류만1월시험':(1,1),'비열교부만일사시험':(0,2)}.items():
    w=openpyxl.load_workbook(P+'검산_모사기로채움.xlsx'); q,p=w['입력2_벽체30'],w['입력1_공통']; c=[j for j in range(2,32) if q.cell(1,j).value.startswith(S[0][0])][0]
    for k in range(744): q.cell(k+2,c).value=round(float(S[a][2]['T'][k,RT[S[0][0]]]),2); p.cell(k+2,4).value=round(float(S[b][2]['Tp'][k]),2)
    w.save(P+n+'.xlsx')
w=openpyxl.load_workbook(P+'검산_모사기로채움.xlsx')
for sh in ('입력1_공통','입력2_벽체30'):
    for row in w[sh].iter_rows(min_row=2,min_col=2):
        for x in row: x.value=None if x.value is None else round(x.value,2)
w.save(P+'반올림시험.xlsx')
