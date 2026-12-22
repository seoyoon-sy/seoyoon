"""VOLTRA로 β를 구하기 위한 입력 파일 묶음과 엑셀 계산틀. 예시 값은 3D 모사기 계단(10 -> 20 ℃) 결과."""
from common import *
import shutil, pathlib
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter as L
OUT=pathlib.Path('/home/user/seoyoon/시정수_보정_정리/VOLTRA_입력파일/실내계단_10_20'); BC=OUT/'BCfile'; BC.mkdir(parents=True,exist_ok=True); S=G+'step/'
# 1) 입력 파일: 1월 모델이 부르는 이름과 똑같이 (Wall_TI_2는 비난방 .vtr이 부르는 이름)
for a,b in ((S+'TO0.FTE','wall_TO.FTE'),(S+'TIstep10.FTE','Wall_TI.FTE'),(S+'TIstep10.FTE','Wall_TI_2.FTE'),(S+'HOc.FHT','Wall_HO.FHT'),('/home/user/seoyoon/Wall_HI.FHT','Wall_HI.FHT'),(S+'G0.FSG','Wall_IG2.FSG'),(S+'D0.FSD','Wall_ID2.FSD')): shutil.copy(a,BC/b)
def val(f): return np.array([float(l.split()[1]) for l in open(f,encoding='utf-8').read().splitlines() if l.replace('"','').split()[:1]==[str(f).split('.')[-1]]])[:744]
ti=val(BC/'Wall_TI.FTE'); assert len(ti)==744 and (ti[:240]==10).all() and (ti[240:]==20).all() and (val(BC/'wall_TO.FTE')==0).all() and (val(BC/'Wall_IG2.FSG')==0).all() and (val(BC/'Wall_ID2.FSD')==0).all(); print('실외 대류',val(BC/'Wall_HO.FHT')[[0,-1]])
DEP=['0mm','10mm','20mm','30mm','40mm','50mm','75mm','100mm','150mm','200mm','300mm','500mm']
REAL=['0','5','10','20','30','50','75','100','150','200','300','500']; NM=lambda r:f'{REAL[int(r)]} mm ({int(r)+1}번째 출력점, 원본 엑셀 열 이름 {DEP[int(r)]})'   # .vtr 격자 좌표로 확인한 실제 위치
F=pd.read_pickle(S+'fit30_3d_10.pkl'); st={k[0]:v for k,v in pd.read_pickle(S+'step30_3d_10.pkl').items()}
# 2) VOLTRA 출력이 0.01 ℃로 반올림되는 영향
from an12 import fitb
rd=[]
for s in TRAIN: c={k:np.round(v,2) for k,v in st[s].items()}; t,b,_=fitb(c,RT[s]); rd.append((s,F.loc[s,'β'],b,F.loc[s,'τ_i'],t))
rd=pd.DataFrame(rd,columns=['벽','β','β 반올림','τ','τ 반올림']); print('0.01 ℃ 반올림: β 최대 차이 %',(100*(rd['β 반올림']/rd['β']-1)).abs().max().round(2),'중앙값',rd['β'].median().round(4),rd['β 반올림'].median().round(4),'τ 최대 차이',(rd['τ']-rd['τ 반올림']).abs().max())
# 3) 엑셀
EX='단열재 조정 0.01+결로 방지 단열재 7.4'; e=st[EX]; r=RT[EX]
wb=Workbook(); H=Font(bold=True,color='FFFFFF',name='맑은 고딕'); HF=PatternFill('solid',fgColor='1F4E79'); Y=PatternFill('solid',fgColor='FFF2CC'); B=Font(bold=True,name='맑은 고딕'); th=Side(style='thin',color='D9D9D9')
def head(ws,row,vals):
    for j,v in enumerate(vals,1): c=ws.cell(row,j,v); c.font=H; c.fill=HF; c.alignment=Alignment(wrap_text=True,vertical='center',horizontal='center')
w=wb.active; w.title='결과'; q=wb.create_sheet('입력'); m=wb.create_sheet('맞춤'); g=wb.create_sheet('벽 목록')
head(q,1,['시간 (h)','실내 온도 Ti (℃)','실외 온도 To (℃)','비열교부 표면온도 Tp (℃)','대표 깊이 표면온도 Tj (℃)','비율 (Tp−Tj)/(Ti−To)'])
for k in range(744):
    q.cell(k+2,1,k)
    for j,v in zip((2,3,4,5),(e['Tin'][k],e['Tout'][k],e['Tp'][k],e['T'][k,r])): c=q.cell(k+2,j,round(float(v),4)); c.fill=Y; c.number_format='0.00'
    c=q.cell(k+2,6,f'=(D{k+2}-E{k+2})/(B{k+2}-C{k+2})'); c.number_format='0.0000'
f0,f1=6,125; a,z=9,208; X=lambda c:f'{L(c)}${a}:{L(c)}${z}'
for i,t in enumerate(['τ_i 후보 (h)','한 시간에 따라가는 비율','β (원점 통과 직선)','남은 오차 제곱합']): m.cell(i+1,1,t).font=B
head(m,6,['시간 (h)','Ti','ΔT = Ti−To','비율','부푼 정도 y'])
m.cell(6,6,'← 아래는 τ_i 후보별 실내 이동평균')
for i in range(a-2,z+1):
    k=239+i-(a-2); m.cell(i,1,k); m.cell(i,2,f'=입력!B{k+2}'); m.cell(i,3,f'=입력!B{k+2}-입력!C{k+2}'); m.cell(i,4,f'=입력!F{k+2}'); m.cell(i,5,f'=D{i}/결과!$B$7-1')
for t in range(1,121):
    c=f0+t-1; l=L(c); m.cell(1,c,t); m.cell(2,c,f'=1-EXP(-1/{l}1)')
    m.cell(3,c,f'=SUMPRODUCT(($B${a}:$B${z}-{X(c)})/$C${a}:$C${z},$E${a}:$E${z})/SUMPRODUCT((($B${a}:$B${z}-{X(c)})/$C${a}:$C${z})^2)')
    m.cell(4,c,f'=SUMPRODUCT(($E${a}:$E${z}-{l}$3*($B${a}:$B${z}-{X(c)})/$C${a}:$C${z})^2)')
    m.cell(a-2,c,f'=$B{a-2}')
    for i in range(a-1,z+1): m.cell(i,c,f'={l}{i-1}+{l}$2*($B{i}-{l}{i-1})')
R1=f'맞춤!${L(f0)}$1:${L(f1)}$1'; R3=R1.replace('$1','$3'); R4=R1.replace('$1','$4')
w['A1']='VOLTRA 실내 계단(10 → 20 ℃)으로 β 구하기'; w['A1'].font=Font(bold=True,size=14,name='맑은 고딕')
w['A2']='"입력" 시트의 노란 칸에 VOLTRA 결과 744시간을 붙여 넣으면 아래 값이 자동으로 바뀝니다. 지금 들어 있는 값은 예시(3D 모사기, Ψ 0.748 벽)입니다.'
head(w,4,['항목','값','설명'])
rows=[('β',f'=INDEX({R3},MATCH(MIN({R4}),{R4},0))','이 벽의 β. "벽 목록" 시트의 VOLTRA β 칸에 옮겨 적으세요.','0.000'),
('τ_i (h)',f'=INDEX({R1},MATCH(MIN({R4}),{R4},0))','실내 쪽 시정수. 1~120 h 가운데 오차가 가장 작은 값','0'),
('정상상태 비율','=AVERAGE(입력!F602:F745)','600~743 h 평균. 부푼 정도의 기준','0.0000'),
('맞춤 R²',f'=1-MIN({R4})/DEVSQ(맞춤!$E${a}:$E${z})','직선이 얼마나 잘 맞는지. 0.9보다 낮으면 β 하나로 설명이 잘 안 되는 벽','0.000'),
('맞춤 RMSE',f'=SQRT(MIN({R4})/200)','부푼 정도 y의 오차 (단위 없음)','0.0000')]
for i,(p,f,d,nf) in enumerate(rows,5): w.cell(i,1,p).font=B; c=w.cell(i,2,f); c.number_format=nf; w.cell(i,3,d)
head(w,11,['입력 확인','결과','확인하는 것'])
ck=[('시간 수','=IF(AND(COUNT(입력!B2:B745)=744,COUNT(입력!D2:D745)=744,COUNT(입력!E2:E745)=744),"맞음","744개가 아님")','744시간이 모두 있는지'),
('실내 계단','=IF(AND(ABS(입력!B241-10)<0.01,ABS(입력!B242-20)<0.01),"맞음","시간이 밀렸거나 파일이 다름")','239 h는 10 ℃, 240 h는 20 ℃인지'),
('실외 온도','=IF(MAX(입력!C2:C745)-MIN(입력!C2:C745)+ABS(입력!C2)<0.01,"맞음","0 ℃가 아님")','계속 0 ℃인지'),
('일사 0 확인','=IF(MAX(입력!D602:D745)-MIN(입력!D602:D745)<0.1,"맞음","낮마다 흔들림: 일사 파일 확인")','600 h 이후 표면온도가 낮밤으로 흔들리지 않는지'),
('표면온도 순서','=IF(AVERAGE(입력!D602:D745)>AVERAGE(입력!E602:E745),"맞음","Tp와 Tj가 바뀜")','비열교부가 접합부보다 따뜻한지')]
for i,(p,f,d) in enumerate(ck,12): w.cell(i,1,p).font=B; w.cell(i,2,f); w.cell(i,3,d)
for c,x in zip('ABC',(18,26,78)): w.column_dimensions[c].width=x
for c,x in zip('ABCDEF',(10,16,16,20,22,20)): q.column_dimensions[c].width=x
m.column_dimensions['A'].width=24; q.freeze_panes='B2'; m.freeze_panes='F7'
SIX={'단열재 조정 0.01+결로 방지 단열재 5':'중앙값을 정하는 벽','단열재 조정 0.01+결로 방지 단열재 4.3':'중앙값을 정하는 벽','단열재 조정 0.01+결로 방지 단열재 10.2':'β가 작은 쪽(25 % 근처)','결로 방지 단열재 1.6':'β가 큰 쪽(75 % 근처)','결로 방지 단열재 0.022':'β 최솟값, 직선이 잘 안 맞는 벽','단열재 조정 0.06+결로 방지 단열재 0.0001':'β 최댓값'}
assert all(s in TRAIN for s in SIX)
head(g,1,['벽 (VOLTRA 케이스 이름)','먼저 돌릴 6개','Ψ (W/(m·K))','대표 깊이 (Tj로 쓸 열)','모사기 β','모사기 τ_i (h)','VOLTRA β (적는 칸)','VOLTRA τ_i (적는 칸)','β 차이 (%)'])
od=sorted(TRAIN,key=lambda s:(s not in SIX,list(SIX).index(s) if s in SIX else 0,PSI[s]))
for i,s in enumerate(od,2):
    for j,v in enumerate((s,SIX.get(s,''),round(PSI[s],3),NM(RT[s]),round(float(F.loc[s,'β']),3),int(F.loc[s,'τ_i'])),1): g.cell(i,j,v)
    g.cell(i,7).fill=Y; g.cell(i,8).fill=Y; c=g.cell(i,9,f'=IF(G{i}="","",(G{i}/E{i}-1)*100)'); c.number_format='0.0'
g.cell(33,1,'중앙값 (30벽을 모두 적었을 때 대표 β, τ_i)').font=B
for j in (5,6): g.cell(33,j,f'=MEDIAN({L(j)}2:{L(j)}31)').number_format='0.000'
for j in (7,8): g.cell(33,j,f'=IF(COUNT({L(j)}2:{L(j)}31)=30,MEDIAN({L(j)}2:{L(j)}31),"30개 필요")').number_format='0.000'
for c,x in zip('ABCDEFGHI',(48,34,14,48,12,14,18,18,12)): g.column_dimensions[c].width=x
g.freeze_panes='B2'; w.row_dimensions[4].height=20
wb.save(OUT/'β_계산틀_벽체1개용.xlsx'); print('저장',EX,'기대값 β',F.loc[EX,'β'],'τ_i',F.loc[EX,'τ_i'],'R2',F.loc[EX,'맞춤 R2'])
# 같은 EPS면 비열교부 온도가 벽마다 같은지
n=VD['normal']; a_=[s for s in TRAIN if s.startswith('결로 방지')]; print('결로 방지 벽끼리 VOLTRA 비열교부 온도 최대 차이',max(np.abs(n[s]['Tp']-n[a_[0]]['Tp']).max() for s in a_)); a2=[s for s in TRAIN if s.startswith('단열재 조정 0.01+')]; print('0.01 벽끼리',max(np.abs(n[s]['Tp']-n[a2[0]]['Tp']).max() for s in a2))
