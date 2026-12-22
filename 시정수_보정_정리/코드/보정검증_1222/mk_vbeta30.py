"""VOLTRA 30벽 β 일괄 계산틀. 모사기 자료로 채운 판(검산용)과 빈 판을 만든다."""
import sys; sys.argv=['x']
from common import *
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as L
from openpyxl.formatting.rule import FormulaRule
S=G+'step/'; DEP=['0mm','10mm','20mm','30mm','40mm','50mm','75mm','100mm','150mm','200mm','300mm','500mm']
REAL=['0','5','10','20','30','50','75','100','150','200','300','500']; NM=lambda r:f'{REAL[int(r)]} mm ({int(r)+1}번째 출력점, 원본 엑셀 열 이름 {DEP[int(r)]})'   # .vtr 격자 좌표로 확인한 실제 위치
F=pd.read_pickle(S+'fit30_3d_10.pkl'); st={k[0]:v for k,v in pd.read_pickle(S+'step30_3d_10.pkl').items()}
def grp(s):
    for g in ('0.01','0.04','0.05','0.06'):
        if s.startswith('단열재 조') and (s.startswith('단열재 조정 '+g) or s.endswith(' '+g) or s.endswith('('+g+')')) : return '단열재 조정 '+g
    assert s.startswith('결로 방지'), s; return '기본 단열재'
GR=['단열재 조정 0.01','기본 단열재','단열재 조정 0.04','단열재 조정 0.05','단열재 조정 0.06']; n=VD['normal']
for g in GR:
    m=[s for s in TRAIN if grp(s)==g]; assert max(np.abs(n[s]['Tp']-n[m[0]]['Tp']).max() for s in m)==0; print(g,len(m),'1월 VOLTRA 비열교부 최대 차이',max(np.abs(n[s]['Tp']-n[m[0]]['Tp']).max() for s in m),[s for s in m if '조정' not in s and '결로' not in s])
W=sorted(TRAIN,key=lambda s:(GR.index(grp(s)),PSI[s])); W.remove('단열재 조정 0.01+결로 방지 단열재 5'); W.insert(0,'단열재 조정 0.01+결로 방지 단열재 5')
HF=PatternFill('solid',fgColor='1F4E79'); Y=PatternFill('solid',fgColor='FFF2CC'); H=Font(bold=True,color='FFFFFF'); B=Font(bold=True); AL=Alignment(wrap_text=True,vertical='center',horizontal='center')
def head(ws,r,v,c0=1):
    for j,x in enumerate(v,c0): c=ws.cell(r,j,x); c.font=H; c.fill=HF; c.alignment=AL
def build(fill,out):
    wb=Workbook(); w=wb.active; w.title='결과'; p=wb.create_sheet('입력1_공통'); q=wb.create_sheet('입력2_벽체30'); m=wb.create_sheet('계산')
    head(p,1,['시간 (h)','실내 온도 (℃)','실외 온도 (℃)']+[g+'\n비열교부 표면온도 (℃)' for g in GR]); head(q,1,['시간 (h)']+[s+'\n실제 '+NM(RT[s]) for s in W])
    for k in range(744):
        p.cell(k+2,1,k); q.cell(k+2,1,k)
        for j in range(2,9): p.cell(k+2,j).fill=Y; p.cell(k+2,j).number_format='0.00'
        for j in range(2,32): q.cell(k+2,j).fill=Y; q.cell(k+2,j).number_format='0.00'
        if fill:
            e=st[W[0]]; p.cell(k+2,2,round(float(e['Tin'][k]),4)); p.cell(k+2,3,round(float(e['Tout'][k]),4))
            for j,g in enumerate(GR): p.cell(k+2,4+j,round(float(st[[s for s in W if grp(s)==g][0]]['Tp'][k]),4))
            for j,s in enumerate(W): q.cell(k+2,2+j,round(float(st[s]['T'][k,RT[s]]),4))
    # 계산: x 행렬(공통) 200행 x 120, y 200행 x 30, 벽별 후보 120행 x 30
    # 구역 1: 행 5~206 실내 이력 평균(239~440 h), 열 C~ = τ 1~120
    m['A1']='구역 1: 실내 이력 평균 (239~440 h, 가로는 실내 시정수 후보 1~120 h)'; m['A1'].font=B; tc=lambda t:L(2+t)
    for t in range(1,121): m.cell(2,2+t,t); m.cell(3,2+t,f'=1-EXP(-1/{tc(t)}2)')
    m['A2']='후보 (h)'; m['A3']='따라가는 비율'
    for i in range(202):
        k=239+i; r=5+i; m.cell(r,1,k); m.cell(r,2,f'=입력1_공통!B{k+2}')
        for t in range(1,121): m.cell(r,2+t,f'=$B{r}' if i==0 else f'={tc(t)}{r-1}+{tc(t)}$3*($B{r}-{tc(t)}{r-1})')
    X0=210; m.cell(X0-1,1,'구역 2: x = (실내 − 실내 이력 평균)/(실내 − 실외), 241~440 h').font=B
    for i in range(200):
        k=241+i; r=X0+i; m.cell(r,1,k); m.cell(r,2,f'=입력1_공통!B{k+2}-입력1_공통!C{k+2}')
        for t in range(1,121): m.cell(r,2+t,f'=IF($B{r}=0,0,($B{7+i}-{tc(t)}{7+i})/$B{r})')
    XX=X0+200; m.cell(XX,1,'x 제곱합')
    for t in range(1,121): m.cell(XX,2+t,f'=SUMSQ({tc(t)}{X0}:{tc(t)}{X0+199})')
    Y0=XX+5; m.cell(Y0-3,1,'구역 3: 부푼 정도 y = 비율/정상상태 비율 − 1, 241~440 h (가로는 벽체 30개)').font=B; m.cell(Y0-1,1,'정상상태 비율')
    dt=lambda a,b:f'(입력1_공통!$B${a}:$B${b}-입력1_공통!$C${a}:$C${b})'
    for j,s in enumerate(W):
        c=3+j; l=L(c); pc=L(4+GR.index(grp(s))); qc=L(2+j); m.cell(Y0-2,c,s); ok=f'결과!$K${12+j}=744'
        m.cell(Y0-1,c,f'=IF({ok},SUMPRODUCT((입력1_공통!{pc}602:{pc}745-입력2_벽체30!{qc}602:{qc}745)/{dt(602,745)})/144,0)')
        for i in range(200): k=241+i; m.cell(Y0+i,c,f'=IF({l}${Y0-1}=0,0,(입력1_공통!{pc}{k+2}-입력2_벽체30!{qc}{k+2})/$B{X0+i}/{l}${Y0-1}-1)')
    Z0=Y0+205; m.cell(Z0-2,1,'구역 4: 후보마다 직선이 설명하는 양 (Σxy)²/Σx², 가장 큰 후보가 오차가 가장 작다').font=B; m.cell(Z0-1,1,'후보 (h)')
    for t in range(1,121):
        m.cell(Z0+t-1,1,t)
        for j in range(30): l=L(3+j); m.cell(Z0+t-1,3+j,f'=IF(${tc(t)}${XX}=0,0,SUMPRODUCT(${tc(t)}${X0}:${tc(t)}${X0+199},{l}${Y0}:{l}${Y0+199})^2/${tc(t)}${XX})')
    B0_=Z0+122; m.cell(B0_,1,'고른 후보 (h)'); m.cell(B0_+1,1,'β')
    for j in range(30):
        l=L(3+j); m.cell(B0_,3+j,f'=IF({l}{Y0-1}=0,0,MATCH(MAX({l}{Z0}:{l}{Z0+119}),{l}{Z0}:{l}{Z0+119},0))')
        m.cell(B0_+1,3+j,f'=IF({l}{B0_}=0,0,SUMPRODUCT(INDEX($C${X0}:${tc(120)}${X0+199},0,{l}{B0_}),{l}{Y0}:{l}{Y0+199})/INDEX($C${XX}:${tc(120)}${XX},1,{l}{B0_}))')
    # 결과
    w['A1']='VOLTRA 실내 계단(10 → 20 ℃) 30벽체 β'; w['A1'].font=Font(bold=True,size=14); w['A2']='입력1_공통, 입력2_벽체30 시트의 노란 칸을 채우면 자동으로 계산됩니다. 채운 벽체부터 하나씩 나옵니다.'
    w['A4']='대표 β (30벽체 중앙값)'; w['B4']='=IF(COUNT(E12:E41)=30,MEDIAN(E12:E41),"30개가 다 차면 나옵니다")'; w['A5']='대표 실내 시정수 τ_i (h)'; w['B5']='=IF(COUNT(F12:F41)=30,MEDIAN(F12:F41),"30개가 다 차면 나옵니다")'
    w['A6']='지금까지 계산된 벽체 수'; w['B6']='=COUNT(E12:E41)'; w['B4'].number_format='0.000'
    w['A7']='실내 온도 확인'; w['B7']='=IF(COUNT(입력1_공통!B2:B745)<744,"입력 전",IF(AND(ABS(입력1_공통!B241-10)<0.01,ABS(입력1_공통!B242-20)<0.01),"맞음","시간이 밀렸거나 파일이 다름"))'
    w['A8']='실외 온도 확인'; w['B8']='=IF(COUNT(입력1_공통!C2:C745)<744,"입력 전",IF(MAX(입력1_공통!C2:C745)-MIN(입력1_공통!C2:C745)+ABS(입력1_공통!C2)<0.01,"맞음","0 ℃가 아님"))'
    w['A9']='비열교부 5개 확인'; w['B9']=('=IF(COUNT(입력1_공통!D2:H745)=0,"입력 전",IF(COUNT(입력1_공통!D2:H745)=3720,IF(MAX('+','.join(f'MAX(입력1_공통!{c}602:{c}745)-MIN(입력1_공통!{c}602:{c}745)' for c in 'DEFGH')+')>0.015,"흔들림: 일사 파일(0) 확인","맞음"),"덜 채워짐: "&COUNT(입력1_공통!D2:H745)&"/3720"))')
    for r in range(4,10): w.cell(r,1).font=B; w.cell(r,2).alignment=Alignment(horizontal='left')
    head(w,11,['벽체 (VOLTRA 케이스 이름)','비열교부로 쓰는 열','Ψ (W/(m·K))','대표 깊이 (실제 위치)','β','τ_i (h)','맞춤 R²','입력 확인','모사기 β (참고)','차이 (%)','넣은 시간 수'])
    for j,s in enumerate(W):
        r=12+j; l=L(3+j); pc=L(4+GR.index(grp(s))); qc=L(2+j)
        for c,v in enumerate((s,grp(s),round(PSI[s],3),NM(RT[s])),1): w.cell(r,c,v)
        w.cell(r,11,f'=IF(AND($B$7="맞음",$B$8="맞음",COUNT(입력1_공통!{pc}2:{pc}745)=744),COUNT(입력2_벽체30!{qc}2:{qc}745),0)')
        w.cell(r,5,f'=IF(K{r}=744,계산!{l}{B0_+1},"")').number_format='0.000'; w.cell(r,6,f'=IF(K{r}=744,계산!{l}{B0_},"")')
        w.cell(r,7,f'=IF(K{r}=744,1-(SUMSQ(계산!{l}{Y0}:{l}{Y0+199})-MAX(계산!{l}{Z0}:{l}{Z0+119}))/DEVSQ(계산!{l}{Y0}:{l}{Y0+199}),"")').number_format='0.000'
        T=f'입력2_벽체30!{qc}'; w.cell(r,8,f'=IF(COUNT({T}2:{qc}745)=0,"입력 전",IF(COUNT({T}2:{qc}745)<744,"744개가 아님",IF(K{r}=0,"공통 입력 확인",IF(OR({T}242-{T}241<0.3,ABS({T}241-{T}240)>0.1),"시간이 밀림: 240 h에 뛰지 않음",IF(ABS({T}745/{T}241-2)>0.1,"조건 확인: 239 h의 2배가 아님",IF(AVERAGE(입력1_공통!{pc}602:{pc}745)<=AVERAGE({T}602:{qc}745),"열이 바뀜: 비열교부보다 따뜻함",IF(MAX({T}602:{qc}745)-MIN({T}602:{qc}745)>0.05,"흔들림: 일사(0), 실외 대류계수(16.032) 파일 확인","맞음")))))))')
        w.cell(r,9,round(float(F.loc[s,'β']),3)); w.cell(r,10,f'=IF(K{r}=744,(E{r}/I{r}-1)*100,"")').number_format='0.0'
    w.conditional_formatting.add('H12:H41',FormulaRule(formula=['AND(H12<>"맞음",H12<>"입력 전")'],fill=PatternFill('solid',bgColor='F8CBAD')))
    for c,x in zip('ABCDEFGHIJK',(46,26,13,48,10,10,10,34,14,10,12)): w.column_dimensions[c].width=x
    p.column_dimensions['A'].width=9
    for c in 'BCDEFGH': p.column_dimensions[c].width=20
    for j in range(2,32): q.column_dimensions[L(j)].width=30
    p.row_dimensions[1].height=34; q.row_dimensions[1].height=62; p.freeze_panes='B2'; q.freeze_panes='B2'; w.freeze_panes='B12'; m.column_dimensions['A'].width=20
    wb.save(out)
P='/tmp/claude-0/s/676462878000/scratchpad/pv/'
if __name__=='__main__':
    build(True,P+'검산_모사기로채움.xlsx'); build(False,P+'β_계산틀_VOLTRA_30벽체.xlsx')
    hh=[st[s]['T'][:,RT[s]] for s in W]; print('743/239 비',np.round([min(h[743]/h[239] for h in hh),max(h[743]/h[239] for h in hh)],3),'600h 이후 흔들림 최대',round(max(np.ptp(h[600:]) for h in hh),3))
    print('240 h에 뛰는 크기',np.round([min(h[240]-h[239] for h in hh),max(h[240]-h[239] for h in hh),max(abs(h[239]-h[238]) for h in hh)],3))
    print('모사기 비열교부 묶음 차이',max(np.abs(st[s]['Tp']-st[[u for u in W if grp(u)==grp(s)][0]]['Tp']).max() for s in W))
