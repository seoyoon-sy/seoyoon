"""VOLTRA 실내 계단 결과로 β를 구하는 과정을 수식으로 보여 주는 엑셀. 계단 조건이 맞는 24벽만 넣고 6벽은 빈칸."""
import sys; sys.argv=['x']
from vall import *
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment,Border,Side
from openpyxl.utils import get_column_letter as L
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import FormulaRule
from openpyxl.chart import ScatterChart,Reference,Series
OUT='/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/VOLTRA_계단_10_20/베타계산_VOLTRA_수식포함.xlsx'
REAL=[0,5,10,20,30,50,75,100,150,200,300,500]; FN='맑은 고딕'
F30=pd.read_pickle(G+'step/fit30_3d_10.pkl')
def grp(s):
    for g in ('0.01','0.04','0.05','0.06'):
        if s.startswith('단열재 조') and (s.startswith('단열재 조정 '+g) or s.endswith(' '+g) or s.endswith('('+g+')')): return g
    assert s.startswith('결로 방지'); return '0.032'
GR=['0.01','0.032','0.04','0.05','0.06']; GN={g:f'일반벽 단열재 {g}' for g in GR}; W=sorted(TRAIN,key=lambda s:PSI[s])
BAD={'결로 방지 단열재 4.3':'받은 파일이 1월 비난방 결과와 같음. 다시 계산 필요','단열재 조정 0.06+결로 방지 단열재 0.0001':'받은 파일이 1월 비난방 결과와 같음. 다시 계산 필요','단열재 조정 나등급(0.04)':'받은 파일이 1월 비난방 결과와 같음. 다시 계산 필요','단열재 조정 라등급(0.05)':'받은 파일이 1월 비난방 결과와 같음. 다시 계산 필요','단열재 조정 라등급(0.06)':'받은 파일이 0.06+결로 방지 0.004 벽의 1월 비난방 결과와 같음. 벽 파일과 조건을 모두 확인','단열재 조정 0.06+결로 방지 단열재 0.004':'받은 파일 없음. 계산 필요'}
DATA={}; FILE={}
for f in sorted(os.listdir(D)):
    if 'QTest2' not in f: continue
    s,_=wname(f)
    if s in BAD: continue
    a=vread744(D+f)[1]; T=a[:,7::2]; assert np.abs(T-E[s]['T']).max()<.02; DATA[s]=T[:,RT[s]]; FILE[s]=f
assert len(DATA)==24 and set(DATA)|set(BAD)==set(TRAIN)
f0=lambda **k:Font(name=FN,size=k.pop('size',10),**k); HF=PatternFill('solid',fgColor='1F4E79'); YF=PatternFill('solid',fgColor='FFF2CC'); GF=PatternFill('solid',fgColor='EAF1F8'); KF=PatternFill('solid',fgColor='E2EFDA'); ln=Side(style='thin',color='D0D0D0'); BD=Border(ln,ln,ln,ln)
C_=Alignment(wrap_text=True,vertical='center',horizontal='center'); LF=Alignment(wrap_text=True,vertical='center')
def head(ws,r,v,c0=1):
    for j,x in enumerate(v,c0): c=ws.cell(r,j,x); c.font=f0(bold=True,color='FFFFFF'); c.fill=HF; c.alignment=C_; c.border=BD
def put(ws,a,v,nf=None,font=None,fill=None,al=None):
    c=ws[a]; c.value=v; c.font=font or f0()
    if nf: c.number_format=nf
    if fill: c.fill=fill
    if al: c.alignment=al
    return c
BL=lambda:f0(color='0000FF'); GN_=lambda:f0(color='008000')
wb=Workbook(); g=wb.active; g.title='읽는법'; w=wb.create_sheet('결과'); o=wb.create_sheet('한벽_요약'); h=wb.create_sheet('한벽_시간별'); t_=wb.create_sheet('한벽_시정수'); p=wb.create_sheet('입력_공통'); q=wb.create_sheet('입력_벽체'); m=wb.create_sheet('계산_30벽')
R=lambda k:k+3   # 모든 시트에서 시간 k는 k+3행
# 입력
head(p,1,['시간 (h)','실내온도 (℃)','실외온도 (℃)']+[GN[x] for x in GR]); head(p,2,['','입력 파일 값','입력 파일 값']+[f'TRY3_Plus_2D_{x}.txt\n표면온도 (℃)' for x in GR])
head(q,1,['시간 (h)']+W); head(q,2,['']+[f'실제 {REAL[RT[s]]} mm 위치 ({RT[s]+1}번째 출력점)\n'+FILE.get(s,'아직 없음') for s in W])
for k in range(744):
    r=R(k); p.cell(r,1,k).font=f0(); q.cell(r,1,k).font=f0()
    for j,v in enumerate([10 if k<240 else 20,0]+[float(P2[x][k]) for x in GR],2): c=p.cell(r,j,v); c.font=BL(); c.number_format='0.00'
    for j,s in enumerate(W,2):
        c=q.cell(r,j,float(DATA[s][k]) if s in DATA else None); c.font=BL(); c.number_format='0.00'
        if s in BAD: c.fill=YF
# 계산_30벽
B=f0(bold=True); tc=lambda x:L(2+x); m['A1']='구역 1: 실내 이력 평균 (239~440 h). 가로는 시정수 후보 1~120 h'; m['A1'].font=B; m['A2']='후보 (h)'; m['A3']='따라가는 비율'
for x in range(1,121): m.cell(2,2+x,x); m.cell(3,2+x,f'=1-EXP(-1/{tc(x)}2)')
for i in range(202):
    k=239+i; r=5+i; m.cell(r,1,k); m.cell(r,2,f'=입력_공통!B{R(k)}')
    for x in range(1,121): m.cell(r,2+x,f'=$B{r}' if i==0 else f'={tc(x)}{r-1}+{tc(x)}$3*($B{r}-{tc(x)}{r-1})')
X0=210; m.cell(X0-1,1,'구역 2: x = (실내온도 - 실내 이력 평균) / (실내온도 - 실외온도), 241~440 h').font=B
for i in range(200):
    k=241+i; r=X0+i; m.cell(r,1,k); m.cell(r,2,f'=입력_공통!B{R(k)}-입력_공통!C{R(k)}')
    for x in range(1,121): m.cell(r,2+x,f'=($B{7+i}-{tc(x)}{7+i})/$B{r}')
XX=X0+200; m.cell(XX,1,'x 제곱의 합')
for x in range(1,121): m.cell(XX,2+x,f'=SUMSQ({tc(x)}{X0}:{tc(x)}{X0+199})')
Y0=XX+5; m.cell(Y0-3,1,'구역 3: 부푼 정도 y = 비율 / 정상상태 비율 - 1, 241~440 h. 가로는 벽체 30개').font=B; m.cell(Y0-1,1,'정상상태 비율'); a_,b_=R(600),R(743)
for j,s in enumerate(W):
    c=3+j; l=L(c); pc=L(4+GR.index(grp(s))); qc=L(2+j); m.cell(Y0-2,c,s)
    m.cell(Y0-1,c,f'=IF(결과!$K${12+j}=744,SUMPRODUCT((입력_공통!{pc}{a_}:{pc}{b_}-입력_벽체!{qc}{a_}:{qc}{b_})/(입력_공통!$B${a_}:$B${b_}-입력_공통!$C${a_}:$C${b_}))/144,0)')
    for i in range(200): k=241+i; m.cell(Y0+i,c,f'=IF({l}${Y0-1}=0,0,(입력_공통!{pc}{R(k)}-입력_벽체!{qc}{R(k)})/$B{X0+i}/{l}${Y0-1}-1)')
for i in range(200): m.cell(Y0+i,1,241+i)
Z0=Y0+205; m.cell(Z0-2,1,'구역 4: 후보마다 (x와 y 곱의 합)² / (x 제곱의 합). 가장 큰 후보가 남은 오차가 가장 작다').font=B; m.cell(Z0-1,1,'후보 (h)')
for x in range(1,121):
    m.cell(Z0+x-1,1,x)
    for j in range(30): l=L(3+j); m.cell(Z0+x-1,3+j,f'=SUMPRODUCT(${tc(x)}${X0}:${tc(x)}${X0+199},{l}${Y0}:{l}${Y0+199})^2/${tc(x)}${XX}')
B0_=Z0+122; m.cell(B0_,1,'고른 시정수 (h)').font=B; m.cell(B0_+1,1,'β').font=B
for j in range(30):
    l=L(3+j); m.cell(B0_,3+j,f'=IF({l}{Y0-1}=0,0,MATCH(MAX({l}{Z0}:{l}{Z0+119}),{l}{Z0}:{l}{Z0+119},0))'); m.cell(B0_+1,3+j,f'=IF({l}{B0_}=0,0,SUMPRODUCT(INDEX($C${X0}:${tc(120)}${X0+199},0,{l}{B0_}),{l}{Y0}:{l}{Y0+199})/INDEX($C${XX}:${tc(120)}${XX},1,{l}{B0_}))')
for row in m.iter_rows():
    for c in row:
        if c.value is not None and not c.font.b: c.font=f0(size=9); c.number_format='0.0000' if isinstance(c.value,str) and c.value.startswith('=') else 'General'
# 결과
put(w,'A1','벽체 30개의 β (VOLTRA, 실내 10 → 20 ℃)',font=f0(bold=True,size=14)); put(w,'A2','입력_벽체 시트의 노란 칸 6열을 채우면 나머지가 자동으로 계산됩니다.')
S=[('A4','대표 β (30개 중앙값)','=IF(COUNT(E12:E41)=30,MEDIAN(E12:E41),"30개가 다 차면 나옵니다")','0.000'),('A5','대표 실내 시정수 (h)','=IF(COUNT(F12:F41)=30,MEDIAN(F12:F41),"30개가 다 차면 나옵니다")','0.0'),('A6','계산된 벽체 수','=COUNT(E12:E41)','0'),('A7','임시 중앙값 β (지금 있는 벽체만)','=IF(B6=0,"",MEDIAN(E12:E41))','0.000'),('A8','모사기 30개 중앙값 β (참고)','=MEDIAN(I12:I41)','0.000')]
for a,x,y,nf in S: put(w,a,x,font=B); put(w,'B'+a[1:],y,nf,al=Alignment(horizontal='left'))
put(w,'C7','임시 값이며 논문에 쓰지 않습니다. 빠진 6개는 대부분 β가 큰 벽이라 30개가 차면 올라갑니다.',font=f0(color='C00000'))
head(w,11,['벽체','일반벽','Ψ 정답 (W/(m·K))','열교부 온도 위치 (실제, mm)','β','실내 시정수 (h)','맞춤 R²','입력 확인','모사기 β (참고)','차이 (%)','넣은 시간 수','메모'])
for j,s in enumerate(W):
    r=12+j; l=L(3+j); pc=L(4+GR.index(grp(s))); qc=L(2+j); T=f'입력_벽체!{qc}'; n0,n1=R(0),R(743)
    for c,v in enumerate((s,GN[grp(s)],round(float(PSI[s]),3),REAL[RT[s]]),1): w.cell(r,c,v)
    w.cell(r,5,f'=IF(K{r}=744,계산_30벽!{l}{B0_+1},"")').number_format='0.000'; w.cell(r,6,f'=IF(K{r}=744,계산_30벽!{l}{B0_},"")').number_format='0'
    w.cell(r,7,f'=IF(K{r}=744,1-(SUMSQ(계산_30벽!{l}{Y0}:{l}{Y0+199})-MAX(계산_30벽!{l}{Z0}:{l}{Z0+119}))/DEVSQ(계산_30벽!{l}{Y0}:{l}{Y0+199}),"")').number_format='0.000'
    w.cell(r,8,f'=IF(K{r}=0,"입력 전",IF(K{r}<744,"744개가 아님",IF({T}{R(240)}-{T}{R(239)}<0.3,"240 h에 온도가 뛰지 않음: 조건 확인",IF(ABS({T}{R(743)}/{T}{R(239)}-2)>0.1,"마지막이 239 h의 2배가 아님: 조건 확인",IF(MAX({T}{a_}:{qc}{b_})-MIN({T}{a_}:{qc}{b_})>0.05,"끝에서 흔들림: 일사 확인","맞음")))))')
    w.cell(r,9,round(float(F30.loc[s,'β']),3)); w.cell(r,10,f'=IF(K{r}=744,(E{r}/I{r}-1)*100,"")').number_format='0.0'; w.cell(r,11,f'=COUNT({T}{n0}:{qc}{n1})'); w.cell(r,12,BAD.get(s,''))
    for c in range(1,13):
        x=w.cell(r,c); x.font=f0(color='C00000') if c==12 else (BL() if c in (3,4,9) else (GN_() if c in (5,6,7,11) else f0())); x.border=BD; x.alignment=LF if c in (1,2,8,12) else Alignment(horizontal='center',vertical='center')
        if s in BAD: x.fill=YF
w.conditional_formatting.add('H12:H41',FormulaRule(formula=['AND(H12<>"맞음",H12<>"입력 전")'],fill=PatternFill('solid',bgColor='F8CBAD')))
for c,x in zip('ABCDEFGHIJKL',(44,24,13,16,10,12,10,34,12,10,11,60)): w.column_dimensions[c].width=x
w.row_dimensions[11].height=34; w.freeze_panes='B12'
# 한벽_요약
put(o,'A1','벽체 하나로 β 구하는 과정 보기',font=f0(bold=True,size=14)); put(o,'A2','노란 칸을 누르고 벽체를 고르면 아래 값, 그래프, 한벽_시간별, 한벽_시정수 시트가 모두 바뀝니다.')
put(o,'A4','벽체 고르기',font=B); put(o,'B4','단열재 조정 0.01+결로 방지 단열재 5',font=f0(bold=True,color='0000FF'),fill=YF); o.merge_cells('B4:C4'); dv=DataValidation(type='list',formula1='=결과!$A$12:$A$41',allow_blank=False); o.add_data_validation(dv); dv.add('B4')
al=Alignment(horizontal='left',vertical='center')
put(o,'A5','목록에서 몇 번째'); put(o,'B5','=MATCH(B4,결과!A12:A41,0)','0',al=al); put(o,'A6','일반벽 종류'); put(o,'B6','=INDEX(결과!B12:B41,B5)',al=al,font=GN_()); put(o,'A7','Ψ 정답 (W/(m·K))'); put(o,'B7','=INDEX(결과!C12:C41,B5)','0.000',al=al,font=GN_()); put(o,'A8','자료 확인'); put(o,'B8','=INDEX(결과!H12:H41,B5)',al=al,font=GN_())
ok='$B$5'; head(o,10,['단계','값','식','뜻'])
r0,r1=R(241),R(440); H=lambda c:f'한벽_시간별!{c}{r0}:{c}{r1}'; Q='INDEX(결과!K12:K41,B5)=744'
ST=[('1. 정상상태 비율',f'=IF({Q},AVERAGE(한벽_시간별!H{R(600)}:H{R(743)}),"자료 없음")','0.0000','(일반벽 - 열교부) ÷ (실내 - 실외)의 600~743 h 평균','온도가 완전히 안정됐을 때의 비율. 부푼 정도를 재는 기준'),
('2. 실내 시정수 τ (h)',f'=IF({Q},한벽_시정수!H4,"자료 없음")','0','1~120 h를 하나씩 넣어 남은 오차가 가장 작은 값','벽이 실내온도 변화를 따라가는 데 걸리는 시간'),
('3. 한 시간에 따라가는 비율',f'=IF({Q},1-EXP(-1/B12),"자료 없음")','0.0000','1 - EXP(-1 ÷ τ)','실내 이력 평균을 만들 때 새 온도를 섞는 비율'),
('4. x와 y를 곱한 합',f'=IF({Q},SUMPRODUCT({H("K")},{H("I")}),"자료 없음")','0.0000','SUMPRODUCT(x, y), 241~440 h','x: 실내가 갑자기 오른 정도, y: 표면온도차가 부푼 정도'),
('5. x를 제곱한 합',f'=IF({Q},SUMSQ({H("K")}),"자료 없음")','0.0000','SUMSQ(x), 241~440 h',''),
('6. β',f'=IF({Q},B14/B15,"자료 없음")','0.000','4번 ÷ 5번 (원점을 지나는 직선 y = β × x의 기울기)','실내가 갑자기 오른 만큼 표면온도차가 얼마나 부푸는지'),
('7. 맞춤 R²',f'=IF({Q},1-SUMXMY2({H("I")},{H("L")})/DEVSQ({H("I")}),"자료 없음")','0.000','1 - (y와 β × x의 차이 제곱합) ÷ (y의 퍼짐)','1에 가까울수록 β 하나로 잘 설명됨'),
('8. 맞춤 RMSE',f'=IF({Q},SQRT(SUMXMY2({H("I")},{H("L")})/200),"자료 없음")','0.0000','차이를 제곱해 평균한 뒤 제곱근','y의 평균적인 어긋남 (단위 없음)'),
('9. 결과 시트 β와의 차이',f'=IF({Q},B16-INDEX(결과!E12:E41,B5),"자료 없음")','0.000000','6번 - 결과 시트의 β','0이면 두 계산이 같다는 뜻')]
for i,(x,y,nf,z,v) in enumerate(ST):
    r=11+i
    for c,u in enumerate((x,y,z,v),1): k=o.cell(r,c,u); k.font=B if i==5 or c==1 else f0(); k.border=BD; k.alignment=LF if c!=2 else C_; k.fill=KF if i==5 else PatternFill()
    o.cell(r,2).number_format=nf
for c,x in zip('ABCD',(28,20,52,58)): o.column_dimensions[c].width=x
# 한벽_시간별
hd=[('시간 (h)','k'),('실내온도 (℃)','입력_공통'),('실외온도 (℃)','입력_공통'),('일반벽 표면온도 (℃)','입력_공통'),('열교부 표면온도 (℃)','입력_벽체'),('실내외 온도차 ΔT','B - C'),('표면온도차 ΔTs','D - E'),('비율','G ÷ F'),('부푼 정도 y','H ÷ 정상상태 비율 - 1'),('실내 이력 평균','바로 위 값 + 따라가는 비율 × (B - 바로 위 값)'),('실내가 갑자기 오른 정도 x','(B - J) ÷ F'),('β로 설명한 부푼 정도','β × K'),('남은 차이','I - L'),('β로 보정한 표면온도차','G ÷ (1 + β × K)'),('정상상태 표면온도차','정상상태 비율 × F')]
head(h,1,[x for x,_ in hd]); head(h,2,['식 →']+[y for _,y in hd[1:]])
gc='MATCH(한벽_요약!$B$6,입력_공통!$D$1:$H$1,0)'; Z='한벽_요약!$B$'
for k in range(744):
    r=R(k); V=[k,f'=입력_공통!B{r}',f'=입력_공통!C{r}',f'=INDEX(입력_공통!$D{r}:$H{r},{gc})',f'=IF(INDEX(입력_벽체!$B{r}:$AE{r},{Z}5)="","",INDEX(입력_벽체!$B{r}:$AE{r},{Z}5))',f'=B{r}-C{r}',f'=IF(E{r}="","",D{r}-E{r})',f'=IF(G{r}="","",G{r}/F{r})',f'=IF(OR(H{r}="",ISTEXT({Z}11)),"",H{r}/{Z}11-1)',f'=B{r}' if k==0 else f'=IF(ISTEXT({Z}13),B{r},J{r-1}+{Z}13*(B{r}-J{r-1}))',f'=(B{r}-J{r})/F{r}',f'=IF(ISTEXT({Z}16),"",{Z}16*K{r})',f'=IF(OR(I{r}="",L{r}=""),"",I{r}-L{r})',f'=IF(OR(G{r}="",ISTEXT({Z}16)),"",G{r}/(1+{Z}16*K{r}))',f'=IF(ISTEXT({Z}11),"",{Z}11*F{r})']
    for c,v in enumerate(V,1): x=h.cell(r,c,v); x.font=GN_() if c in (2,3,4,5) else f0(); x.number_format='0' if c==1 else ('0.00' if c<8 or c in (14,15) else ('0.00' if c==10 else '0.0000'))
    if 241<=k<=440:
        for c in (9,11,12,13): h.cell(r,c).fill=KF
    if k>=600: h.cell(r,8).fill=GF
for c in range(1,16): h.column_dimensions[L(c)].width=15
h.row_dimensions[1].height=34; h.row_dimensions[2].height=62; h.freeze_panes='B3'
# 한벽_시정수
put(t_,'A1','시정수 찾기: 후보를 하나씩 넣어 남은 오차가 가장 작은 것을 고름',font=f0(bold=True,size=12)); head(t_,3,['후보 τ (h)','x와 y 곱의 합','x 제곱의 합','그때의 β','남은 오차 제곱합'])
for x in range(1,121):
    r=3+x; t_.cell(r,1,x); t_.cell(r,2,f'=IF({Z}8="입력 전","",SUMPRODUCT(INDEX(계산_30벽!$C${X0}:${tc(120)}${X0+199},0,A{r}),한벽_시간별!$I${r0}:$I${r1}))'); t_.cell(r,3,f'=INDEX(계산_30벽!$C${XX}:${tc(120)}${XX},1,A{r})'); t_.cell(r,4,f'=IF(B{r}="","",B{r}/C{r})'); t_.cell(r,5,f'=IF(B{r}="","",SUMSQ(한벽_시간별!$I${r0}:$I${r1})-B{r}^2/C{r})')
    for c in range(1,6): t_.cell(r,c).font=f0(); t_.cell(r,c).number_format='0' if c==1 else '0.0000'
put(t_,'G3','남은 오차가 가장 작은 값',font=B); put(t_,'H3',f'=IF({Z}8="입력 전","",MIN(E4:E123))','0.0000'); put(t_,'G4','그때의 시정수 τ (h)',font=B); put(t_,'H4','=IF(H3="",0,INDEX(A4:A123,MATCH(H3,E4:E123,0)))','0',font=B,fill=KF)
t_.conditional_formatting.add('A4:E123',FormulaRule(formula=['$A4=$H$4'],fill=PatternFill('solid',bgColor='E2EFDA')))
for c,x in zip('ABCDEFGH',(12,16,14,12,18,4,26,12)): t_.column_dimensions[c].width=x
t_.freeze_panes='A4'
# 그래프
def chart(ws,xs,ys,title,xt,yt,x0,x1,anchor,w_=17,h_=9,xmaj=24,y0=None,y1=None):
    c=ScatterChart(); c.style=2; c.title=title; c.x_axis.title=xt; c.y_axis.title=yt; c.width=w_; c.height=h_; c.roundedCorners=False; c.x_axis.delete=False; c.y_axis.delete=False; c.x_axis.scaling.min=x0; c.x_axis.scaling.max=x1; c.x_axis.majorUnit=xmaj; c.x_axis.number_format='0'; c.y_axis.number_format='0.0'; c.x_axis.majorGridlines=None; c.x_axis.tickLblPos='low'
    if y0 is not None: c.y_axis.scaling.min=y0
    for ref,name,col,dash in ys:
        s=Series(ref,xs,title=name); s.marker.symbol='none'; s.smooth=False; s.graphicalProperties.line.solidFill=col; s.graphicalProperties.line.width=22000
        if dash: s.graphicalProperties.line.dashStyle='dash'
        c.series.append(s)
    from openpyxl.chart.layout import Layout
    for x in (c.title,c.x_axis.title,c.y_axis.title): x.overlay=False
    if len(ys)>1: c.legend.position='b'; c.legend.overlay=False
    else: c.legend=None
    ws.add_chart(c,anchor)
ref=lambda ws,c,a,b:Reference(ws,min_col=c,min_row=a,max_row=b)
chart(o,ref(h,1,R(240),R(440)),[(ref(h,9,R(240),R(440)),'VOLTRA에서 부푼 정도 y','2878BD',0),(ref(h,12,R(240),R(440)),'β로 설명한 값','D27C32',0)],'부푼 정도: VOLTRA와 β로 설명한 값','시간 (h), 240 h에 실내온도 상승','부푼 정도 (비율)',240,440,'A21',xmaj=40)
chart(o,ref(h,1,R(216),R(440)),[(ref(h,7,R(216),R(440)),'VOLTRA 표면온도차','2878BD',0),(ref(h,14,R(216),R(440)),'β로 보정한 표면온도차','D27C32',0),(ref(h,15,R(216),R(440)),'정상상태 표면온도차','666666',1)],'표면온도차: 보정 전과 후','시간 (h), 240 h에 실내온도 상승','표면온도차 (℃)',216,440,'D21',xmaj=24)
chart(t_,ref(t_,1,4,123),[(ref(t_,5,4,123),'남은 오차','2878BD',0)],'시정수 후보별 남은 오차','시정수 후보 (h)','남은 오차 제곱합',0,120,'G7',w_=16,h_=9,xmaj=20)
# 읽는법
put(g,'A1','β 계산 엑셀 읽는 법',font=f0(bold=True,size=14)); L_=[('무엇인가','실내온도를 10 ℃에서 20 ℃로 한 번에 올린 VOLTRA 결과(외기 0 ℃, 일사 없음)로 벽체마다 β를 구합니다. 모든 결과 칸은 수식이라 칸을 누르면 계산 과정이 보입니다.'),('먼저 볼 곳','한벽_요약 시트. 노란 칸에서 벽체를 고르면 1~9단계 값, 식, 뜻과 그래프가 나옵니다.'),('시간마다 보기','한벽_시간별 시트. 둘째 줄에 칸마다 쓰는 식을 말로 적었습니다. 시간 240 h(실내온도가 오르는 때)는 243번째 줄입니다. 초록 칸(241~440 h)으로 β를 구하고, 파란 칸(600~743 h)으로 정상상태 비율을 구합니다.'),('시정수 찾기','한벽_시정수 시트. 1~120 h를 하나씩 넣어 남은 오차가 가장 작은 값을 고릅니다.'),('벽체 30개 결과','결과 시트. 대표 β는 30개가 모두 차면 중앙값으로 나옵니다. 지금은 24개입니다.'),('남은 일','노란색 벽체 6개를 계산해 입력_벽체 시트의 노란 열에 744개 값(0~743 h)을 붙여 넣으면 됩니다. 둘째 줄에 적힌 위치의 열교부 표면온도를 넣으세요.'),('β의 식','y = β × x.  y = (그 시간의 비율 ÷ 정상상태 비율) - 1,  x = (실내온도 - 실내 이력 평균) ÷ (실내온도 - 실외온도)'),('실제로 쓸 때','보정한 표면온도차 = 표면온도차 ÷ (1 + β × x). 외기가 일정할 때의 식이고, 실제 날씨에서는 여기에 외기 이력 보정이 함께 들어갑니다.'),('자료 출처','표면온도: 받은 VOLTRA 보고서 파일(입력_벽체, 입력_공통 둘째 줄에 파일 이름). 실내, 실외온도: 계단 입력 파일 값. 모사기 β: 앞서 3D 모사기로 구한 값(참고용).'),('쓰지 않은 값','보고서의 마지막 줄(744 h)은 입력 조건이 끝난 뒤라 값이 깨진 파일이 있어 모든 파일에서 뺐습니다.'),('파일 이름','0.32+0.0001, 0.32+0.002 파일은 내용이 0.032 벽과 같아서 0.032(결로 방지 단열재 0.0001, 0.002)로 넣었습니다.'),('글자색과 칸 색','파란 글자는 넣은 값, 검은 글자는 수식, 초록 글자는 다른 시트에서 가져온 값, 노란 칸은 고르거나 채울 칸입니다.')]
for i,(a,b) in enumerate(L_): put(g,f'A{3+i}',a,font=B,al=Alignment(vertical='top')); put(g,f'B{3+i}',b,al=Alignment(wrap_text=True,vertical='top')); g.row_dimensions[3+i].height=34
g.column_dimensions['A'].width=18; g.column_dimensions['B'].width=110
p.column_dimensions['A'].width=9; q.column_dimensions['A'].width=9
for c in range(2,9): p.column_dimensions[L(c)].width=24
for c in range(2,32): q.column_dimensions[L(c)].width=30
for x in (p,q): x.row_dimensions[1].height=34; x.row_dimensions[2].height=48; x.freeze_panes='B3'
m.column_dimensions['A'].width=18
for x in (g,o,w): x.sheet_view.showGridLines=False
wb.save(OUT); print(OUT)
