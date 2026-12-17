"""현장 계산 엑셀 틀. 예시 데이터: VOLTRA 비난방 시나리오, 벽 Ψ 0.748(결로방지재 λ 7.4)."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *; from tauwall import pick
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
W='단열재 조정 0.01+결로 방지 단열재 7.4'; r=rep_of(VD['normal'][W],'14h'); tau=pick(VD['normal'][W],'14h')
n=VD['nh'][W]; N=240
wb=Workbook(); s=wb.active; s.title='설정'
Y=PatternFill('solid',fgColor='FFF2CC'); B=Font(bold=True)
rows=[('항목','값','설명'),
('τ_o (h)',tau,'바깥 시정수: 그 벽 설계 2D 시뮬레이션(실내 20 ℃, 30일)에서 정한 값'),
('τ_i (h)',23,'실내 시정수: 학습 30벽 계단 실험 중앙값 (고정)'),
('β',0.846,'실내 튐 세기: 학습 30벽 계단 실험 중앙값 (고정)'),
('a_o','=1-EXP(-1/B2)','바깥 이동평균이 매시간 따라가는 비율'),
('a_i','=1-EXP(-1/B3)','실내 이동평균이 매시간 따라가는 비율'),
('',None,''),
('노란 칸만 바꾸면 됩니다. 시간별 시트에는 Ti, To, Tp, Tb (1시간 간격)를 붙여 넣습니다.',None,''),
('측정 시작 3일 전부터의 바깥온도(기상청 등)와 실내온도가 있으면 이동평균이 정확해집니다.',None,''),
('예시 데이터: VOLTRA 비난방 시나리오, 벽 Ψ 0.748 W/(m·K) (결로방지재 λ 7.4). 0시 = 1일 00:00.',None,'')]
for i,row in enumerate(rows,1):
    for j,v in enumerate(row,1):
        if v is not None: s.cell(i,j,v)
for j in range(1,4): s.cell(1,j).font=B
for i in (2,3,4): s.cell(i,2).fill=Y
s.column_dimensions['A'].width=14; s.column_dimensions['B'].width=10; s.column_dimensions['C'].width=70
h=wb.create_sheet('시간별')
head=['시간 (h)','시각','Ti 실내','To 바깥','Tp 일반 벽 표면','Tb 열교 표면','To_eff 바깥 이동평균','Ti_eff 실내 이동평균','ΔT = Ti-To','ΔTs = Tp-Tb','바깥 몫 Ti-To_eff','실내 몫 β(Ti-Ti_eff)','분모 D','보정 ΔTs = ΔTs×ΔT/D','밤 번호']
for j,v in enumerate(head,1): c=h.cell(1,j,v); c.font=B; c.alignment=Alignment(wrap_text=True)
for k in range(N):
    i=k+2; h.cell(i,1,k); h.cell(i,2,f'=MOD(A{i},24)')
    for j,arr in zip((3,4,5,6),(n['Tin'],n['Tout'],n['Tp'],n['T'][:,r])): h.cell(i,j,round(float(arr[k]),4)).fill=Y
    if k==0: h.cell(i,7,f'=D{i}'); h.cell(i,8,f'=C{i}')
    else: h.cell(i,7,f'=G{i-1}+설정!$B$5*(D{i}-G{i-1})'); h.cell(i,8,f'=H{i-1}+설정!$B$6*(C{i}-H{i-1})')
    h.cell(i,9,f'=C{i}-D{i}'); h.cell(i,10,f'=E{i}-F{i}'); h.cell(i,11,f'=C{i}-G{i}'); h.cell(i,12,f'=설정!$B$4*(C{i}-H{i})')
    h.cell(i,13,f'=K{i}+L{i}'); h.cell(i,14,f'=J{i}*I{i}/M{i}')
    h.cell(i,15,f'=IF(B{i}>=18,INT(A{i}/24)+1,IF(AND(B{i}<=7,INT(A{i}/24)>=1),INT(A{i}/24),""))')
for j,wd in enumerate([8,6,8,8,10,10,12,12,10,10,12,13,9,13,8],1): h.column_dimensions[chr(64+j)].width=wd
m=wb.create_sheet('야간평균')
mh=['밤 번호','ΔT 야간 평균 (입력 1)','보정 ΔTs 야간 평균 (입력 2)','보정 없는 ΔTs 야간 평균 (참고)','시간 수 (14이어야 함)']
for j,v in enumerate(mh,1): c=m.cell(1,j,v); c.font=B; c.alignment=Alignment(wrap_text=True)
R=f'시간별!$O$2:$O${N+1}'
for k in range(1,10):
    i=k+1; m.cell(i,1,k)
    m.cell(i,2,f'=AVERAGEIF({R},A{i},시간별!$I$2:$I${N+1})'); m.cell(i,3,f'=AVERAGEIF({R},A{i},시간별!$N$2:$N${N+1})')
    m.cell(i,4,f'=AVERAGEIF({R},A{i},시간별!$J$2:$J${N+1})'); m.cell(i,5,f'=COUNTIF({R},A{i})')
m.cell(12,1,'입력 1, 2를 학습된 모델(VOLTRA 20 ℃ 30벽, 벽별 τ, 야간 14 h)에 넣으면 그 밤의 Ψ 예측이 나옵니다. 여러 밤의 예측을 평균합니다.')
for j,wd in enumerate([8,16,18,20,12],1): m.column_dimensions[chr(64+j)].width=wd
O='/home/user/seoyoon/시정수_보정_정리/현장계산_틀_실내튐보정.xlsx'; wb.save(O); print(O)
# 파이썬 기준값
from tauwall import emaf
I=idx('14h'); dT=n['Tin']-n['Tout']; dTs=n['Tp']-n['T'][:,r]
D=n['Tin']-emaf(n['Tout'],tau)+0.846*(n['Tin']-emaf(n['Tin'],23))
print(np.round(np.c_[dT[I].mean(1),(dTs*dT/D)[I].mean(1)][1:9],4))
