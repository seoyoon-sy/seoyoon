from vall import *
DN='/tmp/claude-0/s/676462878000/scratchpad/beta_new/'; a=vread744(DN+'TRY3_Plus_QTest2_0.06+0.004.txt')[1]; T=a[:,7::2]; s='단열재 조정 0.06+결로 방지 단열재 0.004'
print('깊이별 743 h: 받은',T[743]); 
for x in (s,'단열재 조정 0.06+결로 방지 단열재 0.0001','결로 방지 단열재 0.002','결로 방지 단열재 0.005','단열재 조정 라등급(0.06)'): print(x[-22:],E[x]['T'][743].round(2),'240 h',E[x]['T'][240].round(2)[:6])
print('240 h 받은',T[240][:6]); d=T-E[s]['T']; print('차이 최대',np.abs(d).max(0).round(2),'743 h 차이',d[743].round(2),'235',d[235].round(2)); print('열류 열(743 h)',a[743,1:7])
for f,D_ in (('0.06+0.0001',DN),('RA_0.06',DN)): print(f,vread744(D_+'TRY3_Plus_QTest2_'+f+'.txt')[1][743,1:7])
