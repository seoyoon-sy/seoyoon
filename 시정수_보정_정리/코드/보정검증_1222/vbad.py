from vall import *
print({k:(len(v),type(list(v)[0]),list(v)[:2]) for k,v in VD.items()})
for l,p in P2.items():
    ss=[s for s in TRAIN if (('조정 '+l in s) or ('('+l+')' in s) or (l=='0.032' and s.startswith('결로')) or (l=='0.01' and '0.01' in s))]; d=np.abs(E[ss[0]]['Tp']-p); print('2D',l,ss[0],'최대',d.max().round(3),'h',int(d.argmax()),'중앙',np.median(d).round(4),'240~241 제외 최대',np.delete(d,[240,241]).max().round(3))
for f in ('0.032+4.3','0.06+0.0001','NA_0.04','RA_0.05','RA_0.06'):
    c,a=vread744(D+f'TRY3_Plus_QTest2_{f}.txt'); T=a[:,7::2]; s,l=wname('TRY3_Plus_QTest2_'+f+'.txt'); r=[]
    for nm,S in (('1월 난방',VD['normal']),('1월 비난방',VD['nh'])):
        for x in TRAIN:
            if x in S: r.append((np.abs(T[1:]-S[x]['T'][1:]).max().round(3),np.sqrt(((T-S[x]['T'])**2).mean()).round(3),nm,x))
    F=pd.read_pickle(O+'emu3d_feb.pkl'); r.sort(); print(f,'|',s,'| 0 h',T[0,0],'239',T[239,0],'240',T[240,0],'743',T[743,0],'| 가장 가까운',r[:2])
R=pd.read_pickle(O+'vall.pkl'); g=R[R['가장 가까운 벽 일치']]; print(len(g),'24벽 중앙값 VOL',g['β VOL'].median(),'모사',g['β 모사'].median(),'τ',g['τ VOL'].median())
print('30벽 모사기 중앙값',np.median([fitb(E[s],RT[s])[1] for s in TRAIN]), {s:tuple(np.round(fitb(E[s],RT[s]),3)) for s in TRAIN if s not in set(g['벽'])})
