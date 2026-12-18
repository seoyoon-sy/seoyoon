import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
I=idx('14h'); TAU=22; L=72
NS=[n for n in range(30) if I[n][0]>=L]          # 앞 72 h 실제 이력이 있는 밤
def eo_with(To,n,hist):
    h0=I[n][0]; x=np.r_[hist,To[h0:I[n][-1]+1]]; return emaf(x,TAU)[L:][:len(I[n])]
rows=[]
for s in TRAIN:
    c=VD['normal'][s]; Ti,To=c['Tin'],c['Tout']; r=rep_of(c,'14h'); dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    full=emaf(To,TAU); mon=To.mean()
    def ratio(eo,n): h=I[n]; return (dTs[h]*dT[h]/(Ti[h]-eo)).mean()/dT[h].mean()
    for n in NS:
        h0=I[n][0]; true=To[h0-L:h0]
        R={'보정 없음':dTs[I[n]].mean()/dT[I[n]].mean(),
           '실제 이력(기상청)':ratio(full[I[n]],n),
           '가정: 18시 외기 그대로':ratio(eo_with(To,n,np.full(L,To[h0])),n),
           '가정: 월평균 일정':ratio(eo_with(To,n,np.full(L,mon)),n)}
        ly=[];lyo=[]
        for m in NS:
            if m==n: continue
            hm=To[I[m][0]-L:I[m][0]]
            ly.append(ratio(eo_with(To,n,hm),n)); lyo.append(ratio(eo_with(To,n,hm-hm[-1]+To[h0]),n))
        R['작년 대용(다른 날 이력)']=ly; R['작년 대용 + 18시 맞춤']=lyo
        for k,v in R.items():
            for x in np.atleast_1d(v): rows.append((s,n+1,k,x))
d=pd.DataFrame(rows,columns=['벽','밤','방법','비'])
ref=d[d.방법=='실제 이력(기상청)'].groupby('벽').비.median()
d['dev']=100*(d.비/d.벽.map(ref)-1)
o=d.groupby('방법')['dev'].agg(절대중앙=lambda x:x.abs().median(),p90=lambda x:x.abs().quantile(.9),최대=lambda x:x.abs().max())
print('밤 수',len(NS),'(밤',NS[0]+1,'~30), 학습 30벽 VOLTRA 20 ℃, τ 22 h')
print('각 밤 비율이 그 벽의 실제 이력 보정 중앙값에서 벗어난 정도 (%)'); print(o.round(1).to_string())
