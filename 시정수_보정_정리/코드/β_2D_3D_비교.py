import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
a=pd.read_pickle(O+'fit30.pkl'); b=pd.read_pickle(O+'fit30_3d.pkl')
T=pd.DataFrame({'Ψ':[PSI[s] for s in a.index],'β 2D':a['β'],'β 3D':b.loc[a.index,'β'],'τ_i 2D':a['τ_i'],'τ_i 3D':b.loc[a.index,'τ_i'],'R2 2D':a['맞춤 R2'],'R2 3D':b.loc[a.index,'맞춤 R2']}).sort_values('Ψ')
print(T.round(3).to_string())
print('중앙값 β 2D',a['β'].median().round(3),'3D',b['β'].median().round(3),' τ_i 2D',a['τ_i'].median(),'3D',b['τ_i'].median())
g=T['Ψ']>=0.5
print('Ψ≥0.5 그룹(',g.sum(),') β3D 범위',T.loc[g,'β 3D'].min().round(3),T.loc[g,'β 3D'].max().round(3),'R2 3D 범위',T.loc[g,'R2 3D'].min().round(3),T.loc[g,'R2 3D'].max().round(3))
s=pd.read_pickle(O+'step30_3d.pkl'); s2=pd.read_pickle(O+'step30.pkl')
d=[np.abs(s[k]['T']-s2[k]['T']).max() for k in s2]; print('3D-2D 표면온도 최대차 범위',np.round(min(d),3),np.round(max(d),3))
T.to_pickle(O+'cmp23.pkl')
