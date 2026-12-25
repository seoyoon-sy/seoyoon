"""보정계수 방법론 그림의 간단 버전(3단계). 값은 자세한 버전(fig_coef.py)과 같은 coef_vals.pkl."""
from fig_style import *; from fig_coef import V,J,S; from matplotlib.lines import Line2D; import sys
LAB=False   # True면 식의 분자와 분모 뜻을 적는다(fig_coef_simple2.py)
def build(obj=False):
    W,H=190.,163.; C=Canvas(W,H,obj); T=C.T; w=V['step'][V['s']]; s=V['s']; ta=V['tau']; b=V['beta']
    XL,XR,PW=4,96.6,89.4; CL,CR=XL+PW/2,XR+PW/2; E1=117.6
    C.frame(1.1,E1); C.panel(XL,4,PW,E1-6.9); C.panel(XR,4,PW,E1-6.9)
    T(CL,8.4,'Outdoor air temperature history',10,BL,w='bold'); T(CR,8.4,'Indoor air temperature rise',10,RD,w='bold')
    C.bar(12.4,'Step 1. Delayed response of the thermal bridge'); C.bar(58.6,'Step 2. Coefficients from 30 walls')
    # 1단계
    T(CL,22.8,r'Same outdoor air temperature (−5.8 °C), different $\Delta T_\mathrm{s}$'); T(CR,22.8,r'Indoor air from 10 to 20 °C: $\Delta T_\mathrm{s}$ is larger for a while')
    IW,YI=27.,25.4; a1=C.field(10.6,YI,IW,J,171,V['pair'][171]['dTs'],'After mild days'); C.field(59.8,YI,IW,J,522,V['pair'][522]['dTs'],'After cold days'); C.field(103.2,YI,IW,S,249,w['q'][249],'10 h after the rise'); C.field(152.4,YI,IW,S,335,w['q'][335],'96 h after the rise')
    a1.text(1100,952,'Exterior',ha='center',va='center',fontsize=7.4,family=SE,color='#5A5A5A'); a1.text(1388,1640,'Interior',ha='center',va='center',fontsize=7.4,family=SE,color='#5A5A5A')
    g='Legend of fields'; xg,yg=40.2,YI+5.2
    for i,(k,t) in enumerate((('s','Plain wall'),('o','Thermal'),('-','15 °C line'))):
        y=yg+(0,4.8,12.4)[i]
        if k=='-': C.bg.plot([xg-1.4,xg+1.6],[y,y],color='#111111',lw=1.3,gid=g)
        else: C.bg.plot(xg+.1,y,k,ms=3.8 if k=='o' else 3.5,mfc='white',mec='#111111',mew=.8,gid=g)
        T(xg+2.8,y,t,7.8,ha='left',g=g)
    T(xg+2.8,yg+8.1,'bridge',7.8,ha='left',g=g); C.cbar(139.4,YI+5.2,2.0,IW-9.4)
    # 2단계
    YC,HC=72.6,25.; T(CL,69.2,r'$\tau_\mathrm{o}$: smallest variation of the 30 nights'); T(CR,69.2,r'$\beta$: slope after the rise')
    h=lambda c,lw,**k: Line2D([],[],color=c,lw=lw,**k)
    a=C.A(21.,YC,66.,HC,'Outdoor time constant'); x=np.array(ta['TS']); [a.plot(x,y,color='#C4C4C4',lw=.5,zorder=2) for q,y in ta['C'].items() if q!=s]; a.plot(x,ta['C'][s],color=BL,lw=1.8,zorder=5); a.axvline(22,color=GN,lw=1.5,zorder=4)
    a.set(xlim=(0,121),ylim=(0,17.5),xticks=range(0,121,20),yticks=(0,5,10,15)); C.style(a,10,2.5); a.tick_params(labelsize=7.6); C.lab(a,r'Candidate $\tau_\mathrm{o}$ (h)','Variation (%)'); a.text(24.6,15.0,'22 h',ha='left',va='center',fontsize=8.6,fontweight='bold',color=GN)
    C.leg(a,[h(BL,1.8),h('#BDBDBD',.9)],['Example wall','Other 29 walls'],loc='lower right',bbox_to_anchor=(.985,.035),ncol=2,borderpad=.35,handlelength=1.6,handletextpad=.5,columnspacing=1.1)
    a=C.A(114.,YC,66.,HC,'Fit of beta'); k=slice(241,441); X=np.array([0,.5]); lo,hi=np.percentile([v['b'] for v in V['step'].values()],[25,75]); print('가운데 절반',round(lo,3),round(hi,3)); a.fill_between(X,X*lo,X*hi,color='#CFE0D2',lw=0,zorder=2); a.plot(X,X*b,color=GN,lw=1.8,zorder=4); a.plot(w['x'][k],w['y'][k],'o',ms=2.8,mfc=SR,mec=RD,mew=.4,zorder=5)
    a.set(xlim=(0,.5),ylim=(-.02,.7),xticks=(0,.1,.2,.3,.4,.5),yticks=(0,.2,.4,.6)); a.set_xticklabels(['0','0.1','0.2','0.3','0.4','0.5']); a.set_yticklabels(['0','0.2','0.4','0.6']); C.style(a,.05,.1); a.tick_params(labelsize=7.6); C.lab(a,r'$(T_\mathrm{i}-T_\mathrm{i,avg})\,/\,\Delta T$ (–)',r'Increase of $\Delta T_\mathrm{s}/\Delta T$ (–)',fs=7.8)
    C.leg(a,[h('w',0,marker='o',ms=3,mfc=SR,mec=RD,mew=.4),h(GN,1.8),Rectangle((0,0),1,1,fc='#CFE0D2',ec='none')],['Example wall',r'Median, $\beta$ = 0.839','Middle half of 30 walls'],loc='upper left',bbox_to_anchor=(.015,.97),borderpad=.35,handlelength=1.6,handletextpad=.5,labelspacing=.3)
    C.result(CL,106.4,((r'$\tau_\mathrm{o}$ = 22 h',GN),('   (median of 30 walls)','#444444')),g='Result left'); C.result(CR,106.4,((r'$\tau_\mathrm{i}$ = 22 h,   $\beta$ = 0.839',GN),('   (median of 30 walls)','#444444')),w=72,g='Result right')
    C.chevron(CL,119.8); C.chevron(CR,119.8)
    # 3단계
    Y3=127.4; C.frame(Y3,H-1.1,True); C.bar(Y3+3,r'Step 3. Correction of $\mathbf{\Delta}\mathbfit{T}_\mathbf{s}$')
    ye=Y3+22.6; g='Equation'; x=C.seq(8.5,ye,((r'$\Delta T_\mathrm{s,corr}$',DK),(' = ',DK),(r'$\Delta T_\mathrm{s}$',DK),(' × ',DK)),12,g=g,al='right')
    x1=C.seq(x+1,ye+4.0,((r'$(T_\mathrm{i}-T_\mathrm{o,avg})$',BL),(' + ',DK),(r'$\beta\,(T_\mathrm{i}-T_\mathrm{i,avg})$',RD)),12,g=g,al='center'); T((x+x1+1)/2,ye-3.0,r'$T_\mathrm{i}-T_\mathrm{o}$',12,va='baseline',g=g); C.bg.plot([x,x1+1],[ye-1.15,ye-1.15],color=DK,lw=.9,gid=g); print('식 오른쪽 끝',round(x1+1,1))
    if LAB: T((x+x1+1)/2,Y3+13.6,'Present temperature difference',7.8,'#5A5A5A',g='Meaning of numerator'); T((x+x1+1)/2,Y3+31.2,'Effective temperature difference including the past',7.8,'#5A5A5A',g='Meaning of denominator')
    for yy,c1,c2,t1,t2,g in ((Y3+11.6,BL,'#E9EFF8','Outdoor term: every night',r'$T_\mathrm{o,avg}$: average of the past outdoor temperature','Rule outdoor'),(Y3+22.2,RD,'#FBEDEA',r'Indoor term: nights when $T_\mathrm{i}$ rises by 2 °C or more',r'$T_\mathrm{i,avg}$: average of the past indoor temperature','Rule indoor')): C.box(105.5,yy,77.5,9.4,fc=c2,ec=c1,lw=.7,g=g); T(108.2,yy+2.95,t1,8.4,DK,ha='left',g=g); T(108.2,yy+6.75,t2,7.8,'#5A5A5A',ha='left',g=g)
    return C.fig,C.REG,C.SEQ
if __name__=='__main__':
    out=sys.argv[1]; d=int(sys.argv[2]); fig,_,_=build(); fig.savefig(out+'.png',dpi=d)
    if d>=600: fig.savefig(out+'.pdf',dpi=600)
