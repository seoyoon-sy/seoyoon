"""보정계수 방법론 그림 1장(τo 22 h, τi 22 h, β 0.839를 구하고 쓰는 과정).
값은 coef_vals.pkl, 온도장은 coef_field_*.pkl. 회색 단계 상자, 점선 구역, 식 아래 작은 그래프 같은 양식은 김선인 외(2025)와 박영준 외(2025) 그림을 참고해 새로 그렸다.
build(obj=False)는 그림(PNG, PDF)용, build(obj=True)는 객체 파일(PPTX, SVG)용. REG에는 파워포인트 기본 도형으로 바꿀 정보가 들어간다(fig2obj.py가 읽는다)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np, pandas as pd, glob, sys
from matplotlib import font_manager as fm
from matplotlib.path import Path; from matplotlib.patches import PathPatch, Rectangle, FancyBboxPatch, Polygon
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap as LC, to_hex; from matplotlib.ticker import MultipleLocator
for f in glob.glob('/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf'): fm.fontManager.addfont(f)
O='/tmp/claude-0/s/676462878000/scratchpad/g/bchk/'; V=pd.read_pickle(O+'coef_vals.pkl'); J=pd.read_pickle(O+'coef_field_jan.pkl'); S=pd.read_pickle(O+'coef_field_step.pkl'); s=V['s']
SE,SA='TeX Gyre Pagella','Liberation Sans'
plt.rcParams.update({'font.family':SA,'font.size':7,'mathtext.fontset':'custom','mathtext.rm':SE,'mathtext.it':SE+':italic','mathtext.bf':SE+':bold','mathtext.bfit':SE+':italic:bold','axes.linewidth':.6,'xtick.direction':'in','ytick.direction':'in','xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.minor.size':1.3,'ytick.minor.size':1.3,'xtick.major.width':.5,'ytick.major.width':.5,'xtick.minor.width':.4,'ytick.minor.width':.4,'xtick.major.pad':2,'ytick.major.pad':2,'pdf.fonttype':42})
BL,RD,GN,GY,DK,GD='#1F4E8C','#B02418','#2F6B3A','#7F7F7F','#262626','#D9A300'; SB,SR='#8FA9D3','#E2A197'; EDGE,BAR,FR='#A6A6A6','#F2F2F2','#E1E1E1'
CM=LC.from_list('m',['#1F4E8C','#7E9BCB','#DCE4EF','#F6EDE6','#E9B7AB','#CF6A5B','#A51E17'])
PT=Path([(0,1000),(2200,1000),(2200,1480),(1200,1480),(1200,1650),(1190,1650),(1190,2381),(1010,2381),(1010,1650),(1000,1650),(1000,1480),(0,1480),(0,1000)])
W,H=190.,218.; mm=1/25.4
def fill(F):
    F=F.copy()
    while np.isnan(F).any():
        for ax in (0,1):
            for sh in (1,-1):
                G=np.roll(F,sh,ax)
                if ax==0: G[0 if sh==1 else -1,:]=np.nan
                else: G[:,0 if sh==1 else -1]=np.nan
                m=np.isnan(F)&~np.isnan(G); F[m]=G[m]
    return F
def build(obj=False):
    REG={}; SEQ={}; cnt=[0]
    def gid(p): cnt[0]+=1; return f'{p}#{cnt[0]}'
    fig=plt.figure(figsize=(W*mm,H*mm)); bg=fig.add_axes([0,0,1,1]); bg.set(xlim=(0,W),ylim=(H,0)); bg.axis('off'); bg.set_gid('bg'); R=fig.canvas.get_renderer()
    def A(x,y,w,h,name,**k): a=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H],**k); a.set_gid('grp:'+name); [sp.set_gid('spine') for sp in a.spines.values()]; return a
    def T(x,y,t,fs=8,c=DK,f=SE,ha='center',va='center',w='normal',g=None,**k): z=bg.text(x,y,t,fontsize=fs,color=c,family=f,ha=ha,va=va,fontweight=w,**k); z.set_gid(g); return z
    def wid(t): return t.get_window_extent(R).width/fig.dpi*25.4
    def seq(x,y,ps,fs,ha='left',va='baseline',g=None,al=None):
        ts=[T(0,y,p,fs,c,ha='left',va=va,g=g) for p,c in ps]; w=[wid(t) for t in ts]; x0=x-sum(w)/2 if ha=='center' else x; xs=x0
        for t,d in zip(ts,w): t.set_x(x0); x0+=d
        SEQ[id(ts[0])]=dict(ps=ps,width=sum(w),ha=al or ha); [SEQ.__setitem__(id(t),None) for t in ts[1:]]; return x0
    def box(x,y,w,h,fc=BAR,ec=EDGE,lw=.7,r=1.0,z=2,g=None): n=gid('rr:'+(g or '')); REG[n]=dict(kind='rr',x=x,y=y,w=w,h=h,r=r,g=g); bg.add_patch(FancyBboxPatch((x+r,y+r),w-2*r,h-2*r,boxstyle=f'round,pad={r}',fc=fc,ec=ec,lw=lw,zorder=z,gid=n))
    def dash(x,y,w,h): bg.add_patch(Rectangle((x,y),w,h,fc='none',ec=EDGE,lw=.6,ls=(0,(4,2)),zorder=1))
    def bar(y,t,h=6.2): g=t.split('.')[0]+' title'; box(7,y,176,h,g=g); T(10.5,y+h/2+.05,t,8.8,'#111111',ha='left',w='bold',g=g)
    def style(a,xm=None,ym=None):
        a.tick_params(which='both',top=True,right=True); [sp.set_color('#404040') for sp in a.spines.values()]
        if xm: a.xaxis.set_minor_locator(MultipleLocator(xm))
        if ym: a.yaxis.set_minor_locator(MultipleLocator(ym))
        a.grid(which='major',color='#DDDDDD',lw=.45); a.grid(which='minor',color='#E6E6E6',lw=.35,ls=':'); a.set_axisbelow(True)
    def lab(a,x=None,y=None,xp=1.5,yp=1.5,fs=7.4):
        if x: a.set_xlabel(x,labelpad=xp,fontsize=fs,family=SE,color=DK)
        if y: a.set_ylabel(y,labelpad=yp,fontsize=fs,family=SE,color=DK)
    def dbl(a,x,y0,y1,c,lw=.9): n=gid('arrow'); an=a.annotate('',(x,y1),(x,y0),arrowprops=dict(arrowstyle='<|-|>,head_length=.52,head_width=.26',color=c,lw=lw,mutation_scale=5.8,shrinkA=0,shrinkB=0),zorder=7); an.arrow_patch.set_gid(n); REG[n]=dict(kind='arrow',a=a,p0=(x,y0),p1=(x,y1),c=c,lw=lw)
    def leg(a,h=None,l=None,**k): lg=a.legend(*(() if h is None else (h,l)),prop=dict(family=SE,size=7),frameon=True,fancybox=False,edgecolor='#8A8A8A',facecolor='white',framealpha=1,**k); lg.get_frame().set_linewidth(.5); return lg
    def chevron(cx,y,w=26,d=3.0,t=2.7):
        P=[(cx-w/2,y),(cx,y+d),(cx+w/2,y),(cx+w/2,y+t),(cx,y+d+t),(cx-w/2,y+t)]
        if obj: n=gid('grad'); REG[n]=dict(kind='grad',stops=[(0,'#E6E6E6'),(1,'#B3B3B3')]); bg.add_patch(Polygon(P,closed=True,fc='#CCCCCC',ec='none',gid=n,zorder=3)); return
        pg=Polygon(P,closed=True,fc='none',ec='none',transform=bg.transData); bg.add_patch(pg)
        im=bg.imshow(np.linspace(.90,.70,64)[:,None]*np.ones((1,2)),cmap='gray',vmin=0,vmax=1,extent=(cx-w/2,cx+w/2,y+d+t,y),aspect='auto',zorder=3,interpolation='bilinear'); im.set_clip_path(pg); bg.set(xlim=(0,W),ylim=(H,0))
    # ───────── 틀과 제목 ─────────
    XL,XR,PW=4,96.6,89.4; CL,CR=XL+PW/2,XR+PW/2; E1=153.2; L0,L1,R0,R1=15.5,89.0,107.5,183.0
    bg.add_patch(Rectangle((1.1,1.1),W-2.2,E1-1.1,fc='none',ec=FR,lw=3.1)); dash(XL,4,PW,E1-6.9); dash(XR,4,PW,E1-6.9)
    T(CL,8,'Outdoor air temperature history',9.4,BL,w='bold'); T(CR,8,'Indoor air temperature rise',9.4,RD,w='bold')
    T(CL,12.1,r'VOLTRA, January weather, $T_\mathrm{i}$ = 20 °C',7.4,'#5A5A5A'); T(CR,12.1,r'VOLTRA, $T_\mathrm{i}$ from 10 to 20 °C, $T_\mathrm{o}$ = 0 °C, no solar radiation',7.4,'#5A5A5A')
    Y1,Y2,Y3,Y4=14.8,55.4,98.6,163.0
    bar(Y1,'Step 1. Identify the delayed thermal response of the thermal bridge'); bar(Y2,'Step 2. Average the past temperatures with a time constant'); bar(Y3,'Step 3. Determine the coefficients from 30 walls')
    # ───────── 1단계: 온도장 ─────────
    IW=24.6; IH=IW*880/900; YI=26.4
    def field(x,d,h,dt,name):
        a=A(x,YI,IW,IH,'Field '+name); F=fill(d['F'][h]).T; pp=PathPatch(PT,fc='none',ec=DK,lw=.6,zorder=6); a.set(xlim=(650,1550),ylim=(1790,910)); a.add_patch(pp)
        c=a.contourf(d['xe'],d['ye'],F,levels=np.arange(-8,20.3,.25),cmap=CM,extend='both'); c.set_clip_path(pp); c.set_rasterized(True)
        k=a.contour(d['xe'],d['ye'],F,levels=np.arange(-7.5,20,2.5),colors=DK,linewidths=.25,linestyles='-',alpha=.55); k.set_clip_path(pp); k.set_rasterized(True)
        if np.nanmax(d['F'][h])>15: k=a.contour(d['xe'],d['ye'],F,levels=[15],colors='#111111',linewidths=1.2); k.set_clip_path(pp); k.set_rasterized(True)
        for q in (1200,1380,1470): a.plot([650,1000],[q,q],color=DK,lw=.35); a.plot([1200,1550],[q,q],color=DK,lw=.35)
        for q in (1010,1190): a.plot([q,q],[1200,1650],color=DK,lw=.35)
        for q in (1000,1200): a.plot([q,q],[1200,1480],color=DK,lw=.35)
        a.plot(1206,1488,'o',ms=3.5,mfc='white',mec='#111111',mew=.8,zorder=8); a.plot(1525,1488,'s',ms=3.1,mfc='white',mec='#111111',mew=.8,zorder=8)
        a.set(xlim=(650,1550),ylim=(1790,910)); a.axis('off'); a.text(815,1578,r'$\Delta T_\mathrm{s}$',ha='center',va='center',fontsize=7.8,color=DK); a.text(815,1692,f'{dt:.1f} °C',ha='center',va='center',fontsize=7.8,family=SE,fontweight='bold',color='#111111')
        T(x+IW/2,YI+IH+2.1,name,7.6,g='Field '+name); return a
    T(CL,24.0,r'Same outdoor air temperature ($T_\mathrm{o}$ = −5.8 °C), different $\Delta T_\mathrm{s}$',7.8); T(CR,24.0,r'$\Delta T_\mathrm{s}$ is temporarily large after the indoor air temperature rises',7.8)
    w=V['step'][s]; a1=field(L0,J,171,V['pair'][171]['dTs'],'Case A: after mild days'); field(L1-IW,J,522,V['pair'][522]['dTs'],'Case B: after cold days')
    XF=(98.8,124.7,150.6); a2=field(XF[0],S,239,w['q'][239],'Before the rise'); field(XF[1],S,249,w['q'][249],'10 h after the rise'); field(XF[2],S,335,w['q'][335],'96 h after the rise')
    for a in (a1,a2): a.text(1100,952,'Exterior',ha='center',va='center',fontsize=6.8,family=SE,color='#5A5A5A'); a.text(1385,1640,'Interior',ha='center',va='center',fontsize=6.8,family=SE,color='#5A5A5A')
    ca=A(178.4,YI+4.6,1.7,IH-7.4,'Colour scale'); vv=np.linspace(-8,20,257)
    if obj: n=gid('grad'); REG[n]=dict(kind='grad',stops=[(1-q,to_hex(CM(q))) for q in np.linspace(1,0,13)]); ca.add_patch(Rectangle((0,-8),1,28,fc='#CCCCCC',ec='none',gid=n))
    else: ca.imshow(vv[:,None],cmap=CM,vmin=-8,vmax=20,extent=(0,1,-8,20),origin='lower',aspect='auto',interpolation='bilinear')
    ca.set(xlim=(0,1),ylim=(-8,20),xticks=[]); ca.yaxis.tick_right(); ca.set_yticks([-5,0,5,10,15,20]); ca.tick_params(labelsize=6.8,length=1.5,pad=1.2); [sp.set(linewidth=.4,color='#404040') for sp in ca.spines.values()]; T(179.5,YI+2.5,'°C',6.8,f=SA,g='Colour scale')
    xg=L0+IW+2.2; yg=YI+4.2; g='Legend of fields'
    def mk(x,y,m,ms): bg.plot(x,y,m,ms=ms,mfc='white',mec='#111111',mew=.8,gid=g)
    for i,(k,t) in enumerate((('s','Plain wall'),('o','Thermal bridge'),('-','15 °C isotherm'))):
        y=yg+i*4.2
        if k=='-': bg.plot([xg-1.2,xg+1.6],[y,y],color='#111111',lw=1.2,gid=g)
        else: mk(xg+.2,y,k,3.3)
        T(xg+2.8,y,t,7.2,ha='left',g=g)
    y=yg+3*4.2+1.2; tx=T(xg-1.2,y,r'$\Delta T_\mathrm{s}$  =  ',7.8,ha='left',g=g); q=xg-1.2+wid(tx)+2.0; mk(q,y,'s',3.3); T(q+2.7,y,'−',8,g=g); mk(q+5.4,y,'o',3.7)
    # ───────── 2단계: 이동평균 ─────────
    YP,HP=67.4,22.4; YT=64.4
    for cx,q in ((CL,'o'),(CR,'i')): T(cx,YT,rf'$T_\mathrm{{{q},avg}}(t)=a\,T_\mathrm{{{q}}}(t)+(1-a)\,T_\mathrm{{{q},avg}}(t-1)$,   $a=1-e^{{-1/\tau_\mathrm{{{q}}}}}$',7.8)
    PWD=35.4
    for k,(x,h) in enumerate(((L0,171),(L1-PWD,522))):
        a=A(x,YP,PWD,HP,'Outdoor average, case '+'AB'[k]); p=V['pair'][h]; t=np.arange(-96,1); m=t>=-72
        for q0,q1,cc in ((-24,0,'#D9D9D9'),(-48,-24,'#E9E9E9'),(-72,-48,'#F5F5F5')): a.axvspan(q0,q1,color=cc,lw=0,zorder=0)
        a.set(xlim=(-72,18),ylim=(-14,14),xticks=(-72,-48,-24,0),yticks=(-10,-5,0,5,10)); style(a,6,1); a.axvline(0,color='#555555',lw=.6,zorder=3); lab(a,'Time before measurement (h)')
        a.plot(t[m],p['To'][m],color=SB,lw=1.0,zorder=4); a.plot(t[m],p['Eo'][m],color=BL,lw=1.6,zorder=5); a.plot(0,p['To'][-1],'o',ms=3.4,color='white',mec=BL,mew=.9,zorder=6); a.plot(0,p['Eo'][-1],'o',ms=3.8,color=BL,zorder=6)
        for q,v in ((-12,'66 %'),(-36,'22 %'),(-60,'7 %')): a.text(q,8.1,v,ha='center',va='center',fontsize=6.8,color='#444444')
        a.text(-36,11.2,'Weight of each day',ha='center',va='center',fontsize=7,family=SE,color='#444444'); a.text(-69.5,(4.6,3.2)[k],'Case '+'AB'[k],ha='left',va='center',fontsize=7.4,family=SE,fontweight='bold',color='#333333')
        for v,cc in ((p['To'][-1],DK),(p['Eo'][-1],BL)): a.text(3.2,v,f'{v:.1f}'.replace('-','−'),ha='left',va='center',fontsize=6.8,color=cc,fontweight='bold' if cc==BL else 'normal')
        if k==0: lab(a,None,'Temperature (°C)'); axA=a
        else: a.tick_params(labelleft=False)
    axA.text(-43.4,2.7,r'$T_\mathrm{o}$',fontsize=8,color='#5E7FB5',ha='center',va='center'); axA.text(-25,-4.1,r'$T_\mathrm{o,avg}$',fontsize=8,color=BL,ha='center',va='center')
    a=A(R0,YP,R1-R0,HP,'Indoor rise'); t=np.arange(744)-239; m=(t>=-12)&(t<=96); a.axvspan(-12,0,color='#E6E6E6',lw=0,zorder=0)
    a.plot(t[m],w['Ti'][m],color=GD,lw=1.3,ls=(0,(5,1.5,1,1.5)),drawstyle='steps-pre',zorder=4,label=r'Indoor air $T_\mathrm{i}$'); a.plot(t[m],w['Ta'][m],color=RD,lw=1.6,zorder=5,label=r'Average $T_\mathrm{i,avg}$'); a.plot(t[m],w['Tp'][m],color='#8A8A8A',lw=1.4,zorder=4,label='Plain wall'); a.plot(t[m],w['Tt'][m],color='#111111',lw=1.4,zorder=4,label='Thermal bridge')
    a.set(xlim=(-12,96),ylim=(4,22),xticks=range(0,97,12),yticks=(5,10,15,20)); style(a,6,1); lab(a,'Time after the indoor temperature rise (h)','Temperature (°C)')
    at=lambda k,h: w[k][239+h]
    dbl(a,10,at('Tt',10),at('Tp',10),'#111111'); dbl(a,90,at('Tt',90),at('Tp',90),'#111111'); dbl(a,25,at('Ta',25),20,RD)
    a.text(11.0,16.55,r'$\Delta T_\mathrm{s}$',fontsize=7.8,ha='left',va='center',color=DK); a.text(88.8,17.5,r'$\Delta T_\mathrm{s}$',fontsize=7.8,ha='right',va='center',color=DK); a.text(34.2,16.58,r'$T_\mathrm{i}-T_\mathrm{i,avg}$',fontsize=7.8,ha='left',va='center',color=RD)
    leg(a,loc='lower right',bbox_to_anchor=(.988,.035),ncol=2,borderpad=.35,handlelength=2.3,handletextpad=.5,columnspacing=1.1,labelspacing=.25)
    # ───────── 3단계: 계수 ─────────
    YC,HC=110.8,23.8; YU=107.6; b=V['beta']; ta=V['tau']
    T(CL,YU,r'Find $\tau_\mathrm{o}$ that gives the smallest night-to-night variation',7.8); T(CR,YU,r'Fit  $\Delta T_\mathrm{s}/\Delta T=r\,[\,1+\beta\,(T_\mathrm{i}-T_\mathrm{i,avg})/\Delta T\,]$  after the rise',7.8)
    SW=16.0
    def dots(x,vals,own,md,c,lo,hi,bw,ticks,txt,name,cap=None):
        a=A(x,YC,SW,HC,name); v=np.sort(np.array([z for z in vals if cap is None or z<cap])); k=np.floor((v-lo)/bw+1e-9).astype(int); n={}; used=False
        for z,q in zip(v,k):
            n[q]=n.get(q,0)+1; me=(abs(z-own)<1e-9) and not used; used|=me; a.plot(n[q],lo+(q+.5)*bw,'o',ms=2.75,mfc=c if me else '#BDBDBD',mec=c if me else '#7A7A7A',mew=.35,zorder=5)
        a.axhline(md,color=GN,lw=1.4,zorder=3); a.set(xlim=(0,13.2),ylim=(lo,hi),xticks=[],yticks=ticks); style(a); a.grid(False); a.text(12.9,md+(hi-lo)*.045,txt,ha='right',va='bottom',fontsize=7.2,fontweight='bold',color=GN); T(x+SW/2,YC+HC+2.7,'30 walls',7.4,g=name); return a
    a=A(L0,YC,48.5,HC,'Outdoor time constant'); x=np.array(ta['TS'])
    for q,y in ta['C'].items():
        if q!=s: a.plot(x,y,color='#BFBFBF',lw=.5,zorder=2)
    y=ta['C'][s]; a.plot(x,y,color=BL,lw=1.6,zorder=5); i=int(np.argmin(y)); a.axvline(22,color=GN,lw=1.0,ls=(0,(4,2)),zorder=4); a.plot(x[i],y[i],'o',ms=4.4,color=BL,mec='white',mew=.6,zorder=6)
    a.set(xlim=(0,121),ylim=(0,17),xticks=range(0,121,20),yticks=(5,10,15)); style(a,10,1); lab(a,r'Candidate $\tau_\mathrm{o}$ (h)','Variation of\n'+r'$\Delta T_\mathrm{s,corr}/\Delta T$ (%)')
    leg(a,[Line2D([],[],color=BL,lw=1.6),Line2D([],[],color='#BFBFBF',lw=.8)],['Example wall','Other 29 walls'],loc='lower right',bbox_to_anchor=(.985,.03),ncol=2,borderpad=.3,handlelength=1.5,handletextpad=.4,columnspacing=.9)
    dots(L1-SW,list(ta['best'].values()),ta['best'][s],22,BL,14.99,49,2,(20,30,40),'22 h','Outdoor time constant of 30 walls')
    a=A(R0,YC,48.5,HC,'Fit of beta'); k=slice(241,441); a.plot(w['x'][k],w['y'][k],'o',ms=2.4,mfc=SR,mec=RD,mew=.35,zorder=4); a.plot([0,.5],[0,.5*w['b']],color=RD,lw=1.4,zorder=5)
    a.set(xlim=(0,.5),ylim=(-.02,.45),xticks=(0,.1,.2,.3,.4,.5),yticks=(0,.2,.4)); a.set_xticklabels(['0','0.1','0.2','0.3','0.4','0.5']); a.set_yticklabels(['0','0.2','0.4']); style(a,.05,.05); lab(a,r'$(T_\mathrm{i}-T_\mathrm{i,avg})\,/\,\Delta T$ (–)',r'$(\Delta T_\mathrm{s}/\Delta T)\,/\,r-1$ (–)')
    for yy,tt in ((.150,'Example wall'),(.090,rf"$\beta$ = {w['b']:.3f}"),(.030,rf"$R^2$ = {w['r2']:.3f}, RMSE = {w['rmse']:.3f}")): a.text(.488,yy,tt,ha='right',va='center',fontsize=7,family=SE,color=DK)
    bs=[v['b'] for v in V['step'].values()]; a=dots(R1-SW,bs,w['b'],b,RD,.299,2.31,.1,(.5,1,1.5),'0.839','Beta of 30 walls',cap=3); big=[z for z in bs if z>3]
    for i in range(len(big)): a.plot(1+i,2.13,'o',ms=2.75,mfc='#BDBDBD',mec='#7A7A7A',mew=.35,zorder=5)
    a.text(3.2,2.13,'5.7',ha='left',va='center',fontsize=6.8,color='#444444')
    for q in (0,1):
        a.add_patch(Rectangle((q-.03,1.93),.06,.05,transform=a.get_yaxis_transform(),fc='white',ec='none',clip_on=False,zorder=6))
        for z in (1.93,1.98): a.plot([q-.035,q+.035],[z-.022,z+.022],transform=a.get_yaxis_transform(),color='#404040',lw=.6,clip_on=False,zorder=7)
    for x_,t_,g_ in ((L1-SW-6.2,r'$\tau_\mathrm{o}$ (h)','Outdoor time constant of 30 walls'),(R1-SW-6.2,r'$\beta$ (–)','Beta of 30 walls')): T(x_,YC+HC/2,t_,7.4,rotation=90,g=g_)
    # ───────── 결과 ─────────
    for cx,t in ((CL,r'$\tau_\mathrm{o}$ = 22 h'),(CR,r'$\tau_\mathrm{i}$ = 22 h,   $\beta$ = 0.839')): g='Result '+('left' if cx==CL else 'right'); box(cx-32,143.0,64,5.8,fc='white',ec=GN,lw=1.0,g=g); seq(cx,146.95,((t,GN),('   (median of 30 walls)','#444444')),8.6,ha='center',g=g)
    chevron(CL,155.4); chevron(CR,155.4)
    # ───────── 4단계 ─────────
    bg.add_patch(Rectangle((1.1,Y4),W-2.2,H-Y4-1.1,fc='none',ec='#8A8A8A',lw=2.2)); bar(Y4+3,r'Step 4. Correct $\mathbf{\Delta}\mathbfit{T}_\mathbf{s}$ with the coefficients and use the night means as model inputs')
    ye=Y4+17.0; g='Equation'; x=seq(9,ye,((r'$\Delta T_\mathrm{s,corr}$',DK),('  =  ',DK),(r'$\Delta T_\mathrm{s}$',DK),('  ×  ',DK)),10.5,g=g,al='right')
    x1=seq(x+1,ye+3.5,((r'$(T_\mathrm{i}-T_\mathrm{o,avg})$',BL),('  +  ',DK),(r'$\beta\,(T_\mathrm{i}-T_\mathrm{i,avg})$',RD)),10.5,g=g,al='center'); T((x+x1+1)/2,ye-2.6,r'$T_\mathrm{i}-T_\mathrm{o}$',10.5,va='baseline',g=g); bg.plot([x,x1+1],[ye-1.0,ye-1.0],color=DK,lw=.8,gid=g)
    for yy,c1,c2,t,g in ((Y4+11.4,BL,'#E9EFF8','Outdoor term: every night','Rule outdoor'),(Y4+17.4,RD,'#FBEDEA',r'Indoor term: only when $T_\mathrm{i}$ rises by 2 °C or more during the night','Rule indoor')): box(XR,yy,R1-XR,4.8,fc=c2,ec=c1,lw=.6,r=.8,g=g); T(XR+3,yy+2.45,t,7.8,DK,ha='left',g=g)
    n=V['night']; hh=np.arange(14); YM,HM=Y4+29.8,14.4; WM=15.0; XM=[11.6,32.9,57.0,79.9,101.2]
    def mini(i,v,c,fc,ti,yl,yt,name,tc=DK,yl_=True):
        a=A(XM[i],YM,WM,HM,'Night 3 '+name); a.fill_between(hh,0,v,color=fc,lw=0); a.plot(hh,v,color=c,lw=1.2); a.set(xlim=(0,13),ylim=(0,yl),xticks=(0,6,13),xticklabels=('18','0','7'),yticks=yt); style(a); a.tick_params(axis='x',pad=3.4); a.grid(False); T(XM[i]+WM/2,YM-2.5,ti,8.4,tc,g='Night 3 '+name); a.text(.5,.93,f'{np.mean(v):.{1 if yl>10 else 2}f} °C',transform=a.transAxes,ha='center',va='top',fontsize=7,fontweight='bold',color=tc)
        if not yl_: a.tick_params(labelleft=False)
    mini(0,n['cor'],'#444444','#CFCFCF',r'$\Delta T_\mathrm{s,corr}$',6.9,(0,3,6),'corrected'); mini(1,n['dTs'],'#444444','#E3E3E3',r'$\Delta T_\mathrm{s}$',6.9,(0,3,6),'measured',yl_=False); mini(2,n['dT'],'#444444','#E3E3E3',r'$T_\mathrm{i}-T_\mathrm{o}$',34,(0,15,30),'air difference'); mini(3,n['out'],BL,'#C9D6EA',r'$T_\mathrm{i}-T_\mathrm{o,avg}$',34,(0,15,30),'outdoor term',BL,False); mini(4,n['ind'],RD,'#F0C9C2',r'$\beta\,(T_\mathrm{i}-T_\mathrm{i,avg})$',34,(0,15,30),'indoor term',RD,False)
    for x_,o in ((XM[0]+WM+3.15,'='),(XM[1]+WM+3.1,'×'),(XM[2]+WM+2.5,'÷'),(XM[3]+WM+3.15,'+')): T(x_,YM+HM/2,o,12)
    for x_,q in ((XM[3]-1.3,-1),(XM[4]+WM+1.3,1)): bg.add_patch(PathPatch(Path([(x_,YM-.2),(x_+q*2.1,YM+HM*.28),(x_+q*2.1,YM+HM*.72),(x_,YM+HM+.2)],[1,4,4,4]),fc='none',ec='#555555',lw=1.1,capstyle='round',zorder=3))
    T((XM[0]+XM[4]+WM)/2,YM+HM+6.2,'Hour of the night when heating starts (night 3)',7.4)
    XN=134.5; a=A(XN,YM-3.0,R1-XN,HM+3.0,'Ratio of 30 nights'); nn=np.arange(1,31); r=V['ratio']; a.plot(nn,r['none'],color='#A6A6A6',lw=.8,marker='o',ms=2.6,mfc='white',mec='#7A7A7A',mew=.5,zorder=3); a.plot(nn,r['both'],color=BL,lw=1.2,marker='o',ms=2.6,mec='none',zorder=4)
    a.plot(3,r['both'][2],'o',ms=4.2,color=RD,mec='white',mew=.5,zorder=6); a.set(xlim=(0,31),ylim=(.10,.35),xticks=(1,5,10,15,20,25,30),yticks=(.1,.2,.3)); style(a,1,.05); lab(a,'January night','Ratio (–)')
    leg(a,[Line2D([],[],color='#A6A6A6',lw=.8,marker='o',ms=2.6,mfc='white',mec='#7A7A7A',mew=.5),Line2D([],[],color=BL,lw=1.2,marker='o',ms=2.6)],[r'$\Delta T_\mathrm{s}/\Delta T$',r'$\Delta T_\mathrm{s,corr}/\Delta T$'],loc='upper center',bbox_to_anchor=(.5,.985),ncol=2,borderpad=.3,handlelength=2.0,handletextpad=.5,columnspacing=1.4); a.text(3,.124,'Night 3',ha='center',va='center',fontsize=7,family=SE,fontweight='bold',color=RD)
    return fig,REG,SEQ
if __name__=='__main__':
    out=sys.argv[1] if len(sys.argv)>1 else '/tmp/claude-0/s/676462878000/scratchpad/coef/f'; fig,_,_=build(); d=int(sys.argv[2]) if len(sys.argv)>2 else 220; fig.savefig(out+'.png',dpi=d)
    if d>=600: fig.savefig(out+'.pdf',dpi=600)
