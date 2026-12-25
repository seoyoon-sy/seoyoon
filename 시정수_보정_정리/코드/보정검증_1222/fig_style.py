"""논문 그림 양식(보정계수 방법론 그림에서 정한 것)을 다시 쓰기 위한 모음. 단위는 mm, 원점은 왼쪽 위.
C=Canvas(폭, 높이, obj) → C.frame, C.panel, C.bar, C.box, C.T, C.seq, C.A, C.style, C.lab, C.leg, C.chevron, C.field. fig2obj.py로 PPTX와 SVG까지 만든다."""
import matplotlib.pyplot as plt, numpy as np
from fig_coef import BL,RD,GN,GY,DK,GD,SB,SR,EDGE,BAR,FR,CM,PT,SE,SA,fill,mm
from matplotlib.patches import PathPatch,Rectangle,FancyBboxPatch,Polygon; from matplotlib.colors import to_hex; from matplotlib.ticker import MultipleLocator
class Canvas:
    def __init__(s,W,H,obj=False):
        s.W,s.H,s.obj=W,H,obj; s.REG={}; s.SEQ={}; s.n=0; s.fig=plt.figure(figsize=(W*mm,H*mm)); b=s.bg=s.fig.add_axes([0,0,1,1]); b.set(xlim=(0,W),ylim=(H,0)); b.axis('off'); b.set_gid('bg'); s.R=s.fig.canvas.get_renderer()
    def gid(s,p): s.n+=1; return f'{p}#{s.n}'
    def A(s,x,y,w,h,name): a=s.fig.add_axes([x/s.W,1-(y+h)/s.H,w/s.W,h/s.H]); a.set_gid('grp:'+name); [q.set_gid('spine') for q in a.spines.values()]; return a
    def T(s,x,y,t,fs=8.4,c=DK,f=SE,ha='center',va='center',w='normal',g=None,**k): z=s.bg.text(x,y,t,fontsize=fs,color=c,family=f,ha=ha,va=va,fontweight=w,**k); z.set_gid(g); return z
    def wid(s,t): return t.get_window_extent(s.R).width/s.fig.dpi*25.4
    def seq(s,x,y,ps,fs,ha='left',g=None,al=None):
        """색이 다른 조각을 한 줄로 잇는다. 끝 x를 돌려준다."""
        ts=[s.T(0,y,p,fs,c,ha='left',va='baseline',g=g) for p,c in ps]; w=[s.wid(t) for t in ts]; x0=x-sum(w)/2 if ha=='center' else x
        for t,d in zip(ts,w): t.set_x(x0); x0+=d
        s.SEQ[id(ts[0])]=dict(ps=ps,width=sum(w),ha=al or ha); [s.SEQ.__setitem__(id(t),None) for t in ts[1:]]; return x0
    def box(s,x,y,w,h,fc=BAR,ec=EDGE,lw=.7,r=1.0,g=None): n=s.gid('rr:'+(g or '')); s.REG[n]=dict(kind='rr',x=x,y=y,w=w,h=h,r=r,g=g); s.bg.add_patch(FancyBboxPatch((x+r,y+r),w-2*r,h-2*r,boxstyle=f'round,pad={r}',fc=fc,ec=ec,lw=lw,zorder=2,gid=n))
    def frame(s,y0,y1,dark=False): lw=2.2 if dark else 3.1; s.bg.add_patch(Rectangle((1.1,y0),s.W-2.2,y1-y0,fc='none',ec='#8A8A8A' if dark else FR,lw=lw))
    def panel(s,x,y,w,h): s.bg.add_patch(Rectangle((x,y),w,h,fc='none',ec=EDGE,lw=.6,ls=(0,(4,2)),zorder=1))
    def bar(s,y,t,h=6.6,fs=9.4): g=t.split('.')[0]+' title'; s.box(7,y,s.W-14,h,g=g); s.T(10.5,y+h/2+.05,t,fs,'#111111',ha='left',w='bold',g=g)
    def result(s,cx,y,ps,w=66,h=6.4,fs=9.2,g='Result'): s.box(cx-w/2,y,w,h,fc='white',ec=GN,lw=1.0,g=g); s.seq(cx,y+h/2+1.05,ps,fs,ha='center',g=g)
    def style(s,a,xm=None,ym=None):
        a.tick_params(which='both',top=True,right=True); [q.set_color('#404040') for q in a.spines.values()]
        if xm: a.xaxis.set_minor_locator(MultipleLocator(xm))
        if ym: a.yaxis.set_minor_locator(MultipleLocator(ym))
        a.grid(which='major',color='#DDDDDD',lw=.45); a.grid(which='minor',color='#E6E6E6',lw=.35,ls=':'); a.set_axisbelow(True)
    def lab(s,a,x=None,y=None,xp=1.5,yp=1.5,fs=8):
        if x: a.set_xlabel(x,labelpad=xp,fontsize=fs,family=SE,color=DK)
        if y: a.set_ylabel(y,labelpad=yp,fontsize=fs,family=SE,color=DK)
    def leg(s,a,h,l,fs=7.6,**k): g=a.legend(h,l,prop=dict(family=SE,size=fs),frameon=True,fancybox=False,edgecolor='#8A8A8A',facecolor='white',framealpha=1,**k); g.get_frame().set_linewidth(.5); return g
    def chevron(s,cx,y,w=26,d=3.0,t=2.7):
        P=[(cx-w/2,y),(cx,y+d),(cx+w/2,y),(cx+w/2,y+t),(cx,y+d+t),(cx-w/2,y+t)]
        if s.obj: n=s.gid('grad'); s.REG[n]=dict(kind='grad',stops=[(0,'#E6E6E6'),(1,'#B3B3B3')]); s.bg.add_patch(Polygon(P,closed=True,fc='#CCCCCC',ec='none',gid=n,zorder=3)); return
        pg=Polygon(P,closed=True,fc='none',ec='none',transform=s.bg.transData); s.bg.add_patch(pg)
        im=s.bg.imshow(np.linspace(.90,.70,64)[:,None]*np.ones((1,2)),cmap='gray',vmin=0,vmax=1,extent=(cx-w/2,cx+w/2,y+d+t,y),aspect='auto',zorder=3,interpolation='bilinear'); im.set_clip_path(pg); s.bg.set(xlim=(0,s.W),ylim=(s.H,0))
    def field(s,x,y,w,d,h,dt,name,fs=8.4,iso=15):
        """열교 온도장. d=dict(F,xe,ye), h=시각, dt=표시할 ΔTs."""
        ih=w*880/900; a=s.A(x,y,w,ih,'Field '+name); F=fill(d['F'][h]).T; pp=PathPatch(PT,fc='none',ec=DK,lw=.6,zorder=6); a.set(xlim=(650,1550),ylim=(1790,910)); a.add_patch(pp)
        c=a.contourf(d['xe'],d['ye'],F,levels=np.arange(-8,20.3,.25),cmap=CM,extend='both'); c.set_clip_path(pp); c.set_rasterized(True)
        k=a.contour(d['xe'],d['ye'],F,levels=np.arange(-7.5,20,2.5),colors=DK,linewidths=.25,linestyles='-',alpha=.55); k.set_clip_path(pp); k.set_rasterized(True)
        if np.nanmax(d['F'][h])>iso: k=a.contour(d['xe'],d['ye'],F,levels=[iso],colors='#111111',linewidths=1.3); k.set_clip_path(pp); k.set_rasterized(True)
        for q in (1200,1380,1470): a.plot([650,1000],[q,q],color=DK,lw=.35); a.plot([1200,1550],[q,q],color=DK,lw=.35)
        for q in (1010,1190): a.plot([q,q],[1200,1650],color=DK,lw=.35)
        for q in (1000,1200): a.plot([q,q],[1200,1480],color=DK,lw=.35)
        a.plot(1206,1488,'o',ms=3.8,mfc='white',mec='#111111',mew=.8,zorder=8); a.plot(1525,1488,'s',ms=3.4,mfc='white',mec='#111111',mew=.8,zorder=8)
        a.set(xlim=(650,1550),ylim=(1790,910)); a.axis('off'); a.text(815,1572,r'$\Delta T_\mathrm{s}$',ha='center',va='center',fontsize=fs,color=DK); a.text(815,1688,f'{dt:.1f} °C',ha='center',va='center',fontsize=fs,family=SE,fontweight='bold',color='#111111'); s.T(x+w/2,y+ih+2.5,name,fs,g='Field '+name); return a
    def cbar(s,x,y,w,h,lo=-8,hi=20,ticks=(-5,0,5,10,15,20),fs=7.2):
        a=s.A(x,y,w,h,'Colour scale')
        if s.obj: n=s.gid('grad'); s.REG[n]=dict(kind='grad',stops=[(1-q,to_hex(CM(q))) for q in np.linspace(1,0,13)]); a.add_patch(Rectangle((0,lo),1,hi-lo,fc='#CCCCCC',ec='none',gid=n))
        else: a.imshow(np.linspace(lo,hi,257)[:,None],cmap=CM,vmin=lo,vmax=hi,extent=(0,1,lo,hi),origin='lower',aspect='auto',interpolation='bilinear')
        a.set(xlim=(0,1),ylim=(lo,hi),xticks=[]); a.yaxis.tick_right(); a.set_yticks(ticks); a.tick_params(labelsize=fs,length=1.5,pad=1.2); [q.set(linewidth=.4,color='#404040') for q in a.spines.values()]; s.T(x+w/2,y-2.1,'°C',fs,f=SA,g='Colour scale')
