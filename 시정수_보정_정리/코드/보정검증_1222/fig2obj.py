"""matplotlib 그림을 '객체가 살아 있는' 파일로 바꾼다: PPTX(파워포인트 기본 도형, 글상자)와 SVG(단순한 path, circle, text만 사용).
그리는 명령을 하나씩 받아 도형 목록(items)으로 모은 뒤 두 형식으로 쓴다. 축마다 한 묶음(그룹), 눈금과 격자는 선 하나로 합친다. 자르기(clip)는 좌표를 미리 잘라서 없앤다."""
import io,re,base64,numpy as np,unicodedata
from xml.sax.saxutils import escape
from matplotlib.backend_bases import RendererBase; from matplotlib.backends.backend_mixed import MixedModeRenderer
from matplotlib.path import Path; from matplotlib.transforms import Affine2D,Bbox; from matplotlib.colors import to_rgba,to_hex
from PIL import Image
SYM={'Delta':'Δ','beta':'β','tau':'τ','Psi':'Ψ'}; MM=72/25.4
# ───────── 수식 문자열 → 글자 조각(기울임, 굵게, 위아래첨자) ─────────
def math_runs(s,lv=0,st='it'):
    out=[]; i=0
    def grp(j):
        if s[j]=='{':
            d=0
            for k in range(j,len(s)):
                d+=(s[k]=='{')-(s[k]=='}')
                if d==0: return s[j+1:k],k+1
        if s[j]=='\\':
            m=re.match(r'\\[A-Za-z]+',s[j:]); e=j+m.end()
            if e<len(s) and s[e]=='{': _,q=grp(e); return s[j:q],q
            return s[j:e],e
        return s[j],j+1
    def put(c,**k): out.append(dict(t=c,it=k.get('it',False),b=st in('bf','bfit'),lv=lv))
    while i<len(s):
        c=s[i]
        if c in '_^': g,i=grp(i+1); out.extend(math_runs(g,(-1 if c=='_' else 1) if lv==0 else lv,st)); continue
        if c=='{': g,i=grp(i); out.extend(math_runs(g,lv,st)); continue
        if c=='\\':
            if s[i+1]==',': put('\u2009'); i+=2; continue
            m=re.match(r'\\([A-Za-z]+)',s[i:]); n=m.group(1); i+=m.end()
            if n in('mathrm','mathbf','mathbfit','mathit'): g,i=grp(i); out.extend(math_runs(g,lv,{'mathrm':'rm','mathbf':'bf','mathbfit':'bfit','mathit':'it'}[n]))
            else: ch=SYM[n]; put(ch,it=st in('it','bfit') and ch.islower())
            continue
        i+=1
        if c==' ': continue
        if c in '-+=×': c='−' if c=='-' else c; put(c if lv or not out else f' {c} '); continue
        put(c,it=st in('it','bfit') and c.isalpha())
    return out
def runs_of(txt,bold,color):
    out=[]
    for i,p in enumerate(re.split(r'\$',txt)):
        if not p: continue
        rr=[dict(t=p,it=False,b=bold,lv=0)] if i%2==0 else math_runs(p)
        for r in rr:
            r=dict(r,c=color)
            if out and all(out[-1][k]==r[k] for k in('it','b','lv','c')): out[-1]['t']+=r['t']
            else: out.append(r)
    return out
# ───────── 그리는 명령 받기 ─────────
def cut(S,b):
    """꺾은선을 그래프 테두리(b)에서 정확히 자른다(Liang-Barsky)."""
    out=[]; cur=start=None; last=None
    for c,v in S:
        if c==1: cur=start=v[0]; last=None; continue
        q=start if c==79 else v[-1]; d=q-cur; t0,t1=0.,1.; ok=True
        for k,lo,hi in((0,b.x0,b.x1),(1,b.y0,b.y1)):
            if abs(d[k])<1e-12: ok&=lo<=cur[k]<=hi; continue
            u0,u1=sorted(((lo-cur[k])/d[k],(hi-cur[k])/d[k])); t0,t1=max(t0,u0),min(t1,u1)
        if ok and t0<t1:
            p0,p1=cur+d*t0,cur+d*t1
            if last is None or np.hypot(*(p0-last))>1e-6: out.append((1,p0[None]))
            out.append((2,p1[None])); last=p1
        else: last=None
        cur=q
    return out
class Rec(RendererBase):
    def __init__(s,w,h,reg,seq): super().__init__(); s.width,s.height=w,h; s.items=[]; s.stack=[]; s.reg=reg; s.seq=seq; s.done=set(); s.F=Affine2D().scale(1,-1).translate(0,h)
    def points_to_pixels(s,p): return p
    def get_canvas_width_height(s): return s.width,s.height
    def flipy(s): return True
    def option_image_nocomposite(s): return True
    def open_group(s,n,gid=None): s.stack.append((n,gid))
    def close_group(s,n): s.stack.pop()
    def grp(s,own=None):
        ax=[g for n,g in s.stack if n=='axes']; g=[]
        if ax and ax[0] and ax[0].startswith('grp:'): g=[ax[0][4:]]
        if any(n=='legend' for n,_ in s.stack): g.append('Legend')
        if own is None and s.stack and s.stack[-1][1] and '#' not in s.stack[-1][1] and s.stack[-1][1] not in('bg','spine') and not s.stack[-1][1].startswith('grp:'): own=s.stack[-1][1]
        return tuple(g+([own] if own else []))
    def add(s,own=None,**k): k['g']=s.grp(own); s.items.append(k); return k
    def sty(s,gc,face):
        al=gc.get_alpha() if gc.get_forced_alpha() else None; lw=gc.get_linewidth(); c=gc.get_rgb(); st=None; fl=None
        if lw>0 and (len(c)<4 or c[3]>0): st=(to_hex(c[:3]),al if al is not None else (c[3] if len(c)>3 else 1))
        if face is not None and not(len(face)>3 and face[3]==0): fl=(to_hex(face[:3]),al if al is not None else (face[3] if len(face)>3 else 1))
        o,d=gc.get_dashes(); return dict(fill=fl,stroke=st,lw=lw,dash=None if d is None else [float(z) for z in d],cap=gc.get_capstyle())
    def segs(s,path,tr,clip,filled):
        P=path.transformed(tr)
        if clip is not None:
            b=Bbox.from_extents(clip.x0-.01,clip.y0-.01,clip.x1+.01,clip.y1+.01); e=P.get_extents() if len(P.vertices) else b
            if filled and not(e.x0>=b.x0 and e.x1<=b.x1 and e.y0>=b.y0 and e.y1<=b.y1): P=P.clip_to_bbox(b)
        S=[(int(c),np.asarray(v,float).reshape(-1,2)) for v,c in P.iter_segments(simplify=False,remove_nans=True)]
        if clip is not None and not filled and {c for c,_ in S}<={1,2,79}: S=cut(S,b)
        return [(c,s.F.transform(v)) for c,v in S]
    def multi(s,kind,seg,sty):
        g=s.grp(); key=(kind,sty['stroke'],sty['lw'],tuple(sty['dash'] or ()))
        for it in reversed(s.items):
            if it['g']==g and it.get('key')==key: it['segs']+=seg; return
        s.items.append(dict(t='path',g=g,key=key,name=kind,segs=list(seg),**sty))
    def draw_path(s,gc,path,tr,face=None):
        n,gid=s.stack[-1] if s.stack else('',None); inf=s.reg.get(gid) or {}; y=s.sty(gc,face); clip=gc.get_clip_rectangle(); k=inf.get('kind')
        if k=='arrow':
            if gid in s.done: return
            s.done.add(gid); a=inf['a']; p=s.F.transform(a.transData.transform([inf['p0'],inf['p1']])); s.add(t='line',p=p,both=True,name='Arrow',fill=None,stroke=(to_hex(inf['c']),1),lw=inf['lw'],dash=None,cap='butt'); return
        if k=='rr': s.add(own=inf['g'],t='rr',x=inf['x']*MM,y=inf['y']*MM,w=inf['w']*MM,h=inf['h']*MM,r=inf['r']*MM,name='Box',**y); return
        sg=s.segs(path,tr,clip,y['fill'] is not None)
        if not sg or (y['fill'] is None and y['stroke'] is None): return
        if k=='grad': s.add(t='path',segs=sg,name='Gradient',grad=inf['stops'],**y); return
        tick=any(q in('xtick','ytick') for q,_ in s.stack); V=np.vstack([v[-1:] for c,v in sg if c!=79])
        if gid=='spine':
            g=s.grp(); f=[i for i in s.items if i['g']==g and i.get('key')=='spine']
            if f: i=f[0]; x0,y0,x1,y1=min(i['x'],V[:,0].min()),min(i['y'],V[:,1].min()),max(i['x']+i['w'],V[:,0].max()),max(i['y']+i['h'],V[:,1].max()); i.update(x=x0,y=y0,w=x1-x0,h=y1-y0)
            else: s.items.append(dict(t='rect',g=g,key='spine',name='Frame',x=V[:,0].min(),y=V[:,1].min(),w=np.ptp(V[:,0]),h=np.ptp(V[:,1]),**dict(y,fill=None)))
            return
        if tick: s.multi('Grid',sg,y); return
        cl=[c for c,_ in sg]
        if set(cl)<={1,2,79} and y['fill'] is not None or 79 in cl:
            U=np.unique(np.round(V,3),axis=0); x0,y0,x1,y1=V[:,0].min(),V[:,1].min(),V[:,0].max(),V[:,1].max()
            if set(cl)<={1,2,79} and len(U)==4 and all((abs(p[0]-x0)<.01 or abs(p[0]-x1)<.01) and (abs(p[1]-y0)<.01 or abs(p[1]-y1)<.01) for p in U): s.add(t='rect',x=x0,y=y0,w=x1-x0,h=y1-y0,name='Rectangle',**y); return
        if cl==[1,2]: s.add(t='line',p=V,name='Line',**y); return
        s.add(t='path',segs=sg,name='Curve' if y['fill'] is None else 'Area',**y)
    def draw_markers(s,gc,mp,mt,path,tr,face=None):
        y=s.sty(gc,face); M=mp.transformed(mt); c=gc.get_clip_rectangle(); P=path.transformed(tr).vertices
        if len(M.vertices)>2 and max(np.ptp(M.vertices[:,0]),np.ptp(M.vertices[:,1]))>12:
            for p in P: s.draw_path(gc,M,Affine2D().translate(*p),face)
            return
        own=None
        if len(P)>3: s.np=getattr(s,'np',0)+1; own=f'Points {s.np}'
        for p in P:
            if not np.isfinite(p).all() or (c is not None and not(c.x0-.05<=p[0]<=c.x1+.05 and c.y0-.05<=p[1]<=c.y1+.05)): continue
            v=s.F.transform(M.vertices+p)
            if len(M.vertices)==2: s.multi('Ticks',[(1,v[:1]),(2,v[1:])],y); continue
            x0,y0=v.min(0); x1,y1=v.max(0); cur=M.codes is not None and (M.codes==4).any(); s.add(own=own,t='ell' if cur else 'rect',x=x0,y=y0,w=x1-x0,h=y1-y0,name='Point',**y)
    def draw_image(s,gc,x,y,im,tr=None):
        im=np.ascontiguousarray(im[::-1]); h,w=im.shape[:2]; b=io.BytesIO(); Image.fromarray(im).save(b,'png'); k=72/s.img_dpi; s.add(t='img',x=x,y=s.height-y-h*k,w=w*k,h=h*k,png=b.getvalue(),name='Temperature field')
    def draw_text(s,gc,x,y,txt,prop,angle,ismath=False,mtext=None):
        q=s.seq.get(id(mtext),0) if mtext is not None else 0; col=to_hex(gc.get_rgb()[:3]); bold=str(prop.get_weight()) in('bold','700'); fs=prop.get_size_in_points()
        if q is None: return
        if q: runs=[]; [runs.extend(runs_of(p,bold,to_hex(c))) for p,c in q['ps']]; w=q['width']*MM; ha=q['ha']
        else: runs=runs_of(txt,bold,col) if ismath else [dict(t=txt,it=False,b=bold,lv=0,c=col)]; w=s.get_text_width_height_descent(txt,prop,ismath)[0]; ha=mtext.get_ha() if mtext is not None else 'center'
        s.add(t='text',x=x,y=y,w=w,fs=fs,ang=angle,ha=ha,runs=runs,serif=bool(ismath) or 'Pagella' in prop.get_name(),name=''.join(r['t'] for r in runs).strip()[:40])
def record(fig,reg,seq,dpi=600):
    fig.dpi=72; w,h=fig.get_size_inches(); R=Rec(w*72,h*72,reg,seq); R.img_dpi=dpi; M=MixedModeRenderer(fig,w,h,dpi,R); fig.draw(M); return R
# ───────── SVG ─────────
def write_svg(R,fn,serif="'Palatino Linotype','Book Antiqua','TeX Gyre Pagella',Palatino,serif",sans="Arial,'Liberation Sans',sans-serif",title=''):
    o=[]; gr=[]; n=lambda v: f'{v:.3f}'.rstrip('0').rstrip('.')
    def at(i):
        a='fill="none"' if i.get('fill') is None else f'fill="{i["fill"][0]}"'+('' if i['fill'][1]>=1 else f' fill-opacity="{n(i["fill"][1])}"')
        if i.get('stroke'): a+=f' stroke="{i["stroke"][0]}" stroke-width="{n(i["lw"])}"'+('' if i['stroke'][1]>=1 else f' stroke-opacity="{n(i["stroke"][1])}"')+('' if not i['dash'] else ' stroke-dasharray="'+' '.join(n(z) for z in i['dash'])+'"')+('' if i.get('cap')!='round' else ' stroke-linecap="round"')
        return a
    def one(i):
        t=i['t']
        if t=='rect': return f'<rect x="{n(i["x"])}" y="{n(i["y"])}" width="{n(i["w"])}" height="{n(i["h"])}" {at(i)}/>'
        if t=='rr': return f'<rect x="{n(i["x"])}" y="{n(i["y"])}" width="{n(i["w"])}" height="{n(i["h"])}" rx="{n(i["r"])}" ry="{n(i["r"])}" {at(i)}/>'
        if t=='ell': return f'<ellipse cx="{n(i["x"]+i["w"]/2)}" cy="{n(i["y"]+i["h"]/2)}" rx="{n(i["w"]/2)}" ry="{n(i["h"]/2)}" {at(i)}/>'
        if t=='line':
            (x0,y0),(x1,y1)=i['p']; L=f'<line x1="{n(x0)}" y1="{n(y0)}" x2="{n(x1)}" y2="{n(y1)}" {at(i)}/>'
            if i.get('both'):
                u=np.array([x1-x0,y1-y0]); u=u/np.hypot(*u); v=np.array([-u[1],u[0]]); hl,hw=3.4,1.7
                for p,d in(((x0,y0),u),((x1,y1),-u)): p=np.array(p); L+='<polygon points="'+' '.join(f'{n(a)},{n(b)}' for a,b in(p,p+d*hl+v*hw,p+d*hl-v*hw))+f'" fill="{i["stroke"][0]}"/>'
            return L
        if t=='path':
            d=''.join({1:'M',2:'L',3:'Q',4:'C',79:'Z'}[c]+('' if c==79 else ' '.join(f'{n(a)} {n(b)}' for a,b in v)) for c,v in i['segs'])
            if i.get('grad'): k=f'g{len(gr)}'; gr.append(f'<linearGradient id="{k}" x1="0" y1="0" x2="0" y2="1">'+''.join(f'<stop offset="{n(q)}" stop-color="{c}"/>' for q,c in sorted(i['grad']))+'</linearGradient>'); return f'<path d="{d}" fill="url(#{k})"/>'
            return f'<path d="{d}" {at(i)}/>'
        if t=='img': return f'<image x="{n(i["x"])}" y="{n(i["y"])}" width="{n(i["w"])}" height="{n(i["h"])}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{base64.b64encode(i["png"]).decode()}"/>'
        k={'left':0,'center':.5,'right':1}[i['ha']]; a=np.deg2rad(i['ang']); px,py=i['x']+np.cos(a)*i['w']*k,i['y']-np.sin(a)*i['w']*k; fs=i['fs']; cur=0; s=''
        for r in i['runs']: want={-1:.18,0:0,1:-.36}[r['lv']]*fs; dy='' if abs(want-cur)<1e-6 else f' dy="{n(want-cur)}"'; cur=want; s+=f'<tspan{dy}'+(f' font-size="{n(fs*.7)}"' if r['lv'] else '')+(' font-style="italic"' if r['it'] else '')+(' font-weight="bold"' if r['b'] else '')+f' fill="{r["c"]}">{escape(r["t"])}</tspan>'
        return f'<text x="{n(px)}" y="{n(py)}" font-family="{serif if i["serif"] else sans}" font-size="{n(fs)}" text-anchor="{["start","middle","end"][int(k*2)]}" xml:space="preserve"'+(f' transform="rotate({n(-i["ang"])} {n(px)} {n(py)})"' if i['ang'] else '')+f'>{s}</text>'
    def walk(node):
        for x in node:
            if isinstance(x,tuple): o.append(f'<g id="{escape(x[0]).replace(" ","_").replace(",","")}">'); walk(x[1]); o.append('</g>')
            else: o.append(one(x))
    walk(tree(R.items)); W,H=R.width,R.height
    open(fn,'w',encoding='utf-8').write(f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{n(W/MM)}mm" height="{n(H/MM)}mm" viewBox="0 0 {n(W)} {n(H)}">\n<title>{escape(title)}</title>\n<defs>'+''.join(gr)+'</defs>\n<rect width="100%" height="100%" fill="#ffffff"/>\n'+'\n'.join(o)+'\n</svg>\n')
def tree(items):
    root=[]; idx={}
    for i in items:
        cur=root; key=()
        for g in i['g']:
            key+=(g,)
            if key not in idx: node=(g,[]); cur.append(node); idx[key]=node
            cur=idx[key][1]
        cur.append(i)
    return root
# ───────── PPTX ─────────
def write_pptx(R,fn,title='',serif='Palatino Linotype',sans='Arial',kser=.375,ksan=.3465):
    from pptx import Presentation; from pptx.util import Emu; from lxml import etree
    NS='xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'; E=lambda v:int(round(v*12700))
    P=Presentation(); P.slide_width,P.slide_height=Emu(E(R.width)),Emu(E(R.height)); S=P.slides.add_slide(P.slide_layouts[6]); P.core_properties.title=title; P.core_properties.author=''; P.core_properties.last_modified_by=''; sp=S.shapes._spTree; cnt=[1]; esc=lambda t:escape(t,{'"':'&quot;'})
    def nid(): cnt[0]+=1; return cnt[0]
    def clr(c): return f'<a:srgbClr val="{c[0][1:].upper()}"'+('/>' if c[1]>=1 else f'><a:alpha val="{int(c[1]*100000)}"/></a:srgbClr>')
    def ln(i,x=''):
        if not i.get('stroke'): return '<a:ln><a:noFill/></a:ln>'
        d='' if not i['dash'] else '<a:custDash>'+''.join(f'<a:ds d="{int(a/i["lw"]*100000)}" sp="{int(b/i["lw"]*100000)}"/>' for a,b in zip(i['dash'][::2],i['dash'][1::2]))+'</a:custDash>'
        return f'<a:ln w="{E(i["lw"])}" cap="{"rnd" if i.get("cap")=="round" else "flat"}"><a:solidFill>{clr(i["stroke"])}</a:solidFill>{d}{"<a:round/>" if i["t"] in("path","ell") else '<a:miter lim="800000"/>'}{x}</a:ln>'
    def fl(i):
        if i.get('grad'): return '<a:gradFill rotWithShape="1"><a:gsLst>'+''.join(f'<a:gs pos="{int(q*100000)}"><a:srgbClr val="{c[1:].upper()}"/></a:gs>' for q,c in sorted(i['grad']))+'</a:gsLst><a:lin ang="5400000" scaled="0"/></a:gradFill>'
        return '<a:noFill/>' if i.get('fill') is None else f'<a:solidFill>{clr(i["fill"])}</a:solidFill>'
    def shape(i,x,y,w,h,geom,extra=''): return f'<p:sp {NS}><p:nvSpPr><p:cNvPr id="{nid()}" name="{esc(i["name"])}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{max(E(w),0)}" cy="{max(E(h),0)}"/></a:xfrm>{geom}{fl(i)}{ln(i)}{extra}</p:spPr></p:sp>',(x,y,x+w,y+h)
    prst=lambda n,av='':f'<a:prstGeom prst="{n}"><a:avLst>{av}</a:avLst></a:prstGeom>'
    def one(i):
        t=i['t']
        if t=='rect': return shape(i,i['x'],i['y'],i['w'],i['h'],prst('rect'))
        if t=='ell': return shape(i,i['x'],i['y'],i['w'],i['h'],prst('ellipse'))
        if t=='rr': return shape(i,i['x'],i['y'],i['w'],i['h'],prst('roundRect',f'<a:gd name="adj" fmla="val {int(i["r"]/min(i["w"],i["h"])*100000)}"/>'))
        if t=='line':
            (x0,y0),(x1,y1)=i['p']; f=(' flipH="1"' if x1<x0 else '')+(' flipV="1"' if y1<y0 else ''); x,y,w,h=min(x0,x1),min(y0,y1),abs(x1-x0),abs(y1-y0); hd='<a:headEnd type="triangle" w="sm" len="sm"/><a:tailEnd type="triangle" w="sm" len="sm"/>' if i.get('both') else ''
            return f'<p:cxnSp {NS}><p:nvCxnSpPr><p:cNvPr id="{nid()}" name="{i["name"]}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr><a:xfrm{f}><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>{prst("line")}{ln(i,hd)}</p:spPr></p:cxnSp>',(x,y,x+w,y+h)
        if t=='path':
            V=np.vstack([v for c,v in i['segs'] if c!=79]); x0,y0=V.min(0); x1,y1=V.max(0); w,h=max(E(x1-x0),1),max(E(y1-y0),1); pt=lambda q:f'<a:pt x="{E(q[0]-x0)}" y="{E(q[1]-y0)}"/>'
            d=''.join('<a:close/>' if c==79 else {1:'<a:moveTo>%s</a:moveTo>',2:'<a:lnTo>%s</a:lnTo>',3:'<a:quadBezTo>%s</a:quadBezTo>',4:'<a:cubicBezTo>%s</a:cubicBezTo>'}[c]%''.join(pt(q) for q in v) for c,v in i['segs'])
            nf='' if i.get('fill') or i.get('grad') else ' fill="none"'; return shape(i,x0,y0,x1-x0,y1-y0,f'<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="0" t="0" r="r" b="b"/><a:pathLst><a:path w="{w}" h="{h}"{nf}>{d}</a:path></a:pathLst></a:custGeom>')
        if t=='img':
            _,rid=S.part.get_or_add_image_part(io.BytesIO(i['png'])); x,y,w,h=i['x'],i['y'],i['w'],i['h']
            return f'<p:pic {NS}><p:nvPicPr><p:cNvPr id="{nid()}" name="{i["name"]}" descr="{i["name"]}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr><a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>{prst("rect")}</p:spPr></p:pic>',(x,y,x+w,y+h)
        a=np.deg2rad(i['ang']); fs=i['fs']; w,h=i['w'],fs*1.35; k=kser if i['serif'] else ksan; u=np.array([np.cos(a),-np.sin(a)]); v=np.array([-np.sin(a),-np.cos(a)]); c=np.array([i['x'],i['y']])+u*w/2+v*k*fs; x,y=c[0]-w/2,c[1]-h/2; ff=serif if i['serif'] else sans; rr=''
        for r in i['runs']: rr+=f'<a:r><a:rPr lang="en-US" altLang="ko-KR" sz="{int(round(fs*100))}" b="{int(bool(r["b"]))}" i="{int(bool(r["it"]))}"'+({-1:' baseline="-25000"',1:' baseline="30000"'}.get(r['lv'],''))+f' dirty="0"><a:solidFill><a:srgbClr val="{r["c"][1:].upper()}"/></a:solidFill>'+''.join(f'<a:{q} typeface="{ff}"/>' for q in('latin','ea','cs','sym'))+f'</a:rPr><a:t>{escape(r["t"])}</a:t></a:r>'
        rot='' if not i['ang'] else f' rot="{int((-i["ang"]%360)*60000)}"'
        X=f'<p:sp {NS}><p:nvSpPr><p:cNvPr id="{nid()}" name="{esc(i["name"])}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm{rot}><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>{prst("rect")}<a:noFill/></p:spPr><p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" rtlCol="0" anchor="ctr"><a:noAutofit/></a:bodyPr><a:lstStyle/><a:p><a:pPr algn="{dict(left="l",center="ctr",right="r")[i["ha"]]}"/>{rr}</a:p></p:txBody></p:sp>'
        hw=np.abs(u)*w/2+np.abs(v)*h/2; return X,(c[0]-hw[0],c[1]-hw[1],c[0]+hw[0],c[1]+hw[1])
    def walk(node,par):
        B=[]
        for q in node:
            if isinstance(q,tuple):
                g=etree.SubElement(par,'{http://schemas.openxmlformats.org/presentationml/2006/main}grpSp'); head=etree.fromstring(f'<x {NS}><p:nvGrpSpPr><p:cNvPr id="{nid()}" name="{esc(q[0])}"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></x>'); [g.append(z) for z in list(head)]; b=walk(q[1],g)
                pr=g.find('{http://schemas.openxmlformats.org/presentationml/2006/main}grpSpPr'); x0,y0,x1,y1=b; e=f'x="{E(x0)}" y="{E(y0)}"'; f=f'cx="{E(x1-x0)}" cy="{E(y1-y0)}"'; pr.append(etree.fromstring(f'<a:xfrm {NS}><a:off {e}/><a:ext {f}/><a:chOff {e}/><a:chExt {f}/></a:xfrm>')); B.append(b)
            else: X,b=one(q); par.append(etree.fromstring(X)); B.append(b)
        B=np.array(B); return B[:,0].min(),B[:,1].min(),B[:,2].max(),B[:,3].max()
    walk(tree(R.items),sp); etree.cleanup_namespaces(sp); P.save(fn); return cnt[0]-1
if __name__=='__main__':
    import sys,importlib; build=importlib.import_module(sys.argv[3] if len(sys.argv)>3 else 'fig_coef').build   # 사용: fig2obj.py 저장이름 [확인용 글자높이 또는 0] [그림 모듈]
    out=sys.argv[1]; fig,reg,seq=build(obj=True); R=record(fig,reg,seq); T='Determination and application of the correction coefficients'
    write_svg(R,out+'.svg',T and "'Palatino Linotype','Book Antiqua','TeX Gyre Pagella',Palatino,serif",title=T); n=write_pptx(R,out+'.pptx',T)
    if len(sys.argv)>2 and float(sys.argv[2]): write_pptx(R,out+'_libre.pptx',T,serif='TeX Gyre Pagella',sans='Liberation Sans',kser=float(sys.argv[2]))
    from collections import Counter; print('도형 수',n,Counter(i['t'] for i in R.items))
