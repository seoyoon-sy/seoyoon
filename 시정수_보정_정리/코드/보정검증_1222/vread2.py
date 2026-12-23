"""vread와 같지만 앞 744행(0~743 h)만 읽는다. 마지막 행(744 h)은 경계조건 파일이 끝난 뒤라 값이 깨진 파일이 있어 쓰지 않는다."""
import re, numpy as np
def vread744(p):
    s=open(p,encoding='cp1252').read(); s=re.sub(r"\\'[0-9a-fA-F]{2}",'?',s); L=[re.sub(r'\\[a-z]+-?\d* ?','',x).replace('{','').replace('}','').strip('\r\n') for x in s.split('\n')]
    cols=[x.strip() for x in L if re.match(r'\s*Column \d+:',x)]; n=len(cols); buf=[]; rows=[]
    for x in L:
        t=x.replace('\t',' ').split()
        if len(rows)==744: break
        if not t or not all(re.fullmatch(r'-?\d+(\.\d+)?(E[+-]?\d+)?',v) for v in t): continue
        buf+=map(float,t)
        while len(buf)>=n: rows.append(buf[:n]); buf=buf[n:]
    a=np.array(rows[:744]); assert (a[:,0]==np.arange(744)*3600).all(),'시간축 이상'; return cols,a
