"""VOLTRA 보고서(RTF, .txt)에서 시간별 표를 읽는다. 줄바꿈으로 나뉜 행을 이어 붙인다."""
import re, numpy as np
def vread(p):
    s=open(p,encoding='cp1252').read(); s=re.sub(r"\\'[0-9a-fA-F]{2}",'?',s); L=[re.sub(r'\\[a-z]+-?\d* ?','',x).replace('{','').replace('}','').strip('\r\n') for x in s.split('\n')]
    name=[x.split(':',1)[1].strip() for x in L if 'data file' in x]; cols=[x.strip() for x in L if re.match(r'\s*Column \d+:',x)]; n=len(cols); buf=[]; rows=[]
    for x in L:
        t=x.replace('\t',' ').split()
        if not t or not all(re.fullmatch(r'-?\d+(\.\d+)?(E[+-]?\d+)?',v) for v in t): continue
        buf+=map(float,t)
        while len(buf)>=n: rows.append(buf[:n]); buf=buf[n:]
    a=np.array(rows); assert not buf and (np.diff(a[:,0])==3600).all(),'시간 간격이 3600 s가 아님'; return (name[0] if name else ''),cols,a
