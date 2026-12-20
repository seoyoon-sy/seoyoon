"""서울 ASOS 시간자료(2026-07-01~08-11)로 IWEC EPW의 해당 기간을 바꿔 실측 기상(AMY) EPW를 만든다.
일사: ASOS 수평면 전일사(MJ/m2/h) -> Wh/m2, 직달/확산은 Erbs 분리. 그 외 기간은 IWEC 그대로(RunPeriod 밖)."""
import sys, math, pandas as pd
asos_csv, iwec, out = sys.argv[1:4]
a = pd.read_csv(asos_csv, encoding="cp949")
a.columns = ["stn","name","t","tdb","ws","wd","rh","sun","ghi"]
a["t"] = pd.to_datetime(a.t); a = a.set_index("t")
a["ghi"] = a.ghi.fillna(0) * 277.78; a["sun"] = a.sun.fillna(0)
LAT, LON, TZ = 37.5714, 126.9658, 9.0

def zen_cos(ts):                      # 시간 끝 시각 ts -> 구간 중앙의 태양 천정각 cos
    mid = ts - pd.Timedelta(minutes=30); n = mid.dayofyear
    B = 2*math.pi*(n-81)/364
    eot = 9.87*math.sin(2*B) - 7.53*math.cos(B) - 1.5*math.sin(B)          # 분
    st = mid.hour + mid.minute/60 + (4*(LON - 15*TZ) + eot)/60               # 태양시
    dec = math.radians(23.45*math.sin(2*math.pi*(284+n)/365))
    h = math.radians(15*(st-12)); la = math.radians(LAT)
    return math.sin(la)*math.sin(dec) + math.cos(la)*math.cos(dec)*math.cos(h), n

def erbs(ghi, ts):
    cz, n = zen_cos(ts)
    if ghi <= 0 or cz < 0.065: return 0.0, ghi
    i0 = 1367*(1+0.033*math.cos(2*math.pi*n/365))*cz
    kt = min(ghi/i0, 1.0)
    kd = 1-0.09*kt if kt <= 0.22 else (0.9511-0.1604*kt+4.388*kt**2-16.638*kt**3+12.336*kt**4 if kt <= 0.8 else 0.165)
    dhi = kd*ghi; dni = min((ghi-dhi)/cz, 1100.0)
    return dni, dhi

def dew(T, rh):
    g = math.log(max(rh,1)/100) + 17.62*T/(243.12+T); return 243.12*g/(17.62-g)

# 하루 평균 일조 -> 밤 운량
a["date"] = (a.index - pd.Timedelta(minutes=1)).normalize()
day_sun = a[a.ghi > 0].groupby("date").sun.mean()
lines = open(iwec, encoding="latin-1").read().splitlines()
hdr, data = lines[:8], lines[8:]
hdr[0] = "LOCATION,SEOUL,-,KOR,KMA ASOS 108 (2026-07-01~08-10) + IWEC Inchon elsewhere,471080,37.57,126.97,9.0,86.0"
hdr[7] = "DATA PERIODS,1,1,Data,Thursday, 1/ 1,12/31"
n_rep = 0
for i, L in enumerate(data):
    f = L.split(",")
    mo, dy, hr = int(f[1]), int(f[2]), int(f[3])
    ts = pd.Timestamp(2026, mo, dy) + pd.Timedelta(hours=hr)     # EPW hour h = (h-1)~h 구간, ts = 구간 끝
    f[0] = "2026"
    if ts in a.index:
        r = a.loc[ts]; dni, dhi = erbs(r.ghi, ts)
        sunfrac = r.sun if r.ghi > 0 else day_sun.get(r.date, 0.5)
        cover = int(round(10*(1-min(max(sunfrac,0),1))))
        f[6] = f"{r.tdb:.1f}"; f[7] = f"{dew(r.tdb, r.rh):.1f}"; f[8] = f"{int(r.rh)}"; f[9] = "100500"
        f[10] = "9999"; f[11] = "9999"; f[12] = "9999"
        f[13] = f"{r.ghi:.0f}"; f[14] = f"{dni:.0f}"; f[15] = f"{dhi:.0f}"
        f[16] = f[17] = f[18] = "999999"; f[19] = "9999"
        f[20] = f"{int(r.wd)}"; f[21] = f"{r.ws:.1f}"; f[22] = str(cover); f[23] = str(cover)
        n_rep += 1
    data[i] = ",".join(f)
open(out, "w", encoding="latin-1", newline="\r\n").write("\n".join(hdr + data) + "\n")
print("replaced hours:", n_rep, "of", len(a))
