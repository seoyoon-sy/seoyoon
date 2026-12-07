"""현장 자료 읽기. Field test data.xlsx 의 세대 시트(1분 간격)에서 Date, To, Ti, mV, Tsi, qi 를 꺼내 csv 로 저장하고 읽는다."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / "data/field/Field test data.xlsx"
DERIVED = ROOT / "data/field/derived"

# 501호: 12-26 01:28 ~ 12-27 11:21 의 Ti 는 실측이 아니라 Tsi + 1.50 으로 채운 값 (README 참고)
TI_FILLED = {"501호": ("2022-12-26 01:28", "2022-12-27 11:21")}


# 607호: 시트의 Ti 는 606호 실내(G06)를 24시간 밀어 놓은 값(10,080개 100 % 일치)이라 쓰지 않는다.
# 대신 0_607호_원본데이터.xlsx 의 '전체데이터' 실내(건구) (= Govee G08, 100 % 일치) 를 쓴다.
# 606호: 시트의 mV, Tsi, Ti 는 12-27 정오쯤부터 원본과 다르다(12-28 이후 일치율 0~10 %). 원본 '전체데이터'는 01-03 까지 빠짐없음.
#        12-21 ~ 12-27 오전은 원본과 100 % 같고, q = -mV / 0.00971 도 시트 qi 와 100 % 같으므로 13일 전체를 원본으로 쓴다.
# 607호: 시트의 mV, Tsi, To 는 13일 내내 원본과 같다(Ti 만 바꿈).
# 606호와 607호의 To 는 1분 값까지 100 % 같다: 같은 6층 복도 센서를 함께 쓴 것으로 확인함(사용자 확인).
# 501호: 원본 파일이 없음. 다른 시트를 밀어 넣은 구간은 찾지 못함(모든 시트, ±240 h). 01-02 는 Ti, To 가 비어 있어 12일.
RAW_FILES = {"606호": "0_606호_원본데이터.xlsx", "607호": "0_607호_원본데이터.xlsx"}
RAW_COLS = {"606호": ["Ti", "To", "mV", "Tsi"], "607호": ["Ti"]}
SENS = {"606호": 0.00971, "607호": 0.00975}
TI_FROM_RAW = RAW_FILES


# 1204호: 시트의 To 는 12-25 12:57 부터 606호 복도(G07)를 24시간 밀어 놓은 값(3,543개 100 % 일치).
# 그 이전은 G02 와 100 % 같으므로 To 전체를 Govee G02 원본으로 바꾼다. G02 는 12-27 12:55 에 끝나므로 그 뒤는 버린다.
GOVEE_OVERRIDE = {"1204호": {"To": "G02_1204_outdoor.csv"}}


def govee(fname):
    g = pd.read_csv(ROOT / "data/field" / fname, encoding="utf-8-sig")
    g.columns = ["t", "T", "RH"]
    g["t"] = pd.to_datetime(g["t"], format="mixed")
    return g.set_index("t")["T"].sort_index()


def extract_raw(sheet):
    """세대 원본 파일 '전체데이터' 시트: Date, mV, Surf Temp, 실내(건구), 실내(습도), 실외(건구), 실외(습도)."""
    import openpyxl
    wb = openpyxl.load_workbook(ROOT / "data/field" / TI_FROM_RAW[sheet], read_only=True, data_only=True)
    it = wb["전체데이터"].iter_rows(values_only=True); next(it)
    r = pd.DataFrame([x[1:8] for x in it if x[1] is not None], columns=["t", "mV", "Tsi", "Ti", "RHi", "To", "RHo"])
    for c in ["Ti", "To", "RHi", "RHo"]:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    DERIVED.mkdir(parents=True, exist_ok=True)
    r.to_csv(DERIVED / f"{sheet}_raw_1min.csv", index=False)
    return r


def extract(sheet="501호"):
    import openpyxl
    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    rows = wb[sheet].iter_rows(values_only=True)
    head = next(rows)
    assert head[:6] == ("Date", "To", "Ti", "mV", "Tsi", "qi"), head[:6]
    recs = [r[:6] for r in rows if r[0] is not None]
    d = pd.DataFrame(recs, columns=["t", "To", "Ti", "mV", "Tsi", "q"])
    DERIVED.mkdir(parents=True, exist_ok=True)
    d.to_csv(DERIVED / f"{sheet}_1min.csv", index=False)
    return d


def load(sheet="501호", start=None, days=None, flag_filled=True):
    p = DERIVED / f"{sheet}_1min.csv"
    d = pd.read_csv(p) if p.exists() else extract(sheet)
    d["t"] = pd.to_datetime(d["t"], format="mixed")
    d = d.set_index("t")
    if start is not None:
        s = pd.Timestamp(start)
        d = d.loc[s: s + pd.Timedelta(days=days) - pd.Timedelta(seconds=1)] if days else d.loc[s:]
    if sheet in RAW_FILES:
        pr = DERIVED / f"{sheet}_raw_1min.csv"
        r = pd.read_csv(pr) if pr.exists() else extract_raw(sheet)
        r["t"] = pd.to_datetime(r["t"], format="mixed").dt.floor("min")
        r = r.drop_duplicates("t").set_index("t")
        for c in RAW_COLS[sheet]:
            d[f"{c}_sheet"] = d[c]
            d[c] = pd.to_numeric(r[c], errors="coerce").reindex(d.index.floor("min")).values
        if "mV" in RAW_COLS[sheet]:
            d["q_sheet"] = d["q"]; d["q"] = -d["mV"] / SENS[sheet]
    for col, fname in GOVEE_OVERRIDE.get(sheet, {}).items():
        gv = govee(fname)
        d[f"{col}_sheet"] = d[col]
        d[col] = gv.reindex(d.index.floor("min")).values
    d = d.dropna(subset=["To", "Ti", "q"]).copy()
    d["ti_filled"] = False
    if flag_filled and sheet in TI_FILLED:
        a, b = TI_FILLED[sheet]
        d.loc[a:b, "ti_filled"] = True
    return d


if __name__ == "__main__":
    print(extract().describe())
