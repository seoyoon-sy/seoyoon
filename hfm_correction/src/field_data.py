"""현장 자료 읽기. Field test data.xlsx 의 세대 시트(1분 간격)에서 Date, To, Ti, mV, Tsi, qi 를 꺼내 csv 로 저장하고 읽는다."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / "data/field/Field test data.xlsx"
DERIVED = ROOT / "data/field/derived"

# 501호: 12-26 01:28 ~ 12-27 11:21 의 Ti 는 실측이 아니라 Tsi + 1.50 으로 채운 값 (README 참고)
TI_FILLED = {"501호": ("2022-12-26 01:28", "2022-12-27 11:21")}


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
    d = d.dropna(subset=["To", "Ti", "q"]).copy()
    d["ti_filled"] = False
    if flag_filled and sheet in TI_FILLED:
        a, b = TI_FILLED[sheet]
        d.loc[a:b, "ti_filled"] = True
    return d


if __name__ == "__main__":
    print(extract().describe())
