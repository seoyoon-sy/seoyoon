"""PV 정보를 쓰는 규칙 운전 시험 (RC 근사모델).
 S3 PV-aware 11시 예냉 : 맑은 날만 11~13시 24.5 °C (흐린 날은 S0)
 S4 아침 예냉 + PV 시간 저장 : S1(07~09시 24.5) + 맑은 날만 13~16시 24.5, 16~18시 26.5 (PV 끝나는 17시 피크 대비)
"""
import sys, runpy, csv
rows = []
for scale in [1, 20]:
    sys.argv = ["x", "gpt/coursework/pv-precooling-rc", str(scale), "0", "1"]
    g = {"__name__": "lib"}; exec(compile(open("work/rl_precool_smooth.py").read(), "rl_precool_smooth.py", "exec"), g)
    SUNNY, base = g["SUNNY"], g["policy_rule"]
    def rule(name):
        if name not in ("S3_pv_aware_1113", "S4_precool_plus_pv"): return base(name)
        def f(k, air, mass, cur):
            h = (k % 96) / 4; sunny = SUNNY[k // 96]
            if name == "S3_pv_aware_1113":
                if 9 <= h < 18: return 24.5 if (sunny and 11 <= h < 13) else 26.0
                return None
            if 7 <= h < 9: return 24.5
            if 9 <= h < 18:
                if sunny and 13 <= h < 16: return 24.5
                if sunny and 16 <= h < 18: return 26.5
                return 26.0
            return None
        return f
    g["policy_rule"] = rule
    for name in ["S0_baseline", "S1_precool0700", "S2_gpt1113", "S3_pv_aware_1113", "S4_precool_plus_pv"]:
        m, _ = g["evaluate"](name)
        rows.append(dict(pv_scale=scale, case=name, cost_per_day=round(m["cost_per_day"]), import_kwh=round(m["import_kwh_24d"], 1),
                         peak_kw=round(m["peak15_kw"], 2), viol=round(m["viol_Ch_24d"], 1),
                         objective=round(m["cost_per_day"] + 1000 * m["viol_Ch_24d"] / 25)))
with open("pv_rules.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
