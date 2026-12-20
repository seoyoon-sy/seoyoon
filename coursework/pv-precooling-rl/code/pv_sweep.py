"""PV 규모를 키우며 규칙 운전(S0/S1/S2)의 요금·수전·피크·PV 자가소비를 비교 (RC 근사모델, 학습 없음)."""
import sys, runpy, csv
rows = []
for scale in [1, 5, 10, 20, 40]:
    sys.argv = ["x", "gpt/coursework/pv-precooling-rc", str(scale), "0", "1"]
    g = runpy.run_path("work/rl_precool_smooth.py", run_name="lib")
    pv, wd = g["pv"], set(g["wd"])
    for name in ["S0_baseline", "S1_precool0700", "S2_gpt1113"]:
        m, tr = g["evaluate"](name)
        gen = used = 0.0; peak_hour = {}
        for (k, sp, air, mass, q, p) in tr:
            if k // 96 not in wd: continue
            occ = g["ROWS"][k][3]
            elec = q / 0.75 / 3.0 + g["LIGHT_EQUIP"] * occ
            gen += p * .25; used += min(p, elec) * .25
        rows.append(dict(pv_scale=scale, pv_peak_kw=round(max(pv), 2), case=name, cost_per_day=round(m["cost_per_day"]),
                         import_kwh=round(m["import_kwh_24d"], 1), peak_kw=round(m["peak15_kw"], 2),
                         pv_self_use=round(used / gen, 3) if gen else 0, viol=round(m["viol_Ch_24d"], 1)))
with open("pv_sweep.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
