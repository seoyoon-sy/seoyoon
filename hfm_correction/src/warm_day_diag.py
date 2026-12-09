"""따뜻한 날 실측 열류가 모델보다 커지는 이유 진단 (일별)."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import explore_params as ep, final_compare as fc, calibrate_delta as cd
plt.rcParams["font.family"] = "WenQuanYi Zen Hei"
plt.rcParams["axes.unicode_minus"] = False
fc.prep(); rows = []
for u in ["607", "606", "501"]:
    d = ep.mv.get(u, True)[0]; Ti, To, q = ep.data(u)[:3]; Tsi = cd.smooth(d.Tsi.values)
    D = pd.read_csv(f"results/final/pred_{u}_train3.csv", index_col=0)
    ok = ~d.ti_filled.values if "ti_filled" in d else np.ones(len(d), bool)
    df = pd.DataFrame(dict(Ti=Ti, To=To, Tsi=Tsi, q=q, res=D.lam.values - q, ok=ok), index=d.index)
    df = df[df.ok & (np.arange(len(df)) >= 180)]
    g = df.groupby(df.index.normalize()).mean()
    g["dTs"] = g.Ti - g.Tsi; g["h"] = g.q / g.dTs; g["unit"] = u; rows.append(g)
G = pd.concat(rows); G.index.name = "date"; G.round(4).to_csv("results/final/warm_day_diag.csv")
col = {"607": "#2a6fdb", "606": "#e07b00", "501": "#1a9e5a"}
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
for u, g in G.groupby("unit"):
    x = g.index.strftime("%m/%d")
    ax[0, 0].plot(x, g.Ti, "o-", c=col[u], label=f"{u}호 실내공기 Ti"); ax[0, 0].plot(x, g.Tsi, "s--", c=col[u], alpha=.6, label=f"{u}호 벽 표면 Tsi")
    ax[0, 1].plot(x, g.dTs, "o-", c=col[u], label=f"{u}호")
    ax[1, 0].plot(x, g.h, "o-", c=col[u], label=f"{u}호")
    ax[1, 1].scatter(g.Ti, g.res, c=col[u], label=f"{u}호", s=40)
ax[0, 0].set_title("① 일평균 실내공기 온도와 벽 표면 온도"); ax[0, 0].set_ylabel("°C")
ax[0, 1].set_title("② 공기-표면 온도차 (Ti - Tsi)"); ax[0, 1].set_ylabel("K")
ax[1, 0].axhline(6.65, c="k", ls=":", label="모델이 가정한 값 6.65"); ax[1, 0].set_title("③ 겉보기 실내측 열전달계수 = q / (Ti - Tsi)"); ax[1, 0].set_ylabel("W/m²K")
ax[1, 1].axhline(0, c="k", lw=.8); ax[1, 1].set_title("④ 일평균 Ti 대 일별 잔차 (모델 - 실측, λ만 보정)"); ax[1, 1].set_xlabel("일평균 Ti (°C)"); ax[1, 1].set_ylabel("W/m²")
for a in ax.flat:
    a.grid(alpha=.3); a.legend(fontsize=7)
    if a is not ax[1, 1]: a.tick_params(axis="x", rotation=60, labelsize=7)
fig.tight_layout(); fig.savefig("results/final/fig_warm_day_diag.png", dpi=130)
print(G[["unit", "Ti", "Tsi", "dTs", "q", "h", "res"]].round(2).to_string())
