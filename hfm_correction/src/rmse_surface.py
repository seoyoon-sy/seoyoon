"""오프셋 프로파일의 전체 격자(λ x δ) RMSE 면과 격자 위 국소 최소점. 결과: results/offset_profile/fig_rmse_surface.png"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = Path(__file__).resolve().parents[1] / "results/offset_profile"
G = pd.read_csv(D / "grid.csv")
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, u in zip(axs, [501, 606, 607]):
    g = G[G.unit == u].pivot_table(index="delta", columns="lam", values="rmse"); Z = g.values; m = np.nanmin(Z)
    im = ax.pcolormesh(g.columns, g.index, Z, shading="auto", cmap="viridis", vmax=m * 2)
    ax.contour(g.columns, g.index, Z, levels=m * np.array([1.01, 1.05, 1.2, 1.5]), colors="w", linewidths=.7)
    L = [(i, j) for i in range(1, Z.shape[0] - 1) for j in range(1, Z.shape[1] - 1) if Z[i, j] <= Z[i - 1:i + 2, j - 1:j + 2].min()]
    ax.plot([g.columns[j] for i, j in L], [g.index[i] for i, j in L], "o", mfc="none", mec="orange", ms=5)
    k = np.unravel_index(np.nanargmin(Z), Z.shape); ax.plot(g.columns[k[1]], g.index[k[0]], "r*", ms=13)
    worst = max(Z[i, j] for i, j in L) / m - 1
    ax.set_title(f"{u}: {len(L)} grid local minima (orange), all ≤ {100*worst:.1f} % above min", fontsize=9)
    ax.set_xlabel("insulation λ"); plt.colorbar(im, ax=ax)
axs[0].set_ylabel("indoor temp. offset δ, K")
fig.suptitle("7-day q RMSE over the full λ × offset grid (white = 1, 5, 20, 50 % above min; red star = global min)")
fig.tight_layout(); fig.savefig(D / "fig_rmse_surface.png", dpi=150)
