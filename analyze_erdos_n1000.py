"""
Graph-theoretic analysis of the n=1000 Erdos-Renyi k-domination results.

Scope (stated honestly): data/Erdos/E_algorithm_results.csv contains 10 of the
1000 generated graphs, one graph per density level, each solved at k=1..4 and
(for the two-stage methods) p1 = 0.1..0.9 -- a SINGLE randomized draw per cell.

Key facts established before plotting (see the chat analysis):
  * These are pure ER graphs: clustering coefficient == density (corr 1.000),
    near-regular (degree CV 2-10%), diameter 2-3. The ONLY structural lever that
    varies is density / average degree. There are no hubs and no communities.
  * The ILP column is NOT exact. On the sparser graphs CBC times out (600 s cap)
    and records a suboptimal incumbent: greedy returns a strictly smaller VALID
    k-dominating set than the ILP in 9 of 39 (graph,k) cells (verified by
    reconstructing greedy on E_000004 and checking feasibility independently).
    One cell (E_000007, k=3) logged ilp=0 -- a `pulp.value(x)==1` rounding/no-
    solution artefact -- and is dropped.

Therefore we do NOT treat ILP as ground truth. The reference used throughout is
the BEST-KNOWN FEASIBLE size = min over {alg1, alg2, alg3, ilp, greedy} per
(graph,k). Ratios against it are LOWER BOUNDS on the true approximation ratio.

Outputs -> data/Erdos/analysis_figures/
  fig1_size_vs_density.png     |D| vs density, faceted by k
  fig2_gap_vs_density.png      additive gap (|D| - best-known) vs density, by k
  fig3_p1_sensitivity.png      raw alg2/alg3 points across p1 (shows the swing)
  fig4_ilp_reliability.png     ILP - best-known vs density (where ILP is loose)
  erdos_summary.csv            per-(graph,k) tidy table
and prints a written summary to stdout.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS = Path("data/Erdos/E_algorithm_results.csv")
OUTDIR  = Path("data/Erdos/analysis_figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

RAND  = ["alg1_D_size", "alg2_D_size", "alg3_D_size"]
ALL   = RAND + ["ilp_D_size", "greedy_D_size"]
KS    = [1, 2, 3, 4]
COLOR = {"alg1": "#E4572E", "alg2": "#F3A712", "alg3": "#2E86AB",
         "greedy": "#5B8C5A", "ilp": "#8E7CC3", "best": "#333333",
         "fink_jacobson": "#BBBBBB"}

df = pd.read_csv(RESULTS)
df = df[df.ilp_D_size > 0].copy()          # drop the single broken ILP cell

# best-known feasible size per row (min over all methods on that row)
df["best"] = df[ALL].min(axis=1)

# ---- tidy per-(graph,k) table: alg1/greedy/ilp are p1-invariant; alg2/alg3 vary
rows = []
for (gid, k), s in df.groupby(["graph_id", "k"]):
    best_cell = s[ALL].min().min()
    rows.append(dict(
        graph_id=gid, density=s.density.iloc[0], avg_deg=s.average_degree.iloc[0], k=k,
        alg1=s.alg1_D_size.iloc[0],
        alg2_min=s.alg2_D_size.min(), alg2_med=s.alg2_D_size.median(), alg2_max=s.alg2_D_size.max(),
        alg3_min=s.alg3_D_size.min(), alg3_med=s.alg3_D_size.median(), alg3_max=s.alg3_D_size.max(),
        ilp=s.ilp_D_size.iloc[0], greedy=s.greedy_D_size.iloc[0],
        fj=s.fink_jacobson_bound.iloc[0], best=best_cell))
T = pd.DataFrame(rows).sort_values(["k", "density"])
T.to_csv(OUTDIR / "erdos_summary.csv", index=False)

# ====================================================================== FIG 1
# |D| vs density, faceted by k. Points per method; alg2/alg3 shown as range bars.
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
for ax, k in zip(axes.ravel(), KS):
    t = T[T.k == k].sort_values("density")
    x = t.density.values
    ax.plot(x, t.best, "-o", color=COLOR["best"], lw=2, ms=5, label="best-known (min)", zorder=5)
    ax.plot(x, t.greedy, "s", color=COLOR["greedy"], ms=6, label="greedy")
    ax.plot(x, t.ilp, "D", color=COLOR["ilp"], ms=5, label="ILP (incumbent)")
    ax.plot(x, t.alg1, "^", color=COLOR["alg1"], ms=6, label="alg1")
    # alg2 / alg3 as vertical range over p1
    for col, c, lab in [("alg2", COLOR["alg2"], "alg2 (p1 range)"),
                        ("alg3", COLOR["alg3"], "alg3 (p1 range)")]:
        ax.vlines(x, t[f"{col}_min"], t[f"{col}_max"], color=c, lw=3, alpha=.5,
                  label=lab)
        ax.plot(x, t[f"{col}_med"], "_", color=c, ms=10, mew=2)
    ax.plot(x, t.fj, ":", color=COLOR["fink_jacobson"], label="Fink-Jacobson LB")
    ax.set_yscale("log")
    ax.set_title(f"k = {k}"); ax.set_ylabel("|D|  (log scale)"); ax.grid(alpha=.25, which="both")
    if k == 1: ax.legend(fontsize=8, loc="upper right", ncol=2)
for ax in axes[1]: ax.set_xlabel("density  (= clustering, for ER)")
fig.suptitle("Erdos-Renyi n=1000:  k-dominating set size vs density", fontsize=14)
fig.tight_layout(); fig.savefig(OUTDIR / "fig1_size_vs_density.png", dpi=150); plt.close(fig)

# ====================================================================== FIG 2
# additive gap above best-known (cleaner than ratio with tiny denominators)
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
for ax, k in zip(axes.ravel(), KS):
    t = T[T.k == k].sort_values("density"); x = t.density.values
    ax.plot(x, t.alg1 - t.best, "^-", color=COLOR["alg1"], label="alg1")
    ax.plot(x, t.alg2_min - t.best, "o-", color=COLOR["alg2"], label="alg2 (best p1)")
    ax.plot(x, t.alg3_min - t.best, "o-", color=COLOR["alg3"], label="alg3 (best p1)")
    ax.plot(x, t.greedy - t.best, "s-", color=COLOR["greedy"], label="greedy")
    ax.plot(x, t.ilp - t.best, "D-", color=COLOR["ilp"], label="ILP incumbent")
    ax.axhline(0, color="k", lw=.8)
    ax.set_title(f"k = {k}"); ax.set_ylabel("|D| - best-known (vertices)"); ax.grid(alpha=.25)
    if k == 1: ax.legend(fontsize=8)
for ax in axes[1]: ax.set_xlabel("density")
fig.suptitle("Additive gap above best-known feasible solution", fontsize=14)
fig.tight_layout(); fig.savefig(OUTDIR / "fig2_gap_vs_density.png", dpi=150); plt.close(fig)

# ====================================================================== FIG 3
# p1 sensitivity: raw alg2 & alg3 points across p1 for 3 representative densities
reps = (T.groupby("graph_id").density.first().sort_values())
lo, mid, hi = reps.index[0], reps.index[len(reps)//2], reps.index[-1]
sel = {lo: "low density", mid: "mid density", hi: "high density"}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
for ax, gid in zip(axes, [lo, mid, hi]):
    s = df[df.graph_id == gid]
    for k in KS:
        sk = s[s.k == k].sort_values("p1")
        ax.plot(sk.p1, sk.alg2_D_size, "o--", color=plt.cm.Oranges(0.4 + .15*k), ms=4,
                label=f"alg2 k={k}")
        ax.plot(sk.p1, sk.alg3_D_size, "s-",  color=plt.cm.Blues(0.4 + .15*k), ms=4,
                label=f"alg3 k={k}")
    d = s.density.iloc[0]
    ax.set_title(f"{gid}  ({sel[gid]}, density={d:.2f})"); ax.set_xlabel("p1")
    ax.set_ylabel("|D|"); ax.grid(alpha=.25); ax.set_yscale("log")
axes[0].legend(fontsize=7, ncol=2)
fig.suptitle("Two-stage p1 sensitivity (single draw per cell; note log y)", fontsize=13)
fig.tight_layout(); fig.savefig(OUTDIR / "fig3_p1_sensitivity.png", dpi=150); plt.close(fig)

# ====================================================================== FIG 4
# ILP reliability: ILP - best-known vs density (positive => ILP is suboptimal)
fig, ax = plt.subplots(figsize=(8, 5))
for k in KS:
    t = T[T.k == k].sort_values("density")
    ax.plot(t.density, t.ilp - t.best, "o-", label=f"k={k}")
ax.axhline(0, color="k", lw=.8)
ax.set_xlabel("density"); ax.set_ylabel("ILP incumbent - best-known (vertices)")
ax.set_title("Where the ILP is NOT exact (positive = CBC timed out above optimum)")
ax.grid(alpha=.25); ax.legend()
fig.tight_layout(); fig.savefig(OUTDIR / "fig4_ilp_reliability.png", dpi=150); plt.close(fig)

# ====================================================================== SUMMARY
n_ilp_loose = int((T.ilp > T.best).sum())
print("="*70)
print("ERDOS n=1000  --  ANALYSIS SUMMARY")
print("="*70)
print(f"graphs: {T.graph_id.nunique()} (of 1000 generated)   k: {KS}   "
      f"density: {T.density.min():.2f}-{T.density.max():.2f}")
print(f"structure: clustering==density, near-regular, diameter 2-3 "
      f"-> density is the only lever")
print()
print(f"ILP exactness: suboptimal in {n_ilp_loose}/{len(T)} (graph,k) cells "
      f"(all at lower density); 1 cell logged 0 and was dropped.")
print()
print("Ordering by best-p1 / best-draw size, averaged over graphs (smaller=better):")
order = {}
for col in ["greedy", "ilp", "alg3_min", "alg2_min", "alg1"]:
    order[col] = (T[col] / T["best"]).mean()
for name, v in sorted(order.items(), key=lambda kv: kv[1]):
    print(f"   {name:10s}  mean |D|/best-known = {v:.2f}")
print()
print("Per-k mean additive gap above best-known (vertices):")
g = T.assign(alg2=T.alg2_min, alg3=T.alg3_min)[
        ["k", "alg1", "alg2", "alg3", "greedy", "ilp", "best"]]
for c in ["alg1", "alg2", "alg3", "greedy", "ilp"]:
    g[c] = g[c] - g["best"]
print(g.groupby("k")[["alg1", "alg2", "alg3", "greedy", "ilp"]].mean().round(1).to_string())
print()
print(f"figures + erdos_summary.csv -> {OUTDIR}/")
