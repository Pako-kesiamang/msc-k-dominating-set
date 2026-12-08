# Erdős–Rényi *n* = 1000 — k-domination analysis

## Scope (read first)
`E_algorithm_results.csv` covers **10 of the 1000** generated graphs — one graph
per density level — each solved at **k = 1…4** and, for the two-stage methods,
**p1 = 0.1…0.9**, with a **single randomized draw per cell**. So treat these as
10 well-separated density points, not an ensemble; there are no error bars yet.

## The dataset has only one structural lever: density
These are *pure* ER graphs, and the metadata proves it:

| property | value | meaning |
|---|---|---|
| corr(clustering, density) | **1.000** | clustering ≡ density — no independent community signal |
| degree CV (std/mean) | 0.02 – 0.10 | **near-regular** — no hubs |
| diameter | 2 – 3 | dense small-world |

So for this dataset every performance difference is a function of **density (⇄ average
degree) and k only**. Clustering, degree spread and hub structure are *constant/absent*
by construction — those are the levers the Configuration-Model and controlled-wiring
datasets are there to vary. Do not attribute anything here to clustering.

## The ILP is not exact on the sparse graphs
The ILP (CBC, 600 s cap, `pulp.value(x)==1`) is **a heuristic here, not ground truth**:

- Greedy returns a **strictly smaller, verified-valid** k-dominating set than the ILP
  in **9 of 39** (graph, k) cells — all at density ≤ 0.49. Verified by rebuilding greedy
  on `E_000004`: it returns 26 (k=1) and 40 (k=2), both valid, vs ILP's 28 and 42.
- One cell (`E_000007`, k=3) logged `ilp = 0` — a rounding / no-solution artefact of the
  `== 1` test. Dropped from the analysis.

**Consequence:** ratios are measured against **best-known feasible size**
= min over {alg1, alg2, alg3, ILP, greedy} per cell, and are therefore **lower bounds**
on the true approximation ratio. Fink–Jacobson is kept only as a (very loose) lower
bound — about 1.5 against a true 5 at k=1.

## Ranking (mean |D| / best-known, smaller = better)

| method | ratio | one-line reading |
|---|---|---|
| **greedy** | **1.03** | de-facto best; near-optimal across the whole density range |
| ILP incumbent | 1.01 | optimal only where density is high; loose when sparse |
| **alg3** (best p1) | **1.44** | best of the randomized trio; **robust to p1** |
| alg2 (best p1) | 1.74 | good only at a lucky p1; a lottery otherwise |
| alg1 | 2.77 | worst, and the gap **grows with k** |

Additive gap above best-known (vertices), by k — note alg1 degrading with k while
greedy/ILP stay ~0:

| k | alg1 | alg2 | alg3 | greedy | ILP |
|---|---|---|---|---|---|
| 1 | 12.2 | 10.0 | 6.2 | 0.0 | 0.3 |
| 2 | 23.5 | 12.8 | 8.4 | 0.4 | 0.7 |
| 3 | 39.9 | 16.2 | 10.1 | 0.6 | 0.0 |
| 4 | 46.9 | 16.8 | 10.1 | 0.7 | 0.2 |

## Graph-theoretic reading of each algorithm on ER
- **Greedy (set-cover).** Wins everywhere, but *not* because it exploits hubs — ER has
  none. In a near-regular dense graph the first few picks each cover ~Δ new vertices, so
  the classic ln-factor overhead is tiny; the marginal-coverage rule is near-optimal when
  degrees are uniform and large. Its small gap *grows as density falls* (fig2): sparser ⇒
  fewer vertices covered per pick ⇒ the greedy bound loosens.
- **alg3 (sequential two-stage).** Flat across p1 (fig3, solid lines). The coverage
  cascade re-checks what is already dominated before adding, so it self-corrects
  regardless of the p1 knob — the reason it is the reliable randomized method.
- **alg2 (static two-stage).** Erratic: at small p1 the first stage selects almost
  nothing, so the static second stage dumps a huge set (spikes to ~1000 in fig3). Its
  "best-p1" number is survivorship — a single lucky draw, not a dependable operating point.
- **alg1 (one-shot random).** The floor-of-average-degree probability `p` is tuned to the
  mean, so each vertex is k-covered only *in expectation*; the residual uncovered set it
  must mop up **scales with k**, which is exactly the widening alg1 gap in the table.

## Figures
- `fig1_size_vs_density.png` — |D| vs density, faceted by k (log y). All methods collapse
  toward the best-known curve as density rises.
- `fig2_gap_vs_density.png` — additive gap above best-known; cleaner than ratios with
  denominators of 4–5.
- `fig3_p1_sensitivity.png` — raw alg2/alg3 across p1 (alg3 flat, alg2 a lottery).
- `fig4_ilp_reliability.png` — ILP − best-known vs density: where CBC times out above the
  optimum (positive bars, all at low density).

## Caveats / next steps
1. One graph per density, one draw per cell → **add replicate graphs + multiple runs**
   for error bars before any claim about variance.
2. For a trustworthy exact baseline at low density, log CBC **status + bound**, use
   `value(x) > 0.5`, and take `min(ILP, greedy)` as "best exact-ish".
3. The interesting structural levers (clustering at fixed degree; heavy-tailed degrees)
   live in the **controlled-wiring** and **Configuration-Model (n=50)** datasets — this
   ER set is the no-structure control.
