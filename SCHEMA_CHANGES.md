# Dataset schema upgrade — new columns

Implements the 10 requested columns across a two-table design:
**Dataset 1 (graphs)** = the `*_metadata.csv`, **Dataset 2 (runs)** = a new long
file `*_runs.csv` (one row per heuristic execution), joined on `graph_id`.

## Where each column comes from

| column | table | source / how |
|---|---|---|
| `graph_seed` | graphs | **recovered** for existing Erdős by replaying the `SEED=42` stream (exact, 0 discards); recorded natively by the fixed generator |
| `degree_skewness` | graphs | Fisher–Pearson skew of the degree sequence |
| `component_count` | graphs | `nx.number_connected_components` (=1 for E/C — forced connected) |
| `run_seed` | runs | per-call CRC seed (`seed_for`); blank for deterministic greedy |
| `algorithm_runtime` | runs | `time.perf_counter` around each call |
| `algorithm_iterations` | runs | greedy = #picks (= size from ∅); alg1–3 = 1 (see note) |
| `feasible` | runs | `is_k_dominating` on the returned set |
| `algorithm_family` | runs | `deterministic` (greedy) / `randomized` (alg1–3) |
| `ilp_status` | runs | from `model.sol_status`, **not** `LpStatus` (see note) |
| `ilp_runtime` | runs | wall time of the CBC solve |

ILP is carried as **reference columns** per `(graph_id, k)` — `ilp_D_size`,
`ilp_status`, `ilp_runtime`, `ilp_feasible` — not as a heuristic row, because
`algorithm_family` is about deterministic vs randomized heuristics.

## Two decisions you should know

1. **`ilp_status` reads `sol_status`, not `LpStatus`.** Verified empirically:
   when CBC stops on the time limit with a suboptimal incumbent it still reports
   `LpStatus = "Optimal"`. `sol_status` tells them apart:
   `1 Optimal (proven) · 2 Feasible (incumbent) · 0 NoSolution · -1 Infeasible`.
   ILP selection also switched from `value(x)==1` to `value(x)>0.5`, and
   `ilp_feasible` re-validates the returned set (the old `==1` once logged `0`).

2. **`algorithm_iterations` carries no information here** — it is 1 for the
   one-shot randomized algorithms and equals `solution_size` for greedy (started
   from ∅). Kept because the schema asks for it; don't read anything into it.

## Files

- `graph_generation_erdos.ipynb` — **fixed** (cell 2 had a `SyntaxError` and would
  not regenerate) and now emits `graph_seed`, `degree_skewness`, `component_count`.
  RNG stream unchanged → regenerating reproduces the identical graphs.
- `run_kdom_long.py` — the instrumented long-format runner → `data/<Model>/<TAG>_runs.csv`.
  Config at top. `NUM_RUNS=5` for real replication. Resumable, flushes every row.
- `upgrade_metadata.py` — back-fills the 3 graph columns onto the existing
  `E_metadata.csv` without regenerating (graph_seed instant; skewness reads graphs).

## ⚠ ILP is the bottleneck at n=1000
CBC cannot reliably solve 1000-vertex instances in 600 s — your previous run
finished only 10 of 50 graphs, and a 20 s probe returns `NoSolution`. Options for
the re-run:
- Run **heuristics only** (`RUN_ILP=False`) — fast — and use **greedy as the
  reference** (we proved greedy ≤ the ILP incumbent on the sparse graphs anyway).
- Or keep ILP but lower `ILP_TIME` (e.g. 120 s), accepting `Feasible` status, and
  run it as a separate resumable overnight pass.
- `ilp_status` now makes "proven optimal" vs "timed-out incumbent" explicit, so
  mixed results are at least labelled honestly.

## Config Model (tag C)
`graph_seed` is **not** replay-recoverable the same way (different generator). Add
it natively in `Configurationmodel.ipynb` the same way, and run `run_kdom_long.py`
with `MODEL_DIR="data/Configuration Model"`, `TAG="C"` (n=50 → ILP is fast there).
