"""
Instrumented long-format k-domination runner  (Dataset 2 producer).

One row per HEURISTIC execution (alg1, alg2, alg3, greedy).  The exact solver
(ILP) is carried as REFERENCE columns per (graph, k): ilp_D_size / ilp_status /
ilp_runtime / ilp_feasible -- it is not a heuristic row, matching the user's
schema (algorithm_family distinguishes deterministic vs randomized heuristics).

New columns vs the old wide file
  graph_id, k, algorithm, algorithm_family, p1,
  run_index, run_seed,
  solution_size, feasible,
  algorithm_runtime, algorithm_iterations,
  ilp_D_size, ilp_status, ilp_runtime, ilp_feasible,
  fink_jacobson_bound

Notes decided from empirical checks (see chat):
  * ilp_status is read from model.sol_status, NOT LpStatus -- CBC reports
    LpStatus='Optimal' even when it stops on the time limit with a suboptimal
    incumbent.  sol_status: 1=Optimal(proven) 2=Feasible(incumbent) 0=NoSolution
    -1=Infeasible -2=Unbounded.
  * ILP selection uses value(x) > 0.5 (the old `== 1` dropped near-integral vars
    and once logged an empty set).  ilp_feasible re-validates the returned set.
  * algorithm_iterations is 1 for alg1-3 (single construction pass) and equals
    solution_size for greedy (started from the empty set).  It carries no extra
    information here; kept because the schema asks for it.
  * Resumable: completed (graph_id, k) blocks are skipped; every row is flushed.

Config at top.  Run:  python run_kdom_long.py
"""
import csv
import math
import random
import time
import zlib
from pathlib import Path

import networkx as nx
import numpy as np
import pulp

# ----------------------------- CONFIG ---------------------------------
MODEL_DIR   = Path("data/Erdos")      # data/"Configuration Model" for tag C
TAG         = "E"
K_VALUES    = [1, 2, 3, 4]
P1_VALUES   = [round(0.1 * i, 1) for i in range(1, 10)]   # 0.1 .. 0.9
NUM_RUNS    = 5          # replicate randomized algs this many times (was 1)
RUN_ILP     = True
ILP_TIME    = 600        # seconds per (graph,k) ILP solve
LIMIT       = 50         # first N graphs; None for all
MASTER_SEED = 20260601

METADATA_CSV = MODEL_DIR / f"{TAG}_metadata.csv"
OUT_CSV      = MODEL_DIR / f"{TAG}_runs.csv"          # new long file

# sol_status -> human label
SOL = {1: "Optimal", 2: "Feasible", 0: "NoSolution", -1: "Infeasible", -2: "Unbounded"}

# ----------------------- algorithms (verbatim bodies) -----------------
def compute_p(graph, k):
    n = graph.number_of_nodes()
    if n == 0:
        return 1.0
    delta = int(sum(dict(graph.degree()).values()) / n)
    delta_0 = delta - k + 1
    if delta_0 <= 0 or delta < k - 1:
        return 1.0
    b = math.comb(delta, k - 1)
    if b == 0:
        return 1.0
    return 1 - 1 / (pow((b * (1 + delta_0)), (1 / delta_0)))

def alg1_randomized(graph, k):                      # one-shot randomized
    p = compute_p(graph, k)
    A = {v for v in graph.nodes() if random.random() < p}
    B = {v for v in graph.nodes()
         if v not in A and len(set(graph.neighbors(v)) & A) < k}
    return A | B

def alg2_two_stage_static(graph, k, p1):
    p2 = compute_p(graph, k)
    A1 = {v for v in graph.nodes() if random.random() < p1}
    A2 = {v for v in A1 if random.random() < p2}
    B = {v for v in graph.nodes()
         if v not in A2 and len(set(graph.neighbors(v)) & A2) < k}
    return A2 | B

def alg3_two_stage_sequential(graph, k, p1):
    p2 = compute_p(graph, k)
    A1 = {v for v in graph.nodes() if random.random() < p1}
    A2 = {v for v in A1 if random.random() < p2}
    for v in graph.nodes():
        if v not in A2 and len(set(graph.neighbors(v)) & A2) < k:
            A2.add(v)
    return A2

def greedy_counted(G, k):
    """Greedy from empty set; returns (D, iterations) where iterations = #picks."""
    D, it = set(), 0
    while any(len(set(G.neighbors(v)) & D) < k for v in G.nodes() if v not in D):
        U = {u for u in G.nodes() if u not in D and len(set(G.neighbors(u)) & D) < k}
        u = max((v for v in G.nodes() if v not in D),
                key=lambda v: len(set(G.neighbors(v)) & U))
        D.add(u); it += 1
    return D, it

def load_graph(path):
    """Read a graph by extension (.graphml or .edgelist), relabel nodes to ints."""
    p = str(path)
    if p.endswith(".edgelist"):
        G = nx.read_edgelist(path, nodetype=int)
    else:
        G = nx.read_graphml(path)
    return nx.convert_node_labels_to_integers(G)

def is_k_dominating(G, D, k):
    D = set(D)
    return all(len(set(G.neighbors(v)) & D) >= k for v in G.nodes() if v not in D)

def fink_jacobson(G, k):
    n = G.number_of_nodes()
    return k * n / (k + max(dict(G.degree()).values()))

def solve_ilp(G, k, time_limit):
    V = list(G.nodes())
    cov = {v: {v} | set(G.neighbors(v)) for v in V}
    m = pulp.LpProblem("kdom", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("x", V, cat="Binary")
    m += pulp.lpSum(x[j] for j in V)
    fs = set(V)
    for i in V:
        others = [j for j in cov[i] if j != i]
        m += (k * x[i] if i in fs else 0) + pulp.lpSum(x[j] for j in others) >= k
    t = time.perf_counter()
    m.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    dt = time.perf_counter() - t
    sel = {j for j in V if (pulp.value(x[j]) or 0) > 0.5}
    status = SOL.get(getattr(m, "sol_status", None), f"raw={getattr(m,'sol_status','?')}")
    return sel, status, dt

# --------------------------- seeding ----------------------------------
def seed_for(gid, k, tag, p1=0.0, run=0):
    return zlib.crc32(f"{MASTER_SEED}|{gid}|{k}|{tag}|{p1}|{run}".encode())

# ------------------------------ main ----------------------------------
FIELDS = ["graph_id", "k", "algorithm", "algorithm_family", "p1",
          "run_index", "run_seed", "solution_size", "feasible",
          "algorithm_runtime", "algorithm_iterations",
          "ilp_D_size", "ilp_status", "ilp_runtime", "ilp_feasible",
          "fink_jacobson_bound"]

def already_done():
    """Return set of (graph_id,k) blocks already in OUT_CSV, for resuming."""
    done = set()
    if OUT_CSV.exists():
        import pandas as pd
        try:
            d = pd.read_csv(OUT_CSV, usecols=["graph_id", "k"])
            done = set(map(tuple, d.drop_duplicates().values))
        except Exception:
            pass
    return done

def main():
    import pandas as pd
    meta = pd.read_csv(METADATA_CSV)
    if LIMIT:
        meta = meta.head(LIMIT)
    done = already_done()
    new_file = not OUT_CSV.exists()
    f = open(OUT_CSV, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader(); f.flush()

    t0 = time.time()
    for gi, m in enumerate(meta.to_dict("records"), 1):
        gid = m["graph_id"]
        G = load_graph(MODEL_DIR / m["file"])
        print(f"[{gi}/{len(meta)}] {gid}  n={G.number_of_nodes()} m={G.number_of_edges()}",
              flush=True)
        for k in K_VALUES:
            if (gid, k) in done:
                print(f"    k={k} skip (done)", flush=True); continue
            fj = fink_jacobson(G, k)

            if RUN_ILP:
                ilp_set, ilp_status, ilp_rt = solve_ilp(G, k, ILP_TIME)
                ilp_size = len(ilp_set)
                ilp_feas = is_k_dominating(G, ilp_set, k)
            else:
                ilp_size = ilp_status = ilp_rt = ilp_feas = ""

            ref = dict(ilp_D_size=ilp_size, ilp_status=ilp_status,
                       ilp_runtime=ilp_rt, ilp_feasible=ilp_feas,
                       fink_jacobson_bound=fj)

            def emit(algorithm, family, p1, run_index, run_seed, D, iters, rt):
                w.writerow({"graph_id": gid, "k": k, "algorithm": algorithm,
                    "algorithm_family": family, "p1": p1,
                    "run_index": run_index, "run_seed": run_seed,
                    "solution_size": len(D), "feasible": is_k_dominating(G, D, k),
                    "algorithm_runtime": round(rt, 6), "algorithm_iterations": iters,
                    **ref}); f.flush()

            # ---- greedy: deterministic, one run, no p1 ----
            t = time.perf_counter(); D, it = greedy_counted(G, k); rt = time.perf_counter() - t
            emit("greedy", "deterministic", "", 0, "", D, it, rt)

            # ---- alg1: randomized, no p1 ----
            for r in range(NUM_RUNS):
                s = seed_for(gid, k, "a1", run=r); random.seed(s)
                t = time.perf_counter(); D = alg1_randomized(G, k); rt = time.perf_counter() - t
                emit("alg1", "randomized", "", r, s, D, 1, rt)

            # ---- alg2 / alg3: randomized, over p1 ----
            for p1 in P1_VALUES:
                for r in range(NUM_RUNS):
                    s2 = seed_for(gid, k, "a2", p1, r); random.seed(s2)
                    t = time.perf_counter(); D = alg2_two_stage_static(G, k, p1); rt = time.perf_counter() - t
                    emit("alg2", "randomized", p1, r, s2, D, 1, rt)
                    s3 = seed_for(gid, k, "a3", p1, r); random.seed(s3)
                    t = time.perf_counter(); D = alg3_two_stage_sequential(G, k, p1); rt = time.perf_counter() - t
                    emit("alg3", "randomized", p1, r, s3, D, 1, rt)
            print(f"    k={k} done  ilp={ilp_size} ({ilp_status})", flush=True)

    f.close()
    print(f"\nDONE in {(time.time()-t0)/60:.1f} min -> {OUT_CSV}", flush=True)

if __name__ == "__main__":
    main()
