import math
import pulp


def build_kdominating_set_model(demand_points, facility_sites, coverage_sets, k=1):
    """
    Minimum k-dominating set as a 0-1 integer linear program.

        minimise   sum_v x_v
        s.t.       k*x_i + sum_{j in N(i)} x_j  >=  k      for every node i
                   x_v in {0, 1}

    coverage_sets[i] : the in-range sites for i (closed -- contains i when i is a site).
                       For adjacency k-domination this is the closed neighbourhood.
                       Pass build_coverage_sets(..., max_distance=1) for that, or just
                       call kdominating_set(G, k) below, which builds it for you.
    Returns (model, selected).
    """
    model = pulp.LpProblem("k_dominating_set", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("x", facility_sites, lowBound=0, upBound=1, cat="Binary")

    # objective: minimise the size of the dominating set
    model += pulp.lpSum(x[j] for j in facility_sites)

    # every node must be k-dominated:  k*x_i + sum_{in-range j != i} x_j >= k
    facility_set = set(facility_sites)
    for i in demand_points:
        others = [j for j in coverage_sets[i] if j != i]
        self_term = k * x[i] if i in facility_set else 0
        model += self_term + pulp.lpSum(x[j] for j in others) >= k

    model.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=600))
    selected = [j for j in facility_sites if pulp.value(x[j]) == 1]
    return model, selected


def kdominating_set(G, k=1):
    """
    Exact minimum k-dominating set of a NetworkX graph G (adjacency, full domination).
    Returns the list of chosen nodes; use len(...) for the size.

    Drop-in next to your other algorithms:
        ilp_size = len(kdominating_set(G, k))
    """
    V = list(G.nodes())
    coverage_sets = {v: {v} | set(G.neighbors(v)) for v in V}   # closed neighbourhood
    _, selected = build_kdominating_set_model(V, V, coverage_sets, k=k)
    return selected
