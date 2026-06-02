import math
import random
from itertools import combinations


def compute_p(Gx, k):
    """
    p = 1 - 1 / ( C(delta, k-1) * (1 + delta_0) ) ^ (1 / delta_0)
    where delta   = average degree (integer)
          delta_0 = delta - k + 1
    """
    delta   = int(sum(dict(Gx.degree()).values()) / len(Gx.nodes()))
    delta_0 = delta - k + 1

    if delta_0 <= 0:
        return 0.99

    b_k1 = math.comb(delta, min(k - 1, delta))
    base = b_k1 * (1 + delta_0)
    if base <= 0:
        return 0.99

    p = 1.0 - 1.0 / (base ** (1.0 / delta_0))
    print(f"  delta (avg): {delta}  |  delta_0: {delta_0}  |  p: {p:.4f}")
    return max(0.01,      min(p, 0.99))


def probabilistic_k_dom(Gx, k, p=None, seed=None):
    """Algorithm 3: Randomized k-dominating set."""
    if seed is not None:
        random.seed(seed)
    if p is None:
        p = compute_p(Gx, k)

    nodes = list(Gx.nodes())

    # Step 2: random candidate set A
    A = {v for v in nodes if random.random() < p}

    # Step 3: repair set B — vertices with fewer than k neighbours in A
    B = {
        v for v in nodes
        if v not in A and sum(1 for nbr in Gx.neighbors(v) if nbr in A) < k
    }

    return A | B, p


def compute_p2(delta, k):
    """p2 = 1 - 1 / ( C(delta, k-1) * (1+delta) ) ^ (1 / (delta - k + 1))"""
    exp = delta - k + 1
    if exp <= 0:
        return 0.99
    b_k1 = math.comb(delta, min(k - 1, delta))
    base = b_k1 * (1 + delta)
    if base <= 0:
        return 0.99
    p2 = 1.0 - 1.0 / (base ** (1.0 / exp))
    return max(0.01, min(p2, 0.99))


def improved_probabilistic_k_dom(Gx, k, p1=None, seed=None):
    """
    Improved Probabilistic Algorithm for k-dominating sets.

    p1 : inclusion probability for Stage 1 (user-controlled).
         Defaults to ln(delta)/delta if not provided.
    p2 : computed from C(delta, k-1) and delta — not user-controlled.
    """
    if seed is not None:
        random.seed(seed)

    degrees = [d for _, d in Gx.degree()]
    delta   = max(min(degrees), 1)
    nodes   = list(Gx.nodes())

    # Step 1: p1 — user supplies this, fallback to ln(delta)/delta
    if p1 is None:
        p1 = math.log(delta) / delta
    p1 = max(0.01, min(p1, 0.99))

    # Step 2: build A1 — each vertex included independently with prob p1
    A1 = {v for v in nodes if random.random() < p1}

    # Step 3: p2 — computed from graph structure
    p2 = compute_p2(delta, k)

    # Step 4: build A2 — subsample A1 with prob p2
    A2 = {v for v in A1 if random.random() < p2}

    # Step 5: repair set B — vertices in V \ A2 with fewer than k neighbours in A2
    B = {
        v for v in nodes
        if v not in A2 and sum(1 for nbr in Gx.neighbors(v) if nbr in A2) < k
    }

    # Step 6: D = A2 ∪ B
    D = A2 | B
    return D, p1, p2


def is_k_dominating(Gx, D, k):
    D = set(D)
    for v in Gx.nodes():
        if v in D:
            continue
        if sum(1 for nbr in Gx.neighbors(v) if nbr in D) < k:
            return False
    return True


def exact_min_k_dom(Gx, k):
    """Brute-force exact minimum k-dominating set (small graphs only)."""
    nodes = list(Gx.nodes())
    for r in range(1, len(nodes) + 1):
        for subset in combinations(nodes, r):
            if is_k_dominating(Gx, set(subset), k):
                return set(subset)
    return None
