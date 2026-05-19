import math
import random
import networkx as nx


def compute_p(graph, k):
    delta = int(sum(dict(graph.degree()).values()) / len(graph.nodes()))
    print('delta:', delta)
    delta_0 = delta - k + 1
    b_k_minus_1 = math.comb(delta, k - 1)
    p = 1 - 1 / (pow((b_k_minus_1 * (1 + delta_0)), (1 / delta_0)))
    print('Probability:', p)
    return p


def is_k_dominating(graph, D, k):
    for v in graph:
        if v not in D:
            count = sum(1 for neighbor in graph[v] if neighbor in D)
            if count < k:
                return False
    return True
