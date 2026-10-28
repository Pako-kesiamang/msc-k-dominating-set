import random
import networkx as nx
import matplotlib.pyplot as plt

from utils import compute_p, is_k_dominating


def randomized_k_dominating_set(graph, k):
    p = compute_p(graph, k)

    A = set()
    for v in graph.nodes():
        if random.random() < p:
            A.add(v)

    B = set()
    for v in graph.nodes():
        if v not in A:
            if len(set(graph.neighbors(v)).intersection(A)) < k:
                B.add(v)

    D = A.union(B)
    return D


if __name__ == "__main__":
    k = 2

 
