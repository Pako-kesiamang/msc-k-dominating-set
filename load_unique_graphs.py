"""
Load the unique graphs saved by generate_all_graphs_fast.py -- no regeneration.

Reads graph_structure.csv and rebuilds every graph instantly from its graph6
code (the canonical code column we saved). Enumeration never has to run again.

Two ways to use it:

1) FROM OTHER SCRIPTS -- e.g. to run the k-domination algorithms on every
   unique graph later:

       from load_unique_graphs import load_graphs

       for row, G in load_graphs('all_graphs_n8/graph_structure.csv'):
           # row = dict of that graph's CSV columns (graph_id, edges, ...)
           # G   = the reconstructed networkx Graph
           D, p = probabilistic_k_dom(G, k=2)

2) FROM THE COMMAND LINE -- to plot the graphs again whenever you want:

       python load_unique_graphs.py                       summary of the CSV
       python load_unique_graphs.py n8_g000123            plot one graph by id
       python load_unique_graphs.py n8_g000123 n8_g000200 plot several ids
       python load_unique_graphs.py --edges 12            plot all with m=12
       python load_unique_graphs.py --all                 plot everything
       ... add --save to write PNGs to <csv folder>/plots/ instead of
       opening windows (recommended for large sets).
"""

import sys
import math
from pathlib import Path

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Default: newest all_graphs_n*/graph_structure.csv in the current folder.
DEFAULT_CSV = None
PER_FIGURE = 100          # graphs per plotted page (10 x 10)


# ──────────────────────────────────────────────────────────────────────────────
# Loading (this is the part algorithm scripts import)
# ──────────────────────────────────────────────────────────────────────────────

def find_default_csv():
    candidates = sorted(Path('.').glob('all_graphs_n*/graph_structure.csv'))
    if not candidates:
        raise FileNotFoundError(
            "No all_graphs_n*/graph_structure.csv found. "
            "Run generate_all_graphs_fast.py first, or pass --csv <path>."
        )
    return candidates[-1]


def graph_from_g6(code):
    """Rebuild the exact graph from its graph6 code."""
    return nx.from_graph6_bytes(code.strip().encode())


def load_dataframe(csv_path=None):
    csv_path = Path(csv_path) if csv_path else find_default_csv()
    return pd.read_csv(csv_path), csv_path


def load_graphs(csv_path=None):
    """Yield (row_dict, Graph) for every unique graph in the CSV."""
    df, _ = load_dataframe(csv_path)
    for row in df.to_dict('records'):
        yield row, graph_from_g6(row['graph6'])


# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_set(records, title, save_dir=None, tag='graphs'):
    """Plot a list of (row, G) in paged grids of PER_FIGURE per figure."""
    pages = [records[i:i + PER_FIGURE] for i in range(0, len(records), PER_FIGURE)]
    for pno, page in enumerate(pages, start=1):
        k = math.ceil(math.sqrt(len(page)))
        fig = plt.figure(figsize=(min(2.2 * k, 22), min(2.2 * k, 22)))
        fig.patch.set_facecolor('white')
        fig.suptitle(f'{title}  (page {pno}/{len(pages)})', fontsize=12)
        for i, (row, G) in enumerate(page):
            ax = plt.subplot(k, k, i + 1)
            nx.draw_kamada_kawai(G, ax=ax, node_size=30, width=0.7)
            ax.set_title(f"{row['graph_id']}\nm={row['actual_edges']}", fontsize=6)
        plt.tight_layout()
        if save_dir:
            out = Path(save_dir) / f'{tag}_page{pno:03d}.png'
            plt.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f'saved {out}')
    if not save_dir:
        plt.show()


def summarize(df, csv_path):
    print(f'\n{csv_path}: {len(df)} unique graphs, n={df["n_parameter"].iloc[0]}')
    counts = df.groupby('actual_edges').size()
    print('\nGraphs per edge count:')
    for m, c in counts.items():
        print(f'  m={m:>2}: {c:>6}')
    print('\nExamples:')
    print('  python load_unique_graphs.py ' + df['graph_id'].iloc[0])
    print('  python load_unique_graphs.py --edges '
          + str(int(df['actual_edges'].median())))
    print('  python load_unique_graphs.py --all --save')


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main(argv):
    args = list(argv)
    save = '--save' in args
    if save:
        args.remove('--save')

    csv_path = None
    if '--csv' in args:
        i = args.index('--csv')
        csv_path = args[i + 1]
        del args[i:i + 2]

    df, csv_path = load_dataframe(csv_path)
    save_dir = None
    if save:
        save_dir = Path(csv_path).parent / 'plots'
        save_dir.mkdir(exist_ok=True)

    if not args:                                   # summary only
        summarize(df, csv_path)
        return

    if args[0] == '--all':
        sub = df
        title, tag = f'All {len(sub)} unique graphs', 'all'
    elif args[0] == '--edges':
        m = int(args[1])
        sub = df[df['actual_edges'] == m]
        title, tag = f'{len(sub)} unique graphs with m={m} edges', f'm{m:02d}'
    else:                                          # explicit graph ids
        sub = df[df['graph_id'].isin(args)]
        missing = set(args) - set(sub['graph_id'])
        if missing:
            print(f'Not found: {sorted(missing)}')
        title, tag = ', '.join(sub['graph_id']), 'selected'

    if sub.empty:
        print('Nothing matched.')
        return

    if len(sub) > 500 and not save:
        print(f'{len(sub)} graphs = {math.ceil(len(sub)/PER_FIGURE)} windows. '
              f'Use --save to write PNGs instead.')
        return

    records = [(row, graph_from_g6(row['graph6'])) for row in sub.to_dict('records')]
    plot_set(records, title, save_dir=save_dir, tag=tag)


if __name__ == '__main__':
    main(sys.argv[1:])
