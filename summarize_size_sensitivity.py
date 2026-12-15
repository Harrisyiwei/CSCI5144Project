"""Reproduce publication-friendly plots from completed size-seed CSV outputs."""
from collections import defaultdict
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'results' / 'size_sensitivity'

def main():
    with (OUT / 'size_seed_window_results.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    by_window = defaultdict(list)
    for row in rows:
        by_window[row['window']].append(float(row['rf_saving_vs_ewma_pct']))
    labels = [k[:4] + ('-H1' if k[5:7] == '01' else '-H2') for k in by_window]
    values = list(by_window.values())
    fig, ax = plt.subplots(figsize=(10.5, 4.8), layout='constrained')
    ax.axhline(0, linewidth=1)
    ax.boxplot(values, showfliers=False, widths=.55)
    for i, series in enumerate(values, 1):
        ax.scatter([i]*len(series), series, s=16, alpha=.8)
    ax.set_xticks(range(1, len(labels)+1), labels)
    ax.set_ylabel('RF saving vs EWMA (%)')
    ax.set_title('CLUE size-assignment sensitivity: five independent IBM size seeds')
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT / 'size_seed_rf_vs_ewma.png', dpi=180)
    plt.close(fig)
    print(OUT / 'size_seed_rf_vs_ewma.png')

if __name__ == '__main__': main()
