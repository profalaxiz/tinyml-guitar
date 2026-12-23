from pathlib import Path
import csv
import json
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'Results' / 'Final'
OUT.mkdir(parents=True, exist_ok=True)
with (ROOT / 'Results' / 'Test' / 'test_summary.json').open() as f:
    test = json.load(f)['models']

ids = ['M1', 'M2', 'M3', 'M4']
labels = ['M1\nFP32', 'M2\nINT8', 'M3\nPruned FP32', 'M4\nPruned INT8']
latency = [42.66, 19.26, 40.49, 19.26]
flash = [14492, 7108, 14492, 7108]
ram = [9408, 3656, 9408, 3656]
payload = [2732, 764, 2732, 764]
zeros = [0, 4, 330, 330]
val_acc = [76.19, 75.76, 76.19, 74.03]
accuracy = [100 * test[m]['accuracy'] for m in ids]

with (OUT / 'final_comparison.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['model', 'name', 'validation_accuracy_percent', 'test_accuracy_percent', 'test_macro_f1', 'test_correct', 'zero_weights', 'weight_sparsity_percent', 'parameter_payload_bytes', 'benchmark_flash_bytes', 'benchmark_ram_bytes', 'mean_simulated_latency_ms', 'speedup_vs_m1'])
    for i, m in enumerate(ids):
        writer.writerow([m, test[m]['name'], val_acc[i], round(accuracy[i], 4), round(test[m]['macro_f1'], 6), test[m]['correct'], zeros[i], round(zeros[i]/660*100, 4), payload[i], flash[i], ram[i], latency[i], round(latency[0]/latency[i], 4)])

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(labels, latency)
ax.bar_label(bars, fmt='%.2f ms', padding=4)
ax.set(ylabel='Mean inference latency (ms)', title='Simulated STM32 inference latency', ylim=(0, 50))
ax.grid(axis='y', alpha=.2)
fig.tight_layout()
fig.savefig(OUT / 'latency_comparison.png', dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(4)
a = ax.bar(x-.19, np.array(flash)/1024, .38, label='Flash')
b = ax.bar(x+.19, np.array(ram)/1024, .38, label='Allocated SRAM')
ax.bar_label(a, fmt='%.2f', padding=3)
ax.bar_label(b, fmt='%.2f', padding=3)
ax.set(xticks=x, xticklabels=labels, ylabel='Memory (KiB)', title='Benchmark firmware memory footprint', ylim=(0, 17))
ax.legend()
ax.grid(axis='y', alpha=.2)
fig.tight_layout()
fig.savefig(OUT / 'memory_comparison.png', dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(latency, accuracy, s=80)
for i in [0, 1, 2]:
    name = 'M2 / M4' if i == 1 else ids[i]
    ax.annotate(name, (latency[i], accuracy[i]), xytext=(8, 8), textcoords='offset points')
ax.set(xlabel='Mean simulated inference latency (ms)', ylabel='Held-out test accuracy (%)', title='Accuracy–latency trade-off', xlim=(15, 48), ylim=(74, 79))
ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(OUT / 'accuracy_latency_tradeoff.png', dpi=200)
plt.close(fig)
print('Final comparison files saved to:', OUT)
