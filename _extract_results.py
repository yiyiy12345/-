"""Extract Pareto results from checkpoint and export."""
import os, sys, pickle, logging
os.environ['HTTP_PROXY'] = os.environ['HTTPS_PROXY'] = ''
sys.path.insert(0, r'C:\Users\Administrator\Desktop\building-opt')
logging.basicConfig(level=logging.WARNING)

import numpy as np
from src.utils.config import load_config
from src.optimization.problem import build_variable_values

config = load_config(r'C:\Users\Administrator\Desktop\building-opt\config.json')
span_vals, cat_vals = build_variable_values(config.variables)

import glob
checkpoint_files = sorted(glob.glob('checkpoint_gen_*.pkl'))
if not checkpoint_files:
    print("No checkpoint files found!")
    sys.exit(1)
# Use the latest generation with valid pop (skip gen_final if present)
with open(checkpoint_files[-1], 'rb') as f:
    algo = pickle.load(f)

pop = algo.pop
F_raw = pop.get('F')
X_raw = pop.get('X')

# Filter feasible (no NaN in F)
feasible_mask = ~np.any(np.isnan(F_raw), axis=1) if F_raw is not None else np.ones(len(pop), dtype=bool)
F = F_raw[feasible_mask]
X = X_raw[feasible_mask]

# Map indices to real values
X_real = np.zeros_like(X, dtype=float)
for i in range(len(X)):
    s_idx = int(round(X[i, 0]))
    c_idx = int(round(X[i, 1]))
    s_idx = max(0, min(s_idx, len(span_vals) - 1))
    c_idx = max(0, min(c_idx, len(cat_vals) - 1))
    X_real[i, 0] = span_vals[s_idx]
    X_real[i, 1] = cat_vals[c_idx]

print(f'Population: {len(pop)} (feasible: {len(F)})')
print()
print('All feasible solutions:')
for i in range(len(F)):
    print(f'  [{i:>2}] span={X_real[i,0]:.1f} cat={X_real[i,1]:.1f} CV={F[i,0]:.6f} wind={F[i,1]:.1f}')

# Sort by first objective
idx = np.argsort(F[:, 0])
F_sorted = F[idx]
X_sorted = X[idx]
X_real_sorted = X_real[idx]

print(f'\nSorted by CV:')
for i in range(len(F_sorted)):
    print(f'  [{i:>2}] span={X_real_sorted[i,0]:.1f} cat={X_real_sorted[i,1]:.1f} CV={F_sorted[i,0]:.6f} wind={F_sorted[i,1]:.1f}')

# Quick re-export
from src.optimization.runner import ParetoResults

results = ParetoResults(
    X=X_sorted,
    X_real=X_real_sorted,
    F=F_sorted,
    population=pop,
)

os.makedirs('output', exist_ok=True)

from src.output.report import export_csv, export_summary
from src.output.export import export_top_solutions_3dm

export_csv(results, config, 'output/optimization_results_gen15.csv')
print('\nCSV exported')

export_summary(results, config, 'output/optimization_summary_gen15.txt',
    n_evaluations=400, elapsed_time=974.0)
print('Summary exported')

from src.output.visualization import plot_pareto_front, plot_variable_space
try:
    plot_pareto_front(F_sorted, 'output/pareto_front_gen15.png', X_real=X_real_sorted)
    plot_variable_space(X_real_sorted, F_sorted, 'output/variable_space_gen15.png')
    print('Plots generated')
except Exception as e:
    print(f'Plot error (expected on headless): {e}')

top_k = min(config.output.pareto_front_size, max(len(F_sorted), 1))
export_top_solutions_3dm(results, config, 'output/solutions_3dm_gen15', top_k=top_k)
print(f'3DM exported ({top_k} solutions)')

print('\nALL EXPORTS COMPLETE')
