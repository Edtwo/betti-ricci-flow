# Supplementary Code and Results: BP-CFRF

**Betti-Preserving Cellular Forman-Ricci Flow: Mitigating Over-Squashing on Regular Cell Complexes**  
ICAIS 2026 — Track 2 (Young Scientist Track)

---

## Directory Structure

```text
supp/
├── src/
│   ├── __init__.py
│   ├── cell_complex.py     # Regular 2-cell complex data structures, Hodge operators, benchmarks
│   ├── curvature.py        # Weighted Augmented Cellular Forman-Ricci Curvature (AFRC)
│   ├── ricci_flow.py       # BP-CFRF surgery and curvature flow algorithm
│   ├── models.py           # CWN, GCN, GIN models and cellular message passing
│   └── metrics.py          # Effective resistance, Hodge Laplacian spectral gap, Jacobian sensitivity
├── results/
│   ├── benchmark_results.json        # Raw data for Table 1 (Ablations & Pareto analysis)
│   └── neighbors_match_results.json  # Raw data for Table 2 (NeighborsMatch 5-seed results)
├── figures/
│   ├── fig_results.pdf     # Figure 1: Resistance dissipation and Hodge spectral gap expansion
│   └── fig_results.png
├── test_suite.py           # Verification of Theorems & reproducing Table 1 ablations
├── run_neighbors_match.py  # Script to run 5-seed NeighborsMatch benchmark (Table 2)
├── visualize.py            # Figure generation script
├── inspect_conductance.py  # Conductance regularization inspection script
└── requirements.txt        # Python package dependencies
```

---

## Installation & Setup

Requirements: Python 3.9+ with PyTorch, NumPy, SciPy, NetworkX, and Matplotlib.

```bash
pip install -r requirements.txt
```

---

## Reproducing Paper Results

### 1. Mathematical Verification & Table 1 (Ablation Analysis)
To verify Betti number invariance ($\Delta\beta=0$), Rayleigh monotonicity ($\Delta R_{\mathrm{tot}} < 0$), and regenerate `results/benchmark_results.json` (Table 1):
```bash
python test_suite.py
```

### 2. Table 2 (NeighborsMatch Benchmark)
To run or evaluate the full multi-hop NeighborsMatch benchmark across 5 seeds:
```bash
python run_neighbors_match.py
```

### 3. Figure 1 Generation
To re-generate the figures from raw benchmark results:
```bash
python visualize.py
```

### 4. Conductance Growth Check
To verify total conductance scaling across surgery steps:
```bash
python inspect_conductance.py
```
