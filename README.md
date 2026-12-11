# Betti-Preserving Cellular Forman-Ricci Flow (BP-CFRF)

Code, results and LaTeX sources for **Betti-Preserving Cellular Forman-Ricci Flow**, a rewiring method that reduces over-squashing in message passing on 2-dimensional cell complexes without changing their topology.

**Core idea**
- **Problem:** graph rewiring adds edges to remove bottlenecks, but on a cell complex every new edge creates a new 1-cycle and changes the first Betti number $\beta_1$.
- **Solution:** find bottleneck edges with weighted augmented Forman-Ricci curvature, add 2-hop shortcuts that are filled in with 2-cells, then reweight edges with a curvature-driven flow.
- **Result:** every surgery step keeps $\Delta\beta_0=\Delta\beta_1=\Delta\beta_2=0$ and lowers total effective resistance. On synthetic bottleneck complexes, total effective resistance drops 44-69% and the Hodge 1-Laplacian spectral gap grows 2.9-4.8x.

## Layout

| Path | Purpose |
|---|---|
| `src/cell_complex.py` | `CellComplex` (vertices, edges, 2-cells, boundary operators, Hodge Laplacians, Betti numbers) and the Barbell, Ring-of-Cliques and Tree-Cycle benchmark builders |
| `src/curvature.py` | Forman-Ricci curvature for edges and cells |
| `src/ricci_flow.py` | Continuous Forman-Ricci flow and the Betti-preserving surgery (BP-CFRF) |
| `src/metrics.py` | Effective resistance, Hodge spectral gap and Jacobian sensitivity |
| `src/models.py` | GCN, GAT, GIN and cellular neural network baselines |
| `test_suite.py` | Main benchmark: runs every method on every complex, writes `results/benchmark_results.json` |
| `run_neighbors_match.py` | NeighborsMatch experiment on Barbell complexes, writes `results/neighbors_match_results.json` |
| `visualize.py` | Builds `figures/fig_results.{pdf,png}` from the benchmark results |
| `inspect_conductance.py` | Diagnostic: total conductance (sum of edge weights) before and after the flow |
| `build_guides.py` | Splits `complete_mathematics_guide.tex` into the role-specific math guides |
| `main.tex`, `references.bib` | Paper source (`main.pdf` is the compiled version) |
| `research_proposal.md` | Original research proposal |
| `results/`, `figures/` | Saved results and paper figures |

## Reproduce

Run everything from the repository root (the scripts use relative paths).

```bash
pip install -r requirements.txt
```

```bash
python test_suite.py
```

```bash
python run_neighbors_match.py
```

```bash
python visualize.py
```

Build the paper with a LaTeX distribution:

```bash
latexmk -pdf main.tex
```
