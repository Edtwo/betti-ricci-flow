# Research Proposal: Betti-Preserving Cellular Forman-Ricci Flow for Mitigating Metric Over-Squashing in Higher-Order Topological Neural Networks

**Target Conference:** International Conference on AI & Science (ICAIS 2026)  
**Track:** Track 2 — Theory and Algorithms (Original Middle & High School Investigations / Junior Research Division)  
**Authors:** Research Team  
**Date:** September 2026  

---

## 1. Executive Summary & Problem Formulation

Standard Graph Neural Networks (GNNs) relying on 1-hop spatial message passing are fundamentally constrained by two major theoretical bottlenecks:
1. **Expressive Power Limitations:** The 1-Weisfeiler-Lehman (1-WL) isomorphism test upper-bounds standard GNN expressivity, rendering them incapable of detecting graph substructures like triangles, cliques, and chordless cycles without explicit features (Morris et al., 2019; Xu et al., 2018).
2. **Metric Over-Squashing & Information Bottlenecks:** When propagating representations across $L$ layers, an exponentially growing volume of neighborhood information must be compressed into fixed-size node feature vectors. As proven by Topping et al. (2022), this phenomenon is intrinsically governed by the **negative discrete Ricci curvature** of the underlying network graph, where negatively curved edges act as narrow geometric bottlenecks that severely decay the sensitivity Jacobian $\left\|\frac{\partial h_v^{(L)}}{\partial x_u^{(0)}}\right\|$.

While higher-order architectures such as **Cellular Neural Networks (CWNs)** (Bodnar et al., 2021) elevate expressivity to the Cellular Weisfeiler-Lehman (CW-WL) hierarchy by passing messages over 2-dimensional cell complexes (nodes, edges, and 2D polygonal faces), **over-squashing persists and compounds along higher-order topological boundaries**. 

Existing curvature rewiring methods (e.g., SDRF, FoR-rewiring) operate solely on 1D graphs and indiscriminately alter the graph's fundamental cycles and topological holes, destroying the very topological invariants (e.g., Betti numbers $\beta_0, \beta_1$) that higher-order cell complexes rely upon for expressivity.

---

## 2. Novel Hypothesis

> **Central Hypothesis:**  
> By extending the combinatorial **Bochner-Weitzenböck decomposition** of the Hodge 1-Laplacian $\Delta_1 = \partial_2 \partial_2^* + \partial_1^* \partial_1 = \Box_1 + \mathcal{F}_1$ to 2-dimensional regular cell complexes, we can formulate a **Betti-Preserving Cellular Forman-Ricci Flow (BP-CFRF)**. 
> 
> We hypothesize that:
> 1. Continuous curvature flow on cell weights $\frac{dw_e}{dt} = -\mathrm{Ric}_F(e) w_e$ combined with *homology-constrained discrete cell surgery* can strictly lower bound the Forman-Ricci curvature ($\mathrm{Ric}_F(e) \ge \kappa_{\min} > -\infty$), provably eliminating geometric bottlenecks.
> 2. This flow increases the spectral gap $\lambda_1(\Delta_1)$ of the Hodge Laplacian, strictly bounding the node-to-node Jacobian sensitivity decay without altering the complex's Betti numbers ($\Delta \beta_0 = \Delta \beta_1 = 0$).
> 3. The resulting topologically rewired complexes achieve superior multi-hop information propagation and substructure discrimination compared to both standard GNNs and unconstrained rewired baselines.

---

## 3. Mathematical Framework

### 3.1 Regular Cell Complexes and Boundary Operators
Let $X = (X_0, X_1, X_2)$ be a regular 2-dimensional cell complex consisting of vertices $X_0$, edges $X_1$, and 2-cells (faces) $X_2$. The topological chain complex is endowed with oriented boundary operators:
$$\mathcal{C}_2 \xrightarrow{\partial_2} \mathcal{C}_1 \xrightarrow{\partial_1} \mathcal{C}_0$$
satisfying the fundamental boundary-of-boundary identity:
$$\partial_1 \circ \partial_2 = 0$$

The $k$-th Betti number, measuring the number of $k$-dimensional topological cavities, is given by:
$$\beta_k(X) = \dim\left(\frac{\ker \partial_k}{\mathrm{im} \partial_{k+1}}\right)$$
Specifically:
- $\beta_0(X) = |X_0| - \mathrm{rank}(\partial_1)$ represents the number of connected components.
- $\beta_1(X) = |X_1| - \mathrm{rank}(\partial_1) - \mathrm{rank}(\partial_2)$ represents the number of independent 1-dimensional cycles (holes).

### 3.2 Combinatorial Bochner-Weitzenböck Identity & Forman-Ricci Curvature
For the discrete Hodge 1-Laplacian $\Delta_1 = \partial_1^* \partial_1 + \partial_2 \partial_2^*$, Robin Forman's Bochner-Weitzenböck decomposition expresses $\Delta_1$ as the sum of a non-negative Bochner Laplacian $\Box_1$ and a curvature operator $\mathcal{F}_1$:
$$\Delta_1 = \Box_1 + \mathcal{F}_1$$
For an edge $e = (u, v) \in X_1$ endowed with positive cell weights, the discrete Forman-Ricci curvature is analytically given by:
$$\mathrm{Ric}_F(e) = w_e \left( \sum_{f \succ e} \frac{w_e}{w_f} + \sum_{v' \sim v, v' \neq u} \frac{w_v}{\sqrt{w_e w_{vv'}}} + \sum_{u' \sim u, u' \neq v} \frac{w_u}{\sqrt{w_e w_{uu'}}} - \sum_{f \succ e} \sum_{e' \subset \partial f, e' \neq e} \frac{\sqrt{w_e w_{e'}}}{w_f} \right)$$
In unweighted complexes, this simplifies to the combinatorial form:
$$\mathrm{Ric}_F(e) = 4 - \deg(u) - \deg(v) + 3 \cdot (\# \text{ 2-cells sharing } e)$$

Notice that negatively curved edges ($\mathrm{Ric}_F(e) \ll 0$) arise when the node degrees $\deg(u), \deg(v)$ are high while the number of shared 2-cells (triangles/faces) is low, indicating a severe bottleneck bridge between dense clusters.

### 3.3 Betti-Preserving Discrete Ricci Surgery
Under the continuous flow $\frac{dw_e}{dt} = -\mathrm{Ric}_F(e) w_e$, edges with $\mathrm{Ric}_F(e) < 0$ expand in weight, while positively curved edges shrink. 
When performing discrete topological surgery (adding supportive 1-cells or attaching 2-cells to alleviate bottleneck curvature), our algorithm enforces the **Nullity Invariance Condition**:
$$\mathrm{rank}(\partial_1(X')) - \mathrm{rank}(\partial_1(X)) = \mathrm{rank}(\partial_2(X')) - \mathrm{rank}(\partial_2(X)) + (|X_1'| - |X_1|)$$
guaranteeing:
$$\beta_0(X') = \beta_0(X), \quad \beta_1(X') = \beta_1(X)$$

---

## 4. Proposed Experimental Methodology

We propose a 4-part empirical validation:
1. **Curvature Flow Dynamics:** Track the distribution of $\mathrm{Ric}_F(e)$ across synthetic complex geometries (Barbell Complex, Ring of Cliques, Tree-Cycle Complexes) over iterations of BP-CFRF.
2. **Over-Squashing Metrics:** Compute the exact Jacobian sensitivity matrix $J_{v,u}^{(L)} = \frac{\partial h_v^{(L)}}{\partial x_u^{(0)}}$ across geodesic distances $d(u,v) \in [1, 10]$ and verify whether BP-CFRF prevents exponential vanishing compared to standard GCN, GAT, and unrewired CWN.
3. **Effective Resistance & Hodge Spectral Gap:** Measure the total effective resistance $R_{\mathrm{tot}} = \sum_{u < v} R_{\mathrm{eff}}(u,v)$ and the first non-zero eigenvalue $\lambda_1(\Delta_1)$ of the Hodge 1-Laplacian.
4. **Homology Invariance Verification:** Numerically verify via Smith Normal Form / rank decomposition that $\beta_0$ and $\beta_1$ remain strictly invariant throughout the entire surgery.

---

## 5. Timeline & Expected Deliverables for ICAIS 2026
- **Phase 1:** Research Proposal & Mathematical Formulation (`research_proposal.md`) — *Completed*.
- **Phase 2:** Modular Python Framework & Automated Test Suite (`src/`, `test_suite.py`) — *Immediate next step*.
- **Phase 3:** Empirical Benchmarks & Visual Asset Generation (`visualize.py`, `results/`, `figures/`).
- **Phase 4:** Formal 4-Page LaTeX Extended Abstract (`main.tex`, `main.pdf`, `references.bib`).
