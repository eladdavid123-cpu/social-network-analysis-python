# Social Network Analysis in Python

Implementation of graph generation, statistical network testing, community detection, centrality metrics, and information diffusion models in Python using `NetworkX`.

## Modules & Features

- **Random vs. Scale-Free Networks (`src/random_vs_scalefree.py`)**
  - Generates $G(n, p)$ random networks (directed or undirected, with seed support) and computes degree statistics, average shortest path length and diameter on the largest connected component (LCC), component count, and LCC size ratio.
  - Performs hypothesis testing on candidate edge probabilities $p$, fits scaling exponents using `powerlaw`, and classifies networks between random and scale-free regimes.

- **Community Detection & Retweet Graphs (`src/community_detection.py`)**
  - Wraps **Girvan–Newman** (with a custom `edge_selector_optimizer` edge-selection function), **Louvain**, and **clique percolation**, returning detected partitions, community counts, and modularity scores.
  - Constructs directed, weighted retweet graphs filtered by date range, edge-weight threshold, core political actors, and selected non-parliamentarian nodes for community analysis.

- **Centrality & Diffusion Modeling (`src/centrality_diffusion.py`)**
  - Computes node degree, closeness, betweenness, scaled PageRank, and authority centrality scores.
  - Models spread and disruption strategies across networks, including single-step reach, multi-step reach, multi-step reach with per-step decay and a 5-step cap, and identifying high-bridge disruption targets.

## Tech Stack
- **Python:** 3.13
- **Libraries:** `networkx`, `numpy`, `scipy`, `pandas`, `powerlaw`, `python-louvain`, `matplotlib`, `seaborn`, `statsmodels`, `tqdm`

## Getting Started
```bash
pip install -r requirements.txt
python -m examples.run_demos
```
