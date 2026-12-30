# Social Network Analysis in Python

Implementation of graph generation, statistical network testing, community detection, centrality metrics, and information diffusion models in Python using `NetworkX`.

## Modules & Features

- **Random vs. Scale-Free Networks (`src/random_vs_scalefree.py`)**
  - Generates $G(n, p)$ random networks (directed or undirected, with seed support) and computes degree statistics, average shortest path length and diameter on the largest connected component (LCC), component count, and LCC size ratio. For directed networks, components and path lengths ignore edge direction.
  - Performs hypothesis testing on candidate edge probabilities $p$, fits scaling exponents using `powerlaw`, and classifies networks between random and scale-free regimes.

- **Community Detection & Retweet Graphs (`src/community_detection.py`)**
  - Wraps **Girvan–Newman** (with a custom `edge_selector_optimizer` edge-selection function), **Louvain**, and **clique percolation**, returning detected partitions, community counts, and modularity scores.
  - Constructs directed, weighted retweet graphs filtered by date range, edge-weight threshold, core political actors, and selected non-parliamentarian nodes for community analysis.

- **Centrality & Diffusion Modeling (`src/centrality_diffusion.py`)**
  - Computes node degree, closeness, betweenness, scaled PageRank, and authority centrality scores.
  - Models spread and disruption strategies across networks, including single-step reach, multi-step reach, multi-step reach with per-step decay and a 5-step cap, and identifying high-bridge disruption targets.

## Results

### Communities in *Les Misérables*

![Character network of Les Misérables, colored by Louvain community](images/communities.png)

| Algorithm | Communities | Modularity |
|---|---|---|
| Louvain | 6 | **0.57** |
| Girvan-Newman, edge betweenness | 11 | 0.48 |
| Girvan-Newman, custom edge selector | 15 | 0.34 |

The custom selector removes the edge between the most connected nodes. It skips the betweenness calculation, so it runs about 9 times faster here, but it finds weaker communities.

### Retweets between Israeli politicians

A network of 91 accounts and 157 retweet links, built from tweets of March 15 to April 15, 2019. Louvain reached a modularity of **0.82**, which means clearly separated groups. After adding the 25 most retweeted accounts from outside the list, it dropped to about 0.6.

### Choosing the best starting node

A friendship network of 1,133 people and 5,453 connections. Each strategy picks a different person:

| Goal | Chosen node |
|---|---|
| Reach the most people in one step | 104 |
| Reach everyone in the fewest steps | 0 |
| Reach many people when the value drops by 11% per step | 22 |
| Remove the main bridge of the network | 332 |

### Random and scale-free networks

- Averages over 10 random networks of 100 nodes: raising the edge probability from 0.1 to 0.6 shortened the average path from 2.24 to 1.40 and the diameter from 4 to 2.
- The estimated exponent of 10 scale-free networks was between 2.05 and 2.80.

## Tech Stack
- **Python:** 3.13
- **Libraries:** `networkx`, `numpy`, `scipy`, `pandas`, `powerlaw`, `python-louvain`, `matplotlib`, `seaborn`, `statsmodels`, `tqdm`

## Getting Started
```bash
pip install -r requirements.txt
python -m examples.run_demos
```
