import networkx as nx

from src.centrality_diffusion import (
    centrality_measures,
    identify_target,
    multiple_steps_diminished_voucher,
    multiple_steps_voucher,
    single_step_voucher,
)
from src.community_detection import community_detector, edge_selector_optimizer
from src.random_vs_scalefree import (
    find_opt_gamma,
    most_probable_p,
    network_classifier,
    network_stats,
    networks_avg_stats,
    rand_net_hypothesis_testing,
    random_networks_generator,
)


def main():
    # 1. Random vs. scale-free demo
    rand_nets = random_networks_generator(n=100, p=0.1, num_networks=3, seed=42)
    print("Avg stats for G(100, 0.1):", networks_avg_stats(rand_nets))
    print("Single graph stats:", network_stats(rand_nets[0]))
    print("Hypothesis test (p=0.1):", rand_net_hypothesis_testing(rand_nets[0], 0.1))
    print("Estimated p:", most_probable_p(rand_nets[0]))

    sf_graph = nx.barabasi_albert_graph(200, 2, seed=42)
    print("Estimated gamma (BA graph):", find_opt_gamma(sf_graph))
    print("Classifier (1=random, 2=scale-free):", network_classifier(sf_graph))

    # 2. Community detection demo on Les Miserables
    les_mis = nx.les_miserables_graph()
    louvain_res = community_detector("louvain", les_mis)
    gn_res = community_detector(
        "girvan_newman", les_mis, most_valualble_edge=edge_selector_optimizer
    )
    print(
        "Les Miserables modularity -> Louvain:",
        round(louvain_res["modularity"], 4),
        "| Girvan-Newman:",
        round(gn_res["modularity"], 4),
    )

    # 3. Centrality and voucher diffusion demo on a connected graph
    sample_graph = nx.connected_watts_strogatz_graph(n=30, k=4, p=0.2, seed=42)
    print("Node 0 centrality:", centrality_measures(sample_graph, node=0))
    print("Single-step voucher best node:", single_step_voucher(sample_graph))
    print("Multi-step voucher best node:", multiple_steps_voucher(sample_graph))
    print(
        "Diminished multi-step voucher best node:",
        multiple_steps_diminished_voucher(sample_graph),
    )
    print("Bridge target node:", identify_target(sample_graph))


if __name__ == "__main__":
    main()
