import networkx as nx
import numpy as np
import powerlaw
from scipy import stats


def random_networks_generator(n, p, num_networks=1, directed=False, seed=42):
    networks = []
    for i in range(num_networks):
        graph = nx.gnp_random_graph(n, p, directed=directed, seed=seed + i)
        networks.append(graph)
    return networks


def network_stats(network):
    """Return degree, component and path statistics.

    In a directed graph the degree is in-degree plus out-degree. Components and
    path lengths ignore edge direction (weakly connected components).
    """
    degrees = [d for _, d in network.degree()]
    undirected = network.to_undirected() if network.is_directed() else network
    components = list(nx.connected_components(undirected))
    lcc_nodes = max(components, key=len)
    lcc = undirected.subgraph(lcc_nodes).copy()

    stats_dict = {
        "degrees_avg": float(np.mean(degrees)),
        "degrees_std": float(np.std(degrees)),
        "degrees_min": float(np.min(degrees)),
        "degrees_max": float(np.max(degrees)),
        "components": int(len(components)),
        "Ng_N": float(len(lcc_nodes) / network.number_of_nodes()),
    }

    if lcc.number_of_nodes() > 1:
        stats_dict["spl"] = float(nx.average_shortest_path_length(lcc))
        stats_dict["diameter"] = float(nx.diameter(lcc))
    else:
        stats_dict["spl"] = 0.0
        stats_dict["diameter"] = 0.0

    return stats_dict


def networks_avg_stats(networks):
    if not networks:
        return {}
    stats_list = [network_stats(g) for g in networks]
    return {
        key: float(np.mean([stat[key] for stat in stats_list]))
        for key in stats_list[0].keys()
    }


def rand_net_hypothesis_testing(network, theoretical_p, alpha=0.05):
    num_nodes = network.number_of_nodes()
    num_edges = network.number_of_edges()
    max_edges = num_nodes * (num_nodes - 1)
    if not network.is_directed():
        max_edges /= 2
    mean = theoretical_p * max_edges
    std = (max_edges * theoretical_p * (1 - theoretical_p)) ** 0.5

    z_score = (num_edges - mean) / std
    p_value = float(2 * (1 - stats.norm.cdf(abs(z_score))))
    decision = "reject" if p_value < alpha else "accept"
    return (p_value, decision)


def most_probable_p(network):
    possible_ps = [0.01, 0.1, 0.3, 0.6]
    best_p = -1
    best_p_value = -1.0

    for p in possible_ps:
        p_value, decision = rand_net_hypothesis_testing(network, p)
        if decision == "accept" and p_value > best_p_value:
            best_p_value = p_value
            best_p = p

    return best_p


def find_opt_gamma(network, treat_as_social_network=True):
    degrees = [d for _, d in network.degree()]
    fit = powerlaw.Fit(degrees, discrete=treat_as_social_network)
    return float(fit.power_law.alpha)


def network_classifier(network):
    degrees = np.array([d for _, d in network.degree()])
    if degrees.size == 0:
        return 1

    deg_avg = degrees.mean()
    deg_std = degrees.std()
    deg_max = degrees.max()
    deg_min = degrees.min()

    if deg_max > deg_min * 20 or deg_std > deg_avg:
        return 2
    return 1
