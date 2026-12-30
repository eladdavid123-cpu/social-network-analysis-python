import networkx as nx


def centrality_measures(network, node, iterations=100):
    """Return degree, closeness, betweenness, PageRank, and HITS authority scores."""
    n = network.number_of_nodes()
    degree_centrality = network.degree(node) / (n - 1) if n > 1 else 0.0
    closeness_centrality = nx.closeness_centrality(network, node)
    betweenness_scores = nx.betweenness_centrality(network, normalized=True)
    normalized_betweenness_centrality = betweenness_scores[node]
    normalized_page_rank = nx.pagerank(network, alpha=0.94, max_iter=iterations)[node]
    _, authority_scores = nx.hits(network, max_iter=iterations)
    normalized_authority_score = authority_scores[node]

    return {
        "deg_cen": float(degree_centrality),
        "clos_cen": float(closeness_centrality),
        "nbtw_cen": float(normalized_betweenness_centrality),
        "npr": float(normalized_page_rank),
        "nauth": float(normalized_authority_score),
    }


def single_step_voucher(network):
    """Return the node with the highest immediate neighborhood reach (degree + self)."""
    if network.number_of_nodes() == 0:
        return None
    return max(network.nodes(), key=lambda node: network.degree(node) + 1)


def multiple_steps_voucher(network):
    """Return the node that reaches the most nodes, in the fewest steps."""
    if network.number_of_nodes() == 0:
        return None

    best_node = None
    best_reach = 0
    best_max_dist = float("inf")
    for node in network.nodes():
        lengths = nx.single_source_shortest_path_length(network, node)
        reach = len(lengths)
        max_dist = max(lengths.values())
        if reach > best_reach or (reach == best_reach and max_dist < best_max_dist):
            best_reach = reach
            best_max_dist = max_dist
            best_node = node
    return best_node


def multiple_steps_diminished_voucher(network):
    """Return the node maximizing total value with 11% decay per step up to 5 steps."""
    if network.number_of_nodes() == 0:
        return None

    best_node = None
    best_score = -1.0
    for node in network.nodes():
        lengths = nx.single_source_shortest_path_length(network, node)
        score = sum((0.89 ** length) for length in lengths.values() if length <= 5)
        if score > best_score:
            best_score = score
            best_node = node
    return best_node


def identify_target(network):
    """Return the node with highest betweenness centrality as a bridge disruption target."""
    if network.number_of_nodes() == 0:
        return None
    betweenness_scores = nx.betweenness_centrality(network, normalized=True)
    return max(network.nodes(), key=lambda node: betweenness_scores[node])
