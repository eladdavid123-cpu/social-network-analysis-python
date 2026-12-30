from collections import defaultdict
import json
import os

from community import community_louvain
import networkx as nx
import pandas as pd


def community_detector(algorithm_name, network, most_valualble_edge=None):
    """Run community detection ('louvain', 'girvan_newman', or 'clique_percolation')."""
    if algorithm_name == "louvain":
        partition = community_louvain.best_partition(network)
        num_partitions = len(set(partition.values()))

        communities = defaultdict(list)
        for node, comm_id in partition.items():
            communities[comm_id].append(node)

        community_list = list(communities.values())
        modularity = float(nx.community.modularity(network, community_list))
        return {
            "num_partitions": num_partitions,
            "modularity": modularity,
            "partition": community_list,
        }

    if algorithm_name == "girvan_newman":
        comp = nx.community.girvan_newman(
            network,
            most_valuable_edge=most_valualble_edge,
        )

        best_modularity = float("-inf")
        best_partition = [list(network.nodes())]

        for communities in comp:
            if network.number_of_edges() == 0:  # modularity is undefined without edges
                best_partition = [list(c) for c in communities]
                break
            partition = [list(c) for c in communities]
            modularity = float(nx.community.modularity(network, partition))
            if modularity > best_modularity:
                best_modularity = modularity
                best_partition = partition

        return {
            "num_partitions": len(best_partition),
            "modularity": best_modularity,
            "partition": best_partition,
        }

    if algorithm_name == "clique_percolation":
        best_modularity = float("-inf")
        best_partition = None
        all_nodes = set(network.nodes())

        for k in range(3, 8):
            communities = [list(c) for c in nx.community.k_clique_communities(network, k)]

            assigned = set()
            clean_partition = []
            for community in communities:
                new_community = []
                for node in community:
                    if node not in assigned:
                        new_community.append(node)
                        assigned.add(node)
                if new_community:
                    clean_partition.append(new_community)

            used_nodes = {node for comm in clean_partition for node in comm}
            for node in all_nodes - used_nodes:
                clean_partition.append([node])

            modularity = (
                float(nx.community.modularity(network, clean_partition))
                if clean_partition
                else float("-inf")
            )

            if modularity > best_modularity:
                best_modularity = modularity
                best_partition = clean_partition

        num_partitions = len(best_partition) if best_partition is not None else 0
        return {
            "num_partitions": num_partitions,
            "modularity": best_modularity,
            "partition": best_partition,
        }

    raise ValueError(f"Unsupported algorithm_name: {algorithm_name}")


def edge_selector_optimizer(G):
    """Select the edge connecting nodes with the highest combined degree."""
    if G.number_of_edges() == 0:
        return None
    return max(G.edges(), key=lambda edge: G.degree(edge[0]) + G.degree(edge[1]))


def construct_heb_edges(
    files_path,
    start_date="2019-03-15",
    end_date="2019-04-15",
    threshold=1,
    non_parliamentarians_nodes=0,
):
    """Build directed retweet edge weights filtered by date, threshold, and key actors."""
    csv_path = os.path.join(files_path, "central_political_players.csv")
    central_players_df = pd.read_csv(csv_path)
    central_players = set(central_players_df.iloc[:, 0])

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    edges = defaultdict(int)

    for filename in os.listdir(files_path):
        if filename == "central_political_players.csv":
            continue
        if not filename.startswith("Hebrew_tweets"):
            continue

        parts = filename.split(".")
        if len(parts) < 2:
            continue
        file_date = pd.to_datetime(parts[-2], errors="coerce")
        if pd.isna(file_date) or file_date < start_dt or file_date > end_dt:
            continue

        file_path = os.path.join(files_path, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    tweet = json.loads(line)
                    if "retweeted_status" not in tweet:
                        continue
                    u = tweet["user"]["id"]
                    v = tweet["retweeted_status"]["user"]["id"]

                    if non_parliamentarians_nodes == 0:
                        if u in central_players and v in central_players:
                            edges[(u, v)] += 1
                    else:
                        if u in central_players or v in central_players:
                            edges[(u, v)] += 1
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue

    if non_parliamentarians_nodes != 0:
        kept_nodes = set(central_players)
        node_score = defaultdict(int)
        for (_, v), w in edges.items():
            node_score[v] += w

        sorted_nodes = sorted(node_score.items(), key=lambda x: x[1], reverse=True)
        extra_nodes = []
        for node, _ in sorted_nodes:
            if node not in kept_nodes:
                extra_nodes.append(node)
            if len(extra_nodes) == non_parliamentarians_nodes:
                break
        kept_nodes.update(extra_nodes)

        return {
            (u, v): w
            for (u, v), w in edges.items()
            if u in kept_nodes and v in kept_nodes and w >= threshold
        }

    return {edge: weight for edge, weight in edges.items() if weight >= threshold}


def construct_heb_network(edges):
    """Construct a directed weighted DiGraph from an edge-weight dictionary."""
    graph = nx.DiGraph()
    for (u, v), w in edges.items():
        graph.add_edge(u, v, weight=w)
    return graph


def construct_heb_graph(edges):
    """Backward-compatible alias for construct_heb_network."""
    return construct_heb_network(edges)
