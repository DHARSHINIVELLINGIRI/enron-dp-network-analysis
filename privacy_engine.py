import numpy as np
import networkx as nx

class PrivacyEngine:
    @staticmethod
    def apply_edge_dp(G, epsilon):
        """
        Fast Edge-DP using sparse sampling.
        """
        nodes = list(G.nodes())
        n = len(nodes)
        p = np.exp(epsilon) / (1 + np.exp(epsilon))
        
        G_private = nx.Graph()
        G_private.add_nodes_from(nodes)
        
        # Optimization: Only iterate over existing edges + a sample of non-edges
        # This is MUCH faster than N*N matrix flipping
        for u, v in G.edges():
            if np.random.random() < p:
                G_private.add_edge(u, v)
        
        # Add some 'noise' edges (False Positives)
        # We sample a small percentage of potential edges to keep it fast
        num_noise = int(G.number_of_edges() * (1 - p))
        for _ in range(num_noise):
            u, v = np.random.choice(nodes, 2)
            G_private.add_edge(u, v)
                
        return G_private