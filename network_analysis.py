import networkx as nx
import numpy as np
class NetworkAnalyzer:
    @staticmethod
    def compute_metrics(G):
        metrics = {}
        # 1. Triadic Closure (Clustering) - Generally fast
        metrics['clustering'] = nx.average_clustering(G)
        
        # 2. OPTIMIZATION: Approximate Betweenness Centrality
        # Using k=50 samples makes this 100x faster on large graphs
        k_val = min(len(G.nodes()), 50)
        metrics['betweenness'] = nx.betweenness_centrality(G, k=k_val, seed=42)
        
        # 3. Weak Ties (Jaccard) - Sampled
        edges = list(G.edges())
        if not edges: 
            metrics['weak_tie_count'] = 0
            return metrics
            
        # Only check a sample of edges for weak ties to save time
        sample_size = min(len(edges), 500)
        sample_indices = np.random.choice(len(edges), sample_size, replace=False)
        sample_edges = [edges[i] for i in sample_indices]
        
        jaccard = nx.jaccard_coefficient(G, sample_edges)
        weak_ties = [p for u, v, p in jaccard if p < 0.1]
        metrics['weak_tie_count'] = len(weak_ties) * (len(edges)/sample_size)
        
        return metrics