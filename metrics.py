import numpy as np
from scipy.stats import spearmanr
import networkx as nx

class PrivacyMetrics:
    @staticmethod
    def calculate_degree_error(G_orig, G_priv):
        """
        Calculates the L1-Norm Error between degree distributions.
        Measures how much the 'shape' of the network changed.
        """
        # Get degree sequences
        d1 = sorted([d for n, d in G_orig.degree()], reverse=True)
        d2 = sorted([d for n, d in G_priv.degree()], reverse=True)
        
        # Pad with zeros if the number of nodes changed (though usually same)
        max_len = max(len(d1), len(d2))
        d1 = np.pad(d1, (0, max_len - len(d1)))
        d2 = np.pad(d2, (0, max_len - len(d2)))
        
        # L1 Error (Mean Absolute Error of degrees)
        l1_error = np.mean(np.abs(d1 - d2))
        return l1_error

    @staticmethod
    def rank_stability(orig_bc, priv_bc):
        """
        Spearman Rank Correlation (The Mobility Proxy Audit).
        If an employee was the 'most important' (Rank 1) in the original graph,
        are they still Rank 1 in the private graph?
        """
        # Align nodes that exist in both dictionaries
        common_nodes = list(set(orig_bc.keys()) & set(priv_bc.keys()))
        if not common_nodes: 
            return 0.0
        
        v_orig = [orig_bc[node] for node in common_nodes]
        v_priv = [priv_bc[node] for node in common_nodes]
        
        # Correlation: 1.0 = Perfect, 0.0 = Random, -1.0 = Inverse
        correlation, _ = spearmanr(v_orig, v_priv)
        return correlation if not np.isnan(correlation) else 0.0

    @staticmethod
    def edge_fidelity(G_orig, G_priv):
        """
        Calculates Precision and Recall for edges.
        Recall: What % of 'Real' emails survived the DP noise?
        Precision: What % of edges in the private graph are actually 'Real'?
        """
        edges_orig = set(G_orig.edges())
        edges_priv = set(G_priv.edges())
        
        true_positives = len(edges_orig.intersection(edges_priv))
        
        # Recall = TP / (TP + FN)
        recall = true_positives / len(edges_orig) if len(edges_orig) > 0 else 0
        
        # Precision = TP / (TP + FP)
        precision = true_positives / len(edges_priv) if len(edges_priv) > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall
        }

    @staticmethod
    def jensen_shannon_divergence(G_orig, G_priv):
        """
        Advanced statistical measure of 'Distance' between two probability distributions.
        A score of 0 means the networks are statistically identical.
        """
        from scipy.spatial.distance import jensenshannon
        
        # Get degree histograms
        h1 = np.array(nx.degree_histogram(G_orig), dtype=float)
        h2 = np.array(nx.degree_histogram(G_priv), dtype=float)
        
        # Normalize to probability distributions
        h1 /= h1.sum()
        h2 /= h2.sum()
        
        # Ensure same length
        max_len = max(len(h1), len(h2))
        h1 = np.pad(h1, (0, max_len - len(h1)))
        h2 = np.pad(h2, (0, max_len - len(h2)))
        
        return jensenshannon(h1, h2)