import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

class ProjectVisualizer:
    @staticmethod
    def plot_complete_analysis(G_orig, G_priv, history_df):
        """
        Generates a 4-quadrant dashboard with fixed spacing to prevent overlapping.
        """
        # Use a cleaner style
        plt.style.use('seaborn-v0_8-muted')
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. ADD PADDING FOR THE MAIN TITLE
        fig.suptitle("Enron Network Analysis: Privacy vs. Utility Dashboard", fontsize=22, y=0.98)

        # --- QUADRANT 1: STRUCTURAL TOPOLOGY ---
        top_nodes = sorted(nx.betweenness_centrality(G_orig).items(), key=lambda x: x[1], reverse=True)[:30]
        nodes_to_draw = [n for n, v in top_nodes]
        sub_orig = G_orig.subgraph(nodes_to_draw)
        pos = nx.spring_layout(sub_orig, seed=42)
        nx.draw_networkx_nodes(sub_orig, pos, ax=axes[0,0], node_size=100, node_color='blue', alpha=0.7)
        nx.draw_networkx_edges(sub_orig, pos, ax=axes[0,0], edge_color='gray', alpha=0.3)
        axes[0,0].set_title("1. Original 'Core' Network (High Utility)", pad=20)
        axes[0,0].axis('off')

        # --- QUADRANT 2: TRIADIC CLOSURE DECAY ---
        sns.lineplot(data=history_df, x='epsilon', y='clustering', marker='o', ax=axes[0,1], color='green', linewidth=2.5)
        axes[0,1].set_title("2. Triadic Closure (Clustering) vs. Epsilon", pad=20)
        axes[0,1].set_xlabel("Privacy Budget (Epsilon)\n[Higher = Less Private]", labelpad=10)
        axes[0,1].set_ylabel("Avg Clustering Coefficient")
        axes[0,1].grid(True, alpha=0.3)

        # --- QUADRANT 3: MOBILITY PROXY STABILITY ---
        sns.barplot(data=history_df, x='epsilon', y='bc_correlation', ax=axes[1,0], palette='viridis', hue='epsilon', legend=False)
        axes[1,0].set_title("3. Mobility Proxy Stability (Rank Correlation)", pad=20)
        axes[1,0].set_ylabel("Spearman Correlation (Utility)")
        axes[1,0].set_xlabel("Epsilon (ε)", labelpad=10)
        axes[1,0].set_ylim(0, 1.1)

        # --- QUADRANT 4: WEAK TIE SURVIVABILITY ---
        sns.lineplot(data=history_df, x='epsilon', y='edge_recall', marker='s', ax=axes[1,1], color='red', linewidth=2.5)
        axes[1,1].set_title("4. Edge Recall (Weak Tie Survivability)", pad=20)
        axes[1,1].set_ylabel("% of Original Edges Preserved")
        axes[1,1].set_xlabel("Epsilon (ε)", labelpad=10)
        axes[1,1].grid(True, alpha=0.3)

        # 2. THE CRITICAL FIX: ADJUST SPACING MANUALLY
        # top=0.9: Leaves space for the main title
        # hspace=0.4: Adds vertical space between top and bottom rows
        # wspace=0.3: Adds horizontal space between columns
        plt.subplots_adjust(top=0.90, bottom=0.1, hspace=0.4, wspace=0.3)
        
        plt.savefig("final_project_dashboard.png", dpi=300, bbox_inches='tight')
        print("\n[Visualizer] Dashboard saved as 'final_project_dashboard.png'")
        plt.show()
    @staticmethod
    def plot_betweenness_comparison(orig_bc, priv_bc):
        """
        Specific visualization for Betweenness-based mobility.
        Shows how node ranks shift.
        """
        plt.figure(figsize=(10, 6))
        
        # Get top 10 nodes from original
        top_10_nodes = sorted(orig_bc.items(), key=lambda x: x[1], reverse=True)[:10]
        labels = [n.split('@')[0] for n, v in top_10_nodes]
        orig_vals = [v for n, v in top_10_nodes]
        priv_vals = [priv_bc.get(n, 0) for n, v in top_10_nodes]

        x = np.arange(len(labels))
        width = 0.35

        plt.bar(x - width/2, orig_vals, width, label='Original Importance', color='navy')
        plt.bar(x + width/2, priv_vals, width, label='Private Importance', color='orange')
        
        plt.xticks(x, labels, rotation=45)
        plt.title("Impact of DP on Top-10 Influencers (Mobility Prediction)")
        plt.legend()
        plt.tight_layout()
        plt.show()