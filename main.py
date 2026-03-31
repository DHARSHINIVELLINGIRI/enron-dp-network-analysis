import config
from data_loader import EnronDataLoader
from privacy_engine import PrivacyEngine
from network_analysis import NetworkAnalyzer
from metrics import PrivacyMetrics
from mobility_model import MobilityPredictor
from visuals import ProjectVisualizer
import pandas as pd
import networkx as nx
import time

def print_top_nodes(bc_dict, label, limit=5):
    print(f"Top {limit} Important Nodes ({label}):")
    sorted_nodes = sorted(bc_dict.items(), key=lambda x: x[1], reverse=True)[:limit]
    for node, val in sorted_nodes:
        print(f"{node} : {val}")

def run_project():
    # --- STEP 1: LOAD DATA ---
    print("\n[1/4] Loading and Filtering Data...")
    loader = EnronDataLoader(config.DATA_PATH, limit=config.SAMPLE_SIZE)
    df_edges = loader.parse_emails()
    G_orig = loader.build_graph(df_edges)
    
    analyzer = NetworkAnalyzer()
    orig_res = analyzer.compute_metrics(G_orig)
    
    # Baseline for Seniority Prediction
    model = MobilityPredictor()
    
    # --- STEP 2: ORIGINAL SUMMARY ---
    print("\n===== ORIGINAL GRAPH =====")
    print(f"Nodes: {G_orig.number_of_nodes()}")
    print(f"Edges: {G_orig.number_of_edges()}")
    tri_orig = sum(nx.triangles(G_orig).values()) // 3
    print(f"Total Triangles: {tri_orig}")
    print_top_nodes(orig_res['betweenness'], "Original")

    # --- STEP 3: PRIVACY EXPERIMENTS (Populating History) ---
    print("\n[2/4] Running Privacy Experiments across Epsilon range...")
    engine = PrivacyEngine()
    auditor = PrivacyMetrics()
    history = []
    G_priv_for_viz = None # To store one sample for the graph view

    for eps in config.EPSILON_VALUES:
        G_priv = engine.apply_edge_dp(G_orig, eps)
        priv_res = analyzer.compute_metrics(G_priv)
        
        # Calculate Metrics for this Epsilon
        f1 = model.predict_seniority(G_priv, priv_res['betweenness'])
        bc_corr = auditor.rank_stability(orig_res['betweenness'], priv_res['betweenness'])
        fidelity = auditor.edge_fidelity(G_orig, G_priv)
        
        history.append({
            'epsilon': eps,
            'clustering': priv_res['clustering'],
            'f1_score': f1,
            'bc_correlation': bc_corr,
            'edge_recall': fidelity['recall']
        })
        
        # Keep the G_priv where epsilon is 1.0 for the structural visualization
        if eps == 1.0:
            G_priv_for_viz = G_priv
            # Print the summary for the 1.0 case as requested
            print("\n===== PRIVATE GRAPH (Sample epsilon=1.0) =====")
            print(f"Nodes: {G_priv.number_of_nodes()}")
            print(f"Edges: {G_priv.number_of_edges()}")
            tri_priv = sum(nx.triangles(G_priv).values()) // 3
            print(f"Private Triangles: {tri_priv}")
            print_top_nodes(priv_res['betweenness'], "Private")

    # --- STEP 4: AUDIT & COMPARISON ---
    results_df = pd.DataFrame(history)
    print("\n[3/4] ===== PRIVACY VALIDATION (SUMMARY) =====")
    print(results_df[['epsilon', 'clustering', 'bc_correlation', 'edge_recall']].to_string(index=False))

    # Sample Edges
    print("\nSample Edges (Original):", list(G_orig.edges())[:5])
    print("Sample Edges (Private): ", list(G_priv_for_viz.edges())[:5] if G_priv_for_viz else "N/A")

    # --- STEP 5: VISUALIZATION ---
    print("\n[4/4] Generating Visual Dashboard...")
    viz = ProjectVisualizer()
    # 1. Plot the 4-Pane Dashboard
    viz.plot_complete_analysis(G_orig, G_priv_for_viz, results_df)
    # 2. Plot the Mobility Rank Comparison
    viz.plot_betweenness_comparison(orig_res['betweenness'], priv_res['betweenness'])

if __name__ == "__main__":
    run_project()