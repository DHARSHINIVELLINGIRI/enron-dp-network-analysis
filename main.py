import pandas as pd
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# STEP 1: LOAD DATASET
# ==============================
df = pd.read_csv("data/emails.csv").head(5000)

# ==============================
# STEP 2: BUILD GRAPH
# ==============================
G = nx.DiGraph()

def get_field(text, field):
    for line in str(text).split("\n"):
        if line.startswith(field):
            return line.replace(field, "").strip()
    return None

for index, row in df.iterrows():
    msg = row['message']
    
    sender = get_field(msg, "From:")
    receivers = get_field(msg, "To:")
    
    if sender and receivers:
        receiver_list = receivers.split(",")
        
        for r in receiver_list:
            G.add_edge(sender, r.strip())

print("\n===== ORIGINAL GRAPH =====")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

# ==============================
# STEP 3: TRIADIC CLOSURE
# ==============================
triangles = nx.triangles(G.to_undirected())
total_triangles = sum(triangles.values()) // 3
print("Total Triangles:", total_triangles)

# ==============================
# STEP 4: BETWEENNESS CENTRALITY
# ==============================
bc = nx.betweenness_centrality(G)

top_nodes = sorted(bc.items(), key=lambda x: x[1], reverse=True)[:5]
print("Top 5 Important Nodes (Original):")
for node, val in top_nodes:
    print(node, ":", val)

# ==============================
# STEP 5: DIFFERENTIAL PRIVACY
# ==============================
def add_noise(value, epsilon=1.0):
    noise = np.random.laplace(0, 1/epsilon)
    return max(0, value + noise)

G_private = nx.DiGraph()

for u, v in G.edges():
    noisy_weight = add_noise(1)
    if noisy_weight > 0.5:
        G_private.add_edge(u, v)

print("\n===== PRIVATE GRAPH =====")
print("Nodes:", G_private.number_of_nodes())
print("Edges:", G_private.number_of_edges())

# ==============================
# STEP 6: PRIVATE GRAPH METRICS
# ==============================
triangles_p = nx.triangles(G_private.to_undirected())
total_triangles_p = sum(triangles_p.values()) // 3
print("Private Triangles:", total_triangles_p)

bc_p = nx.betweenness_centrality(G_private)

top_nodes_p = sorted(bc_p.items(), key=lambda x: x[1], reverse=True)[:5]
print("Top 5 Important Nodes (Private):")
for node, val in top_nodes_p:
    print(node, ":", val)

# ==============================
# STEP 7: COMPARISON
# ==============================
print("\n===== COMPARISON =====")
print("Original Nodes:", G.number_of_nodes())
print("Private Nodes:", G_private.number_of_nodes())

print("Original Edges:", G.number_of_edges())
print("Private Edges:", G_private.number_of_edges())

print("Original Triangles:", total_triangles)
print("Private Triangles:", total_triangles_p)

# ==============================
# STEP 8: VISUALIZATION
# ==============================
degrees = [d for n, d in G.degree()]
plt.hist(degrees)
plt.title("Original Graph Degree Distribution")
plt.xlabel("Degree")
plt.ylabel("Frequency")
plt.show()

degrees_p = [d for n, d in G_private.degree()]
plt.hist(degrees_p)
plt.title("Private Graph Degree Distribution")
plt.xlabel("Degree")
plt.ylabel("Frequency")
plt.show()

# ==============================
# STEP 9: SAMPLE OUTPUT
# ==============================
print("\nSample Edges (Original):", list(G.edges())[:10])
print("Sample Edges (Private):", list(G_private.edges())[:10])