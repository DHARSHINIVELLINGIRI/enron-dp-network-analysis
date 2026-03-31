import pandas as pd
import networkx as nx

class EnronDataLoader:
    def __init__(self, path, limit=10000):
        self.path = path
        self.limit = limit

    def parse_emails(self):
        df = pd.read_csv(self.path, nrows=self.limit)
        edges = []
        for msg in df['message']:
            lines = str(msg).split('\n')
            sender = self._get_field(lines, "From:")
            receivers = self._get_field(lines, "To:")
            if sender and receivers:
                for r in receivers.split(','):
                    edges.append({'source': sender.strip(), 'target': r.strip()})
        return pd.DataFrame(edges)

    def _get_field(self, lines, field_name):
        for line in lines:
            if line.startswith(field_name):
                return line.replace(field_name, "").strip()
        return None

    def build_graph(self, df):
        G = nx.Graph()
        for _, row in df.iterrows():
            G.add_edge(row['source'], row['target'])
        
        # --- OPTIMIZATION: Core Filtering ---
        # Keep only nodes with degree > 2 to speed up analysis by 10x
        core_nodes = [node for node, degree in G.degree() if degree > 2]
        G_core = G.subgraph(core_nodes).copy()
        return G_core