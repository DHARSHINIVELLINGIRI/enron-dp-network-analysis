from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import pandas as pd

class MobilityPredictor:
    @staticmethod
    def predict_seniority(G, bc_scores):
        """
        Uses Betweenness and Degree to predict if a node is a 'Hub' (Senior).
        Tests if the predictions hold under DP noise.
        """
        data = []
        for node in G.nodes():
            # Feature extraction
            degree = G.degree(node)
            bc = bc_scores.get(node, 0)
            # Proxy Label: Nodes with high degree are 'Senior Management'
            label = 1 if degree > 5 else 0 
            data.append({'degree': degree, 'bc': bc, 'label': label})
        
        df = pd.DataFrame(data)
        if df.empty or len(df['label'].unique()) < 2: return 0
        
        X = df[['bc']] # Using betweenness as the mobility predictor
        y = df['label']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
        clf = RandomForestClassifier(n_estimators=50)
        clf.fit(X_train, y_train)
        
        preds = clf.predict(X_test)
        return f1_score(y_test, preds)