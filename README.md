# Privacy-Preserving Social Network Analysis (Enron Email Dataset)

## 📌 Project Overview

This project analyzes email communication patterns using the Enron dataset and applies differential privacy to protect user identities while preserving network insights.

---

## 🎯 Objective

* Build a social network from email data
* Analyze communication patterns
* Identify important users
* Apply differential privacy
* Compare results before and after privacy

---

## 📂 Dataset

We used the Enron Email Dataset (raw format with `file` and `message` columns).

Since the dataset is large (~500K emails), we used a subset of 5000 records for efficient computation.

---

## ⚙️ Methodology

### 1. Data Extraction

* Extracted **From** and **To** fields from email text

### 2. Graph Construction

* Created a directed graph using NetworkX
* Nodes = email users
* Edges = email communication

### 3. Network Analysis

* Triadic Closure (Triangles)
* Betweenness Centrality (important nodes)

### 4. Differential Privacy

* Added Laplace noise to edges
* Built a privacy-preserving graph

### 5. Comparison

* Compared original vs private graph
* Observed changes in nodes, edges, and triangles

---

## 📊 Results

### Original Graph

* Nodes: 787
* Edges: 1095
* Triangles: 196

### Private Graph

* Nodes: 605
* Edges: 766
* Triangles: 87

### Key Observation

Important nodes remained mostly the same even after applying privacy.

---

## 📈 Output

* Network statistics (nodes, edges, triangles)
* Important users (centrality)
* Degree distribution graphs
* Privacy comparison results

---

## 🛠️ Technologies Used

* Python
* Pandas
* NetworkX
* NumPy
* Matplotlib

---

## 👥 Team Contribution

* Data preprocessing
* Graph construction
* Network analysis
* Privacy implementation
* Visualization & reporting

---

## 🧠 Conclusion

This project shows that differential privacy can protect sensitive data while still preserving meaningful patterns in social networks.

---

## ▶️ How to Run

1. Install dependencies:

```
pip install pandas networkx numpy matplotlib
```

2. Run the project:

```
python main.py
```

---

## 📌 Note

Dataset is not uploaded due to large size. Please download it separately and place it in the `data/` folder.

---

## ⭐ Final Summary

We successfully built a privacy-preserving network analysis system and demonstrated that important communication patterns remain intact even after applying noise.
