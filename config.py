# Configuration settings
DATA_PATH = "emails.csv"  # Path to your Enron dataset
SAMPLE_SIZE = 10000       # Increase for final run
EPSILON_VALUES = [0.1, 1.0, 5.0, 10.0]  # Privacy levels to test
RANDOM_STATE = 42

# Threshold for Jaccard similarity to define a "Weak Tie"
WEAK_TIE_THRESHOLD = 0.1