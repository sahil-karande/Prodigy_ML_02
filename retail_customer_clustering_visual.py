# retail_customer_clustering_visual.py
# Author: Sahil Karande (Prodigy Infotech Internship - Task 2)
# Task: Customer Segmentation using K-Means Clustering

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
import os

data_path = r"data\retail_customers.csv"  
results_path = r"results"

os.makedirs(results_path, exist_ok=True)

try:
    data = pd.read_csv(data_path)
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print(f"❌ Error: Dataset not found at {data_path}")
    exit()

print("\n📊 First 10 rows of dataset:")
print(data.head())

print("\n📈 Dataset Info:")
print(data.info())

features = ['Age', 'Annual_Income_k$', 'Spending_Score', 'Num_Purchases']
X = data[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


n_clusters = 10
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
data['Cluster'] = kmeans.fit_predict(X_scaled)


cluster_summary = data.groupby('Cluster')[features].mean().round(2)
print("\n🧩 Cluster Summary:")
print(cluster_summary)


cluster_file = os.path.join(results_path, "cluster_summary.csv")
data.to_csv(cluster_file, index=False)
print(f"\n💾 Cluster data saved to: {cluster_file}")

plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='Annual_Income_k$', 
    y='Spending_Score',
    hue='Cluster', 
    palette='Set2',
    data=data,
    s=100,
    alpha=0.8
)
plt.title('Customer Segments Based on Income and Spending Score', fontsize=14)
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score')
plt.legend(title='Cluster')


plot_file = os.path.join(results_path, "cluster_plot.png")
plt.savefig(plot_file)
plt.show()

print(f"📊 Cluster plot saved at: {plot_file}")
