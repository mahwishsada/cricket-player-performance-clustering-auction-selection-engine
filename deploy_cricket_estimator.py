#!/usr/bin/env python3
"""
Automated deployment script for Cricket_Estimator project.
"""

import pandas as pd
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

CSV_PATH = '/Users/sadamahwish/agent-workspace/new-chat-0f6f91/cricket clean.csv'
OUTPUT_DIR = '/tmp/cricket_estimator_output'

def load_data():
    df = pd.read_csv(CSV_PATH)
    return df

def preprocess_data(df):
    df['HS'] = df['HS'].str.replace('*', '').astype(int)
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df)
    return df_scaled

def find_optimal_k(df, n_clusters=4):
    ssd_values = []
    for k in range(1, n_clusters + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(df_scaled)
        ssd_values.append(km.inertia_)
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, n_clusters + 1), ssd_values, marker='o')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia (SSD)')
    plt.title('Elbow Method for Optimal K')
    plt.grid(True)
    plt.show()
    return min(range(1, n_clusters + 1), key=lambda i: ssd_values[i])

def cluster_and_analyze(df):
    df_scaled = preprocess_data(df)
    k = find_optimal_k(df_scaled)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = km.fit_predict(df_scaled)
    cluster_labels = df['cluster_id'].values
    summary = df.groupby('cluster_id')[['Runs', 'Ave', 'SR']].mean().to_dict()
    return {
        'k': k,
        'clusters': list(set(cluster_labels)),
        'summary': summary,
        'labels': cluster_labels.tolist()
    }

def generate_visualizations(df, labels):
    plt.figure(figsize=(10, 8))
    ax = plt.subplots(figsize=(9, 7))
    sns.scatter_3d(df, x='Runs', y='Ave', z='SR', 
                   c=labels, cmap='viridis', s=50)
    ax.set_title('Cricket Player Performance Clustering (3D)')
    ax.set_xlabel('Runs')
    ax.set_ylabel('Average')
    ax.set_zlabel('Strike Rate')
    plt.show()
    
    plt.figure(figsize=(10, 7))
    sns.scatterplot(data=df, x='Runs', y='Ave', hue='cluster_id', palette='Set1')
    plt.title('Player Clustering by Runs vs Average')
    plt.xlabel('Runs')
    plt.ylabel('Average')
    plt.legend(title='Cluster')
    plt.show()
    
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='cluster_id', order=labels)
    plt.title('Distribution of Players Across Clusters')
    plt.xlabel('Cluster ID')
    plt.ylabel('Number of Players')
    plt.show()

def save_results(df, labels, summary):
    output_dir = '/tmp/cricket_estimator_output'
    os.makedirs(output_dir, exist_ok=True)
    result = {
        'k': df['cluster_id'].nunique(),
        'clusters': list(set(labels)),
        'summary': summary,
        'labels': labels.tolist()
    }
    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Results saved to {output_dir}/results.json")

def create_monitoring_config():
    config = {
        'alert_threshold': 0.5,
        'interval': 60,
        'deployment_status': 'pending'
    }
    with open(os.path.join(output_dir, 'monitoring_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    print("Monitoring config created")

def main():
    df = load_data()
    df_scaled = preprocess_data(df)
    labels = cluster_and_analyze(df_scaled)
    generate_visualizations(df, labels)
    save_results(df, labels, labels)
    create_monitoring_config()
    print("Deployment script created successfully!")
    print(f"Output directory: {output_dir}")
    print(f"Results file: {os.path.join(output_dir, 'results.json')}")

if __name__ == '__main__':
    main()
