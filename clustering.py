import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from yellowbrick.cluster import KElbowVisualizer
import os

def run_clustering_analysis():
    # --- Data Preparation ---
    file_path = "dataset/22070521075_CA1_EDA.csv"
    df = pd.read_csv(file_path)

    # Cleaning and Feature Selection (using all crime count columns)
    df['kidnapping_for_ransom'] = df['kidnapping_for_ransom'].fillna(0.0)
    crime_columns = df.columns[7:].tolist()
    X_cluster = df[crime_columns].copy()

    # Ensure all data is clean (though we already imputed the one NaN column, this is good practice)
    imputer = SimpleImputer(strategy='constant', fill_value=0)
    X_imputed = imputer.fit_transform(X_cluster)

    # Scaling the crime features is critical for clustering
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # --- 1. Elbow Method to Find Optimal K ---
    # Use a range of K from 2 to 15
    model = KMeans(random_state=42, n_init=10)
    plt.figure(figsize=(10, 6))
    visualizer = KElbowVisualizer(model, k=(2, 15), timings=False)
    visualizer.fit(X_scaled)
    visualizer.ax.set_title('Elbow Method for Optimal K')
    visualizer.ax.set_ylabel('Inertia (Within-cluster Sum of Squares)')
    if not os.path.exists('images'):
        os.makedirs('images')
    plt.savefig('images/clustering_elbow_method.png')
    plt.close()

    optimal_k = visualizer.elbow_value_

    # --- 2. K-Means Clustering ---
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)

    # --- 3. Cluster Interpretation ---
    cluster_profiles = df.groupby('Cluster')[crime_columns].mean()

    def get_top_features(series):
        return series.nlargest(5).to_dict()

    top_features_by_cluster = cluster_profiles.apply(get_top_features, axis=1)

    # --- 4. Visualization of Cluster Profiles ---
    cluster_centers_df = pd.DataFrame(kmeans.cluster_centers_, columns=crime_columns)

    high_variance_features = cluster_centers_df.var().sort_values(ascending=False).head(5).index.tolist()

    plt.figure(figsize=(12, 8))
    cluster_centers_df[high_variance_features].T.plot(kind='bar', figsize=(14, 7))
    plt.title('Cluster Centers Profile (Top 5 Distinguishing Crimes - Scaled)', fontsize=14)
    plt.xlabel('Crime Type (Feature)', fontsize=12)
    plt.ylabel('Scaled Incident Count (Mean)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Cluster ID')
    plt.tight_layout()
    plt.savefig('images/clustering_cluster_profiles.png')
    plt.close()

    return optimal_k, cluster_profiles, top_features_by_cluster

if __name__ == '__main__':
    optimal_k, cluster_profiles, top_features_by_cluster = run_clustering_analysis()
    print(f"\nOptimal K determined by the Elbow Method: {optimal_k}")
    print("\n--- Cluster Analysis (Averaged Crime Profile) ---")
    print(cluster_profiles.to_markdown())
    print("\nTop 5 Average Crime Counts by Cluster:")
    for cluster_id, features in top_features_by_cluster.items():
        print(f"\nCluster {cluster_id}:")
        for crime, count in features.items():
            print(f"  - {crime}: {count:.2f} incidents")
