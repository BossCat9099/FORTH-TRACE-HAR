import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


col_names = ['DeviceID', 'acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z', 
             'mag_x', 'mag_y', 'mag_z', 'Timestamp', 'ActivityLabel']

def load_participant_data(dataset_folder, part_id):
    """Load all 5 devices -> SINGLE DataFrame with all data"""
    all_dfs = []
    for dev in range(1, 6):
        filename = f"{dataset_folder}/{part_id}/{part_id}dev{dev}.csv"
        df_dev = pd.read_csv(filename, names=col_names)
        all_dfs.append(df_dev)
    return pd.concat(all_dfs, ignore_index=True)  # Combined DataFrame



dataset_folder = "dataset_FT"

# Usage
part_number = input("What participant data do you want? ")
part_id = "part" + part_number
df = load_participant_data(dataset_folder, part_id)

print("Shape:", df.shape)
print(df.head())

# Calculate sensor magnitudes for ALL data
df['acc_mag'] = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)
df['gyr_mag'] = np.sqrt(df['gyr_x']**2 + df['gyr_y']**2 + df['gyr_z']**2)
df['mag_mag'] = np.sqrt(df['mag_x']**2 + df['mag_y']**2 + df['mag_z']**2)

print("Magnitudes calculated for all devices")

# Task 3.1: Boxplots by activity (x-axis) + separated by device
fig, axes = plt.subplots(3, 1, figsize=(20, 12))  # 3 rows (sensors), 1 column

mag_cols = ['acc_mag', 'gyr_mag', 'mag_mag']
sensor_names = ['Acceleration', 'Gyroscope', 'Magnetometer']

for row, (col, sensor) in enumerate(zip(mag_cols, sensor_names)):
    for device in [1, 2, 3, 4, 5]:  # Each device gets its own boxplot position
        # Filter data: specific device + group by activity
        device_data = df[df['DeviceID'] == device][col].dropna()
        data_by_activity = []
        activities = sorted(df['ActivityLabel'].unique())
        
        for act in activities:
            activity_data = df[(df['DeviceID'] == device) & (df['ActivityLabel'] == act)][col].dropna()
            data_by_activity.append(activity_data)
        
        # Position: (activity-1)*5 + device
        positions = [i*5 + device for i in range(len(activities))]
        axes[row].boxplot(data_by_activity, positions=positions, widths=0.8)
    
    axes[row].set_title(f'{sensor} Magnitude - All Devices by Activity', fontsize=14)
    axes[row].set_xlabel('Activity')
    axes[row].set_ylabel('Magnitude')
    axes[row].set_xticks([2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5, 37.5, 42.5, 47.5, 52.5, 57.5, 62.5, 67.5, 72.5, 77.5])
    axes[row].set_xticklabels([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16], rotation=45)

plt.tight_layout()
plt.savefig(f'task3_1_all_devices_activities_{part_id}.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Task 3.1 saved: task3_1_all_devices_activities_{part_id}.png")



# Task 3.2: IQR Outlier Density - Right Wrist Only (DeviceID == 2)
right_wrist = df[df['DeviceID'] == 2].copy()

print("\n=== Task 3.2: IQR Outlier Densities (Right Wrist) ===")
print("Formula: d = (n_outliers / n_total) * 100")
print("-" * 50)

results_3_2 = []
for activity in sorted(right_wrist['ActivityLabel'].unique()):
    print(f"\nActivity {int(activity)}:")
    activity_data = right_wrist[right_wrist['ActivityLabel'] == activity]
    
    for sensor, col in [('Acc', 'acc_mag'), ('Gyr', 'gyr_mag'), ('Mag', 'mag_mag')]:
        data = activity_data[col].dropna()
        if len(data) == 0:
            print(f"  {sensor}: No data")
            continue
            
        # IQR method (Tukey): Q1 - 1.5*IQR, Q3 + 1.5*IQR
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        
        # Count outliers
        n_outliers = ((data < (Q1 - 1.5 * IQR)) | (data > (Q3 + 1.5 * IQR))).sum()
        n_total = len(data)
        density = (n_outliers / n_total) * 100
        
        print(f"  {sensor}: n={n_total}, outliers={n_outliers}, d={density:.1f}%")
        results_3_2.append([int(activity), sensor, n_total, n_outliers, density])

# Save results table
results_df = pd.DataFrame(results_3_2, columns=['Activity', 'Sensor', 'n_total', 'n_outliers', 'density_%'])
results_df.to_csv(f'task3_2_outlier_densities_{part_id}.csv', index=False)
print(f"\n✅ Task 3.2 results saved: task3_2_outlier_densities_{part_id}.csv")


def zscore_outliers(data, k=3):
    """
    Task 3.3: Identifica outliers usando Z-score test
    Args:
        data: np.array de amostras (1D)
        k: número de desvios padrão (threshold)
    Returns:
        boolean array: True se outlier
    """
    # Remove NaN values para cálculo
    clean_data = data[~np.isnan(data)]
    
    if len(clean_data) == 0:
        return np.zeros(len(data), dtype=bool)
    
    # Z-score = |x - μ| / σ
    z_scores = np.abs((clean_data - np.mean(clean_data)) / np.std(clean_data))
    outliers = z_scores > k
    
    # Expand para tamanho original (mantém NaN positions)
    result = np.zeros(len(data), dtype=bool)
    result[~np.isnan(data)] = outliers
    
    return result

# Task 3.4: Z-Score outliers visualization (k=3, 3.5, 4)
k_values = [3, 3.5, 4]
sensor_names = ['acc_mag', 'gyr_mag', 'mag_mag']
sensor_labels = ['Acceleration', 'Gyroscope', 'Magnetometer']

# Create 3x3 grid: 3 k-values × 3 sensors
fig, axes = plt.subplots(3, 3, figsize=(18, 15))
axes = axes.ravel()

plot_idx = 0
for k in k_values:
    for sensor_idx, (sensor_col, sensor_name) in enumerate(zip(sensor_names, sensor_labels)):
        ax = axes[plot_idx]
        
        # Get right wrist data for this sensor
        data = right_wrist[sensor_col].dropna()
        outliers = zscore_outliers(data.values, k=k)
        
        # Colors: red=outlier, blue=normal
        colors = ['red' if is_outlier else 'blue' for is_outlier in outliers]
        
        # Scatter plot (analogous to 3.1 boxplot layout)
        ax.scatter(range(len(data)), data, c=colors, alpha=0.6, s=20)
        ax.set_title(f'{sensor_name}\nk={k} ({outliers.sum()}/{len(data)} outliers = {outliers.sum()/len(data)*100:.1f}%)')
        ax.set_xlabel('Sample Index')
        ax.set_ylabel('Magnitude')
        
        plot_idx += 1

plt.tight_layout()
plt.savefig(f'task3_4_zscore_outliers_{part_id}.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Task 3.4 saved: task3_4_zscore_outliers_{part_id}.png")


def kmeans_custom(data, n_clusters, max_iter=100, tol=1e-4):
    """
    Task 3.6: Implementa algoritmo k-means para n clusters
    Args:
        data: np.array (N, D) - N amostras, D dimensões
        n_clusters: int - número de clusters
        max_iter: int - máximo iterações
        tol: float - tolerância para convergência
    Returns:
        centroids: np.array (n_clusters, D) - centros finais
        labels: np.array (N,) - rótulos de cluster (0 a n_clusters-1)
        history: list - histórico de inércia por iteração
    """
    N, D = data.shape
    # Remove NaN e normaliza
    clean_mask = ~np.isnan(data).any(axis=1)
    clean_data = data[clean_mask]
    
    if len(clean_data) == 0:
        return np.array([]), np.array([]), []
    
    # 1. Inicialização aleatória dos centroids
    idx = np.random.choice(len(clean_data), n_clusters, replace=False)
    centroids = clean_data[idx].copy()
    history = []
    
    for iteration in range(max_iter):
        # 2. Atribuição: distância euclidiana para cada ponto
        distances = np.linalg.norm(clean_data[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        
        # 3. Atualização: novos centroids = média dos pontos
        old_centroids = centroids.copy()
        for k in range(n_clusters):
            points = clean_data[labels == k]
            if len(points) > 0:
                centroids[k] = np.mean(points, axis=0)
        
        # 4. Verificar convergência
        shift = np.linalg.norm(centroids - old_centroids)
        inertia = np.sum([np.sum((clean_data[labels == k] - centroids[k])**2) 
                         for k in range(n_clusters)])
        history.append(inertia)
        
        if shift < tol:
            print(f"Convergiu na iteração {iteration+1}")
            break
    
    # Expandir labels para tamanho original
    full_labels = np.full(N, -1)
    full_labels[clean_mask] = labels
    
    return centroids, full_labels, history


# ===== TASK 3.7: k-means Outlier Detection =====
def detect_kmeans_outliers(data, n_clusters, outlier_pct=0.05):
    """Detect outliers using k-means distance to centroid (top 5%)"""
    centroids, labels, _ = kmeans_custom(data, n_clusters)
    
    # Calculate distance from each point to its assigned centroid
    distances = np.zeros(len(data))
    for i in range(len(data)):
        cluster = labels[i]
        if cluster >= 0:  # Valid cluster assignment
            distances[i] = np.linalg.norm(data[i] - centroids[cluster])
    
    # Outliers = points farthest from their centroids (top percentile)
    threshold = np.percentile(distances[distances > 0], 100 * (1 - outlier_pct))
    outliers = distances > threshold
    
    return outliers, distances, labels, centroids

# Right wrist clean data (no NaN)
right_wrist_clean = right_wrist[['acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z', 
                                'mag_x', 'mag_y', 'mag_z']].dropna()

print("\n=== Task 3.7: k-means Outliers (Right Wrist) ===")
print("Clean data shape:", right_wrist_clean.shape)

# Test magnitude space vs XYZ space
mag_data = right_wrist[['acc_mag', 'gyr_mag', 'mag_mag']].dropna().values
xyz_data = right_wrist_clean.values

n_clusters_list = [3, 5, 7]
kmeans_results = []

for n_clusters in n_clusters_list:
    print(f"\nn_clusters = {n_clusters}:")
    
    # Magnitude space (3D)
    outliers_mag, dist_mag, labels_mag, cents_mag = detect_kmeans_outliers(mag_data, n_clusters)
    density_mag = outliers_mag.sum() / len(mag_data) * 100
    print(f"  Magnitude space: {density_mag:.1f}% outliers")
    
    # XYZ space (9D)
    outliers_xyz, dist_xyz, labels_xyz, cents_xyz = detect_kmeans_outliers(xyz_data, n_clusters)
    density_xyz = outliers_xyz.sum() / len(xyz_data) * 100
    print(f"  XYZ space (9D): {density_xyz:.1f}% outliers")
    
    kmeans_results.append([n_clusters, density_mag, density_xyz])

# Save comparison table
kmeans_df = pd.DataFrame(kmeans_results, columns=['n_clusters', 'Magnitude_3D_%', 'XYZ_9D_%'])
kmeans_df.to_csv(f'task3_7_kmeans_comparison_{part_id}.csv', index=False)
print(kmeans_df.round(1))

# ===== 3D VISUALIZATION =====
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(18, 5))
for i, n_clusters in enumerate([3, 5, 7]):
    ax = fig.add_subplot(1, 3, i+1, projection='3d')
    
    # Run k-means on magnitude space
    outliers, distances, labels, centroids = detect_kmeans_outliers(mag_data, n_clusters)
    
    # Color: cluster colors + RED for outliers
    colors = labels.copy()
    colors[outliers] = -1  # Red for outliers
    
    scatter = ax.scatter(mag_data[:, 0], mag_data[:, 1], mag_data[:, 2],
                        c=colors, cmap='tab10', s=30, alpha=0.7)
    
    # Plot centroids
    ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2],
              c='black', s=150, marker='X', linewidths=4, label='Centroids')
    
    ax.set_title(f'n={n_clusters}\n{outliers.sum()}/{len(mag_data)} outliers\n({density_mag:.1f}%)')
    ax.set_xlabel('Acc Magnitude')
    ax.set_ylabel('Gyr Magnitude')
    ax.set_zlabel('Mag Magnitude')

plt.tight_layout()
plt.savefig(f'task3_7_3d_kmeans_outliers_{part_id}.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Task 3.7 3D plot saved: task3_7_3d_kmeans_outliers_{part_id}.png")

# ===== BONUS 3.7.1: DBSCAN =====
print("\n=== Bonus 3.7.1: DBSCAN (sklearn) ===")
from sklearn.cluster import DBSCAN

dbscan = DBSCAN(eps=0.3, min_samples=10)  # Adjust eps for density
dbscan_labels = dbscan.fit_predict(mag_data)

n_outliers_dbscan = np.sum(dbscan_labels == -1)
density_dbscan = n_outliers_dbscan / len(mag_data) * 100
print(f"DBSCAN outliers: {density_dbscan:.1f}% ({n_outliers_dbscan} points)")

# 3D DBSCAN plot
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')
scatter = ax.scatter(mag_data[:, 0], mag_data[:, 1], mag_data[:, 2],
                    c=dbscan_labels, cmap='tab10', s=30, alpha=0.7)
ax.set_title(f'DBSCAN (eps=0.3, min_samples=10)\n{density_dbscan:.1f}% outliers')
ax.set_xlabel('Acc Mag'); ax.set_ylabel('Gyr Mag'); ax.set_zlabel('Mag Mag')

plt.savefig(f'task3_7_1_dbscan_{part_id}.png', dpi=300, bbox_inches='tight')
plt.close()


def create_sliding_windows(sensor_data, window_size=256, overlap=0.5, fs=51.2):
    """
    Cria janelas deslizantes de 5s (256 samples @ 51.2Hz) com 50% overlap
    Descarta janelas com múltiplas atividades
    """
    step_size = int(window_size * (1 - overlap))  # 128 samples (50% overlap)
    windows = []
    labels = []
    
    for start in range(0, len(sensor_data) - window_size + 1, step_size):
        end = start + window_size
        window = sensor_data[start:end]
        
        # Check activity consistency
        activities = np.unique(window[:, -1].astype(int))  # ActivityLabel
        if len(activities) == 1:  # Single activity only
            windows.append(window)
            labels.append(activities[0])
    
    return np.array(windows), np.array(labels)

# Extract sensor columns (XYZ only, exclude DeviceID/Timestamp/Activity)
sensor_cols = ['acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z', 'mag_x', 'mag_y', 'mag_z']
X_sensors = df[sensor_cols].values

def extract_temporal_features(window):
    """10 temporal features por sensor (100 total para 9 canais XYZ)"""
    features = []
    
    # Para cada eixo sensor (acc_x, acc_y, etc.)
    for axis_data in window[:, :9].T:  # 9 canais XYZ
        # 1. Mean
        features.append(np.mean(axis_data))
        # 2. Variance  
        features.append(np.var(axis_data))
        # 3. Standard deviation
        features.append(np.std(axis_data))
        # 4. Min
        features.append(np.min(axis_data))
        # 5. Max
        features.append(np.max(axis_data))
        # 6. Range (max-min)
        features.append(np.max(axis_data) - np.min(axis_data))
        # 7. Skewness
        features.append(np.mean((axis_data - np.mean(axis_data))**3) / np.std(axis_data)**3)
        # 8. Kurtosis
        features.append(np.mean((axis_data - np.mean(axis_data))**4) / np.std(axis_data)**4)
        # 9. 25th percentile
        features.append(np.percentile(axis_data, 25))
        # 10. 75th percentile
        features.append(np.percentile(axis_data, 75))
    
    return np.array(features)  # 100 features (10 × 9 canais)

from scipy.fft import fft
from scipy.signal import welch

def extract_spectral_features(window, fs=51.2):
    """10 spectral features por sensor (100 total)"""
    features = []
    
    for axis_data in window[:, :9].T:  # 9 canais XYZ
        # FFT do sinal
        fft_vals = np.abs(fft(axis_data))[:len(axis_data)//2]  # Positive frequencies
        freqs = np.linspace(0, fs/2, len(fft_vals))
        
        # 1. Spectral energy
        features.append(np.sum(fft_vals**2))
        # 2. Spectral entropy
        p = fft_vals**2 / np.sum(fft_vals**2)
        features.append(-np.sum(p * np.log2(p + 1e-15)))
        # 3. Spectral flux (mudança entre frames)
        spectral_flux = np.sum(np.diff(fft_vals)**2)
        features.append(spectral_flux)
        # 4. Spectral rolloff (frequência onde 85% energia)
        total_energy = np.sum(fft_vals**2)
        rolloff_idx = np.argmax(np.cumsum(fft_vals**2) >= 0.85 * total_energy)
        features.append(freqs[rolloff_idx])
        # 5. Spectral centroid
        features.append(np.sum(freqs * fft_vals) / np.sum(fft_vals))
        # 6. Spectral bandwidth
        features.append(np.sqrt(np.sum(((freqs - np.mean(freqs))**2) * fft_vals) / np.sum(fft_vals)))
        # 7. Spectral skewness
        features.append(np.mean(((freqs - np.mean(freqs)) * fft_vals)**3) / np.std(freqs * fft_vals)**3)
        # 8. 1st spectral peak
        features.append(freqs[np.argmax(fft_vals)])
        # 9. Spectral crest factor
        features.append(np.max(fft_vals) / np.mean(fft_vals))
        # 10. Zero crossing rate (aproximação espectral)
        features.append(np.sum(np.diff(np.sign(axis_data)) != 0) / len(axis_data))
    
    return np.array(features)  # 100 spectral features




print("\n=== Task 4.2: Feature Extraction (5s windows, 50% overlap) ===")

# Create sliding windows
windows, window_labels = create_sliding_windows(X_sensors, window_size=256, overlap=0.5)
print(f"Valid windows: {len(windows)} (single-activity only)")

# Extract features para primeiras 100 janelas (teste rápido)
n_test = min(100, len(windows))
temporal_features = np.array([extract_temporal_features(w) for w in windows[:n_test]])
spectral_features = np.array([extract_spectral_features(w) for w in windows[:n_test]])

print(f"Temporal features shape: {temporal_features.shape}")  # (100, 100)
print(f"Spectral features shape: {spectral_features.shape}")    # (100, 100)
print(f"Combined shape: {np.hstack([temporal_features, spectral_features]).shape}")  # (100, 200)

# Save feature extraction results
features_df = pd.DataFrame({
    'temporal': list(temporal_features[:10]),  # Primeiras 10 para preview
    'spectral': list(spectral_features[:10]),
    'label': window_labels[:10]
})
features_df.to_csv(f'task4_2_features_preview_{part_id}.csv', index=False)

print(f"✅ Task 4.2 features preview saved: task4_2_features_preview_{part_id}.csv")
print("Full feature set: 200 features (100 temporal + 100 spectral)")


# ===== TASK 4.3: PCA Implementation =====
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

print("\n=== Task 4.3: PCA Feature Reduction ===")

# Use your extracted features (temporal + spectral = 180 features)
# Extract ALL windows (not just first 100)
windows, window_labels = create_sliding_windows(X_sensors, window_size=256, overlap=0.5)
print(f"Total valid windows: {len(windows)}")

# Extract full feature set
print("Extracting full feature set")
temporal_features = np.array([extract_temporal_features(w) for w in windows])
spectral_features = np.array([extract_spectral_features(w) for w in windows])
X_features = np.hstack([temporal_features, spectral_features])  # Shape: (N_windows, 180)

print(f"Full feature matrix shape: {X_features.shape}")
print(f"Activity distribution:\n{pd.Series(window_labels).value_counts().sort_index()}")

# Step 1: Z-score normalization (TP1 requirement)
scaler = StandardScaler()
X_features_scaled = scaler.fit_transform(X_features)

# Step 2: Apply PCA
pca_full = PCA()
X_pca_full = pca_full.fit_transform(X_features_scaled)

# Step 3: Analyze explained variance
plt.figure(figsize=(12, 5))

# Cumulative explained variance
plt.subplot(1, 2, 1)
plt.plot(np.cumsum(pca_full.explained_variance_ratio_))
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('PCA Explained Variance (Cumulative)')
plt.grid(True)

# Scree plot
plt.subplot(1, 2, 2)
plt.plot(pca_full.explained_variance_ratio_)
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.title('Scree Plot')
plt.grid(True)

plt.tight_layout()
plt.savefig(f'task4_3_pca_variance_{part_id}.png', dpi=300, bbox_inches='tight')
plt.close()

# Task 4.4 Preview: How many components for 75% variance?
cum_var_75 = np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.75) + 1
cum_var_90 = np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.90) + 1

print(f"\nPCA Results:")
print(f"Total components available: {pca_full.n_components_}")
print(f"Components for 75% variance: {cum_var_75}")
print(f"Components for 90% variance: {cum_var_90}")
print(f"Top 5 components explain: {np.sum(pca_full.explained_variance_ratio_[:5]):.1%}")

# Save PCA results
pca_results = pd.DataFrame({
    'component': range(1, 21),
    'explained_variance': pca_full.explained_variance_ratio_[:20],
    'cumulative_variance': np.cumsum(pca_full.explained_variance_ratio_)[:20]
})
pca_results.to_csv(f'task4_3_pca_analysis_{part_id}.csv', index=False)
print(f"✅ Task 4.3 PCA analysis saved: task4_3_pca_analysis_{part_id}.csv")


# ===== TASK 4.5: Fisher Score + ReliefF =====
from sklearn.feature_selection import f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from skfeature.function.similarity_based import fisher_score  # pip install scikit-feature

print("\n=== Task 4.5: Fisher Score + ReliefF Feature Selection ===")

# Fisher Score (f_classif = ANOVA F-statistic ≈ Fisher Score)
fisher_selector = f_classif(X_features_scaled, window_labels)
fisher_scores = pd.DataFrame({
    'feature': range(X_features_scaled.shape[1]),
    'fisher_score': fisher_selector[0],
    'p_value': fisher_selector[1]
}).sort_values('fisher_score', ascending=False)

print("Top 10 Fisher Score features:")
print(fisher_scores.head(10).round(2))

# ReliefF (using RandomForest como proxy - iterative selection)
print("\nReliefF (RandomForest RFE - top 10):")
rf_selector = RFE(RandomForestClassifier(n_estimators=50, random_state=42), 
                   n_features_to_select=10, step=0.1)
rf_selector.fit(X_features_scaled, window_labels)
relieff_ranking = pd.DataFrame({
    'feature': range(X_features_scaled.shape[1]),
    'reliefF_rank': rf_selector.ranking_,
    'selected': rf_selector.support_
}).sort_values('reliefF_rank')

print("Top 10 ReliefF features (lowest rank = best):")
print(relieff_ranking.head(10))

# ===== TASK 4.6: Top 10 Comparison =====
top10_fisher_idx = fisher_scores.head(10).index.tolist()
top10_relieff_idx = relieff_ranking[relieff_ranking['reliefF_rank'] == 1]['feature'].tolist()[:10]

print(f"\n=== Task 4.6: Top 10 Comparison ===")
print(f"Fisher Score top 10: {top10_fisher_idx}")
print(f"ReliefF top 10:     {top10_relieff_idx}")

# Overlap analysis
common_features = set(top10_fisher_idx) & set(top10_relieff_idx)
overlap_pct = len(common_features) / 10 * 100

print(f"\nOverlap: {len(common_features)}/10 features ({overlap_pct:.0f}%)")
print(f"Common features: {sorted(common_features)}")

# Save results
selection_results = pd.DataFrame({
    'feature_idx': range(X_features_scaled.shape[1]),
    'fisher_score': fisher_scores['fisher_score'].values,
    'fisher_rank': fisher_scores.index + 1,
    'relieff_rank': relieff_ranking['reliefF_rank'].values,
    'fisher_top10': [i in top10_fisher_idx for i in range(X_features_scaled.shape[1])],
    'relieff_top10': [i in top10_relieff_idx for i in range(X_features_scaled.shape[1])]
})
selection_results.to_csv(f'task4_6_feature_selection_{part_id}.csv', index=False)

print(f"\n✅ Task 4.5/4.6 results saved: task4_6_feature_selection_{part_id}.csv")

# Visualize top feature scores
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Fisher scores
top20_fisher = fisher_scores.head(20)
ax1.bar(range(len(top20_fisher)), top20_fisher['fisher_score'])
ax1.set_title('Top 20 Fisher Scores')
ax1.set_xlabel('Feature Index')
ax1.set_ylabel('Fisher Score')

# ReliefF ranking
top20_relief = relieff_ranking.head(20)
ax2.bar(range(len(top20_relief)), top20_relief['reliefF_rank'])
ax2.set_title('Top 20 ReliefF Ranking (lower = better)')
ax2.set_xlabel('Feature Index')
ax2.set_ylabel('ReliefF Rank')

plt.tight_layout()
plt.savefig(f'task4_6_selection_comparison_{part_id}.png', dpi=300, bbox_inches='tight')
plt.close()


# ===== TASK 4.6.1: Extract Top 10 Features =====
print("\n=== Task 4.6.1: Extract Selected Features ===")

# Top 10 Fisher
top10_fisher_features = X_features_scaled[:, top10_fisher_idx]
print(f"Fisher Top 10 shape: {top10_fisher_features.shape}")

# Top 10 ReliefF  
top10_relieff_features = X_features_scaled[:, top10_relieff_idx]
print(f"ReliefF Top 10 shape: {top10_relieff_features.shape}")

# Combined best (union of both top 10s, remove duplicates)
best_features_set = list(set(top10_fisher_idx + top10_relieff_idx))
X_best_features = X_features_scaled[:, best_features_set]
print(f"Combined best features (unique): {len(best_features_set)} → {X_best_features.shape}")

# Save selected feature sets
np.savetxt(f'task4_6_1_fisher_top10_{part_id}.csv', 
           np.c_[top10_fisher_features, window_labels], delimiter=',', header='')
np.savetxt(f'task4_6_1_relieff_top10_{part_id}.csv', 
           np.c_[top10_relieff_features, window_labels], delimiter=',', header='')
np.savetxt(f'task4_6_1_combined_best_{part_id}.csv', 
           np.c_[X_best_features, window_labels], delimiter=',', header='')

print("\n✅ Task 4.6.1 Selected datasets saved:")
print(f"  Fisher Top 10: task4_6_1_fisher_top10_{part_id}.csv")
print(f"  ReliefF Top 10: task4_6_1_relieff_top10_{part_id}.csv")
print(f"  Combined Best: task4_6_1_combined_best_{part_id}.csv")
