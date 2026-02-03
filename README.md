# FORTH-TRACE-HAR: - Complete Analysis Pipeline


**Full implementation of ECACEA TP1 Part A** using **Participant 0** from the [FORTH-TRACE dataset](https://zenodo.org/records/841301). End-to-end pipeline for **data preprocessing, outlier detection, feature extraction, and selection** preparing for HAR classification.

> **Scope**: Participant 0 analysis (265,344 samples across 5 wearable sensors). Scalable to all 15 participants.

## 🎯 Pipeline Architecture

```
Raw CSV Data (265k samples, 51.2Hz)
    ↓ Tasks 3.1-3.7: Outlier Detection & Data Quality
Sensor Magnitudes → Custom k-means/Z-score → Clean Signals
    ↓ Task 4.2: 5s Sliding Windows (50% Overlap)
1,670 Pure Single-Activity Segments
    ↓ Task 4.2: 180 Temporal + Spectral Features
    ↓ Task 4.3: Z-score Normalization + PCA
180 → 11 Dimensions (75% Variance Preserved)
    ↓ Tasks 4.5-4.6: Fisher Score + ReliefF Selection
**Classification-Ready: 10 Optimal Features**
```

## 📊 Participant 0 Key Results

### **Outlier Analysis Highlights**
```
Right Wrist (DeviceID=2) - IQR Method:
Activity 8 (Stand→Sit): **30.2%** acceleration outliers
Activity 11: **25.0%** magnetometer outliers
Magnetometer: **Cleanest** (<1% average)
```
- **Custom k-means**: **Stable 5.0%** outliers (n=3,5,7) ![3D Clusters](task3_7_3d_kmeans_outliers_part0.png)
- **Z-Score**: k=3,3.5,4 validation ![Z-Score](task3_4_zscore_outliers_part0.png)
- **DBSCAN Bonus**: **25.5%** density outliers ![DBSCAN](task3_7_1_dbscan_part0.png)

### **Feature Engineering Achievements**
```
1,670 valid 5s windows extracted (50% overlap)
180 features: 90 temporal + 90 spectral (10 metrics × 9 XYZ channels)

PCA Compression:
✅ **11 components** = 75% variance (**94% reduction**!)
✅ Top 5 components: **62.1%** variance
```
![PCA Analysis](task4_3_pca_variance_part0.png)

**Feature Selection** ![Fisher vs ReliefF](task4_6_selection_comparison_part0.png):
```
Fisher Top 10: [172,170,10,110,102,112,100,19,18,28]
ReliefF Top 10: [10,83,100,80,89,88,84,170,176,172]
✅ Overlap: **40%** → Robust **[10,100,170,172]**
```

## 🔬 Implementation Details

### **Custom Algorithms**
```
✅ k-means from scratch (NumPy only, ~30 iterations convergence)
✅ Z-score outlier detection (k-parameterized)
✅ Sliding window generator (5s, 50% overlap, activity purity check)
```

### **Feature Set** (Zhang & Sawchuk 2011)
```
Temporal (10/axis): mean,var,std,min,max,range,skew,kurtosis,Q1,Q3
Spectral (10/axis): energy,entropy,flux,rolloff,centroid,f1_peak,...
Total: **180 discriminative features**
```

## 📈 Quantitative Summary

| Analysis | Metric | Result |
|----------|--------|--------|
| **Outliers** | IQR (Activity 8) | **30.2%** |
| **Clustering** | k-means stability | **5.0%** (n=3-7) |
| **Features** | Raw → PCA 75% | **180 → 11** |
| **Selection** | Fisher/ReliefF overlap | **40%** |
| **Windows** | Valid segments | **1,670** |

## 🖼️ Visual Results Gallery

### **Data Quality Analysis**
![All Devices Boxplots](task3_1_all_devices_activities_part0.png)

### **Advanced Outlier Detection**
![k-means 3D](task3_7_3d_kmeans_outliers_part0.png)      ![DBSCAN](task3_7_1_dbscan_part0.png)

### **Feature Engineering**
![PCA Scree Plot](task4_3_pca_variance_part0.png)           ![Selection Comparison](task4_6_selection_comparison_part0.png)

## 🛠️ One-Command Reproduction

```bash
# Clone & run Participant 0 analysis
git clone <this-repo>
cd FORTH-TRACE-HAR
pip install numpy scipy matplotlib scikit-learn scikit-feature
python mainActivity.py  # Enter: "0"
```

## 📁 Generated Artifacts (Participant 0)

```
📊 task3_2_outlier_densities_part0.csv (activity-wise)
📊 task4_6_feature_selection_part0.csv (180 rankings)
📊 task4_6_1_combined_best_part0.csv (16 features, classification-ready!)
🖼️  Six high-resolution analysis plots
```

## 🔮 Part B Preview (Classification)
```
Datasets ready for:
✅ Activities 1-7 (Part B requirement)
✅ 16 optimal features (combined selection)
✅ PCA 90% variant (29 dims)
✅ Within/between-subject splits

Next: SMOTE + HARNet + k-NN classifier
```

## 🏗️ Technology Stack
```
Core: NumPy, SciPy, Matplotlib, scikit-learn
Custom: k-means/Z-score/windowing algorithms
Platform: Pop!_OS, Python 3.13, AMD RX6600
```

## 📈 Scalability
```
✅ Complete analysis: Participant 0
🔄 Extend to 1-14: mainActivity.py [0-14]
🔄 Part B classification pipeline ready
```
