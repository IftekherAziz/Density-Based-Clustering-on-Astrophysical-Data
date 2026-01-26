# Density-Based Clustering on Astrophysical Data

## Uncertainty-Aware DBSCAN for Stellar Clustering with Missing Radial Velocity Data

## Problem Statement

- Gaia satellite provides precise astrometric data for billions of stars
- Full 6D phase-space clustering (position + velocity) requires radial velocity (RV)
- **~80% of stars lack RV measurements** in Gaia data
- Traditional DBSCAN discards these stars, losing valuable cluster members

## Research Objective

Develop an uncertainty-aware distance metric for DBSCAN that can cluster stars even when radial velocity is missing, utilizing tangential velocity components instead.

---

## Methodology

### 1. Synthetic Gaia-like Data Generation

- 10,000-25,000 synthetic stars
- 90% noise (field stars), 10% in 5 clusters
- ~20% have full RV, ~80% only tangential velocities
- Realistic uncertainties and correlations

### 2. Distance Metric Innovation

- **With RV**: Standard Euclidean distance in velocity space
- **Without RV**: Projects velocity difference onto local coordinate system (radial + 2 tangential directions)
- Missing radial component gets very high uncertainty (σ = 10⁶) → effectively ignored
- Tangential components remain informative

### 3. Implementation

- **CPU**: NumPy + Numba (JIT-compiled parallel loops)
- **GPU**: CuPy + cuML RAPIDS (vectorized operations)

---

## Key Results

| Method                  | Data Used            | ARI  | Runtime (10K stars)      |
| ----------------------- | -------------------- | ---- | ------------------------ |
| DBSCAN (Euclidean, 6D)  | ~20% with full RV    | 0.99 | 0.01s (CPU)              |
| HDBSCAN (Euclidean, 6D) | ~20% with full RV    | 0.96 | 0.04s (CPU)              |
| **Uncertainty DBSCAN**  | **100% (all stars)** | 0.62 | 12.7s (CPU) / 4.0s (GPU) |

**GPU Speedup**: 10-25x faster than CPU for distance computation

### Runtime Comparison (CPU vs GPU)

| Dataset | CPU Total (s) | GPU Total (s) | Speedup |
| ------- | ------------- | ------------- | ------- |
| 2,000   | 0.42          | 0.17          | 2.4x    |
| 10,000  | 11.53         | 0.82          | 14.1x   |
| 20,000  | 49.41         | 2.71          | 18.2x   |
| 25,000  | 129.70        | 4.08          | 31.8x   |

---

## Technical Components

### 1. AstroDataGenerator Class

- Generates bent/random-walk clusters
- Cartesian ↔ Spherical coordinate conversion
- Simulates Gaia-like RV availability patterns

### 2. Uncertainty Distance Metric

- `local_basis()`: Builds orthonormal coordinate system per star
- `uncertainty_distance()`: Computes asymmetric distance handling missing RV
- `build_distance_matrix()`: O(n²) pairwise computation

### 3. Evaluation Metrics

- ARI, NMI, AMI with noise-to-singleton conversion
- Precision/Recall for cluster membership
- k-distance plots for eps parameter selection

---

## Project Structure

| File                              | Description                          |
| --------------------------------- | ------------------------------------ |
| `CPU_Uncertainity_DBSCAN.ipynb`   | CPU implementation with Numba        |
| `uncertainity-dbscan-on-gpu.ipynb`| GPU implementation with RAPIDS cuML  |

---

## Dependencies

### CPU Dependencies

```txt
numpy
pandas
matplotlib
scikit-learn
numba
hdbscan
```

### GPU Dependencies

```txt
cupy
cuml
cudf
CUDA 12.x
Tesla T4 or better GPU
```

---

## Usage

### CPU Example

```python
from sklearn.cluster import DBSCAN

# Build uncertainty-aware distance matrix
D = build_distance_matrix(positions, velocities, has_rv,
                          sigma_r=3.0, sigma_t=0.8, sigma_r_missing=1e6)

# Run DBSCAN with precomputed distances
db = DBSCAN(eps=0.4, min_samples=10, metric='precomputed')
labels = db.fit_predict(D)
```

### GPU Example

```python
import cupy as cp
from cuml.cluster import DBSCAN as cuDBSCAN

# Transfer to GPU and build distance matrix
D_gpu = build_distance_matrix_gpu(positions_gpu, velocities_gpu, has_rv_gpu)

# Run DBSCAN on GPU
db = cuDBSCAN(eps=0.3, min_samples=10, metric='precomputed')
labels = db.fit_predict(D_gpu)
```

---

## Future Work

- Test on real Gaia DR3 data
- Optimize distance matrix computation (approximate methods)
- Adaptive eps selection based on local density
- Integration with HDBSCAN uncertainty metric

---

## References

- Gaia Collaboration: [Gaia DR3](https://www.cosmos.esa.int/web/gaia/dr3)
- DBSCAN: Ester et al. (1996)
- HDBSCAN: Campello et al. (2013)
- RAPIDS cuML: [https://rapids.ai/](https://rapids.ai/)
