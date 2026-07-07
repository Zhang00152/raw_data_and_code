"""
Ordinary Kriging Interpolation for Temperature Field Prediction

Kriging is a geostatistical interpolation method based on Gaussian process
regression. It estimates the value at an unobserved location as a weighted sum
of observed values, with weights determined by a spatial variogram model.

This implementation:
  - Extracts non-zero temperature points from channel 0 as "known observations"
  - For each query point, selects the nearest K known points
  - Fits a spherical variogram model
  - Solves the ordinary kriging linear system to produce the prediction

Since this is a classical method (not a neural network), it operates in eval-only
mode: no training phase, just direct prediction on test data.

Dependencies: numpy, scipy (for efficient nearest-neighbor and linear algebra)

作者: 根据您的要求创建
日期: 2026-06-20
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import solve
import os
import argparse
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ========================
# 1. Variogram Model
# ========================
def spherical_variogram(h, nugget, sill, range_val):
    """
    Spherical variogram model: gamma(h) = nugget + sill * phi(h/range)
    where phi(t) = 1.5*t - 0.5*t^3 for t <= 1, 1 otherwise.
    """
    h = np.asarray(h, dtype=np.float64)
    t = h / range_val
    t = np.clip(t, 0.0, 1.0)
    return nugget + sill * (1.5 * t - 0.5 * t ** 3)


def empirical_variogram(points, values, max_dist=None, n_bins=20):
    """
    Compute empirical variogram from known points.

    Returns:
        bins: center of each distance bin
        gamma: empirical semivariance for each bin
    """
    n = len(points)
    if n > 500:
        # Subsample for efficiency
        idx = np.random.choice(n, 500, replace=False)
        points = points[idx]
        values = values[idx]
        n = 500

    diffs = points[:, None, :] - points[None, :, :]
    dists = np.sqrt(np.sum(diffs ** 2, axis=-1))

    val_diffs = values[:, None] - values[None, :]
    semivars = 0.5 * val_diffs ** 2

    if max_dist is None:
        max_dist = np.percentile(dists[dists > 0], 70)

    bins = np.linspace(0, max_dist, n_bins + 1)
    gamma = np.zeros(n_bins)
    counts = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (dists > bins[i]) & (dists <= bins[i + 1])
        if mask.any():
            gamma[i] = np.mean(semivars[mask])
            counts[i] = mask.sum()

    bin_centers = (bins[:-1] + bins[1:]) / 2
    valid = counts > 0

    return bin_centers[valid], gamma[valid]


def fit_variogram(points, values):
    """
    Fit a spherical variogram model to the data.
    Returns (nugget, sill, range) parameters.
    """
    bins, gamma = empirical_variogram(points, values)

    if len(bins) < 3:
        return 0.01, np.var(values) * 0.5, 0.3

    # Simple fit: nugget = first gamma value, sill = variance, range = where gamma plateaus
    nugget = gamma[0] * 0.5
    sill = np.var(values)
    range_val = bins[-1] * 0.8 if len(bins) > 0 else 0.3

    # Refine with simple grid search
    best_err = float('inf')
    for r in np.linspace(bins[1] if len(bins) > 1 else 0.1, bins[-1] * 1.5, 10):
        pred = spherical_variogram(bins, nugget, sill, r)
        err = np.mean((pred - gamma) ** 2)
        if err < best_err:
            best_err = err
            range_val = r

    return max(nugget, 0.001), max(sill, 0.01), max(range_val, 0.05)


# ========================
# 2. Ordinary Kriging
# ========================
def ordinary_kriging(known_points, known_values, query_point, n_neighbors=150):
    """
    Perform ordinary kriging at a query point.

    Args:
        known_points:  (N, 3) coordinates of known observations [0,1]^3
        known_values:  (N,) temperature values
        query_point:   (3,) query coordinates [0,1]^3
        n_neighbors:   number of nearest neighbors to use

    Returns:
        prediction: float
    """
    query_point = np.asarray(query_point, dtype=np.float64).ravel()
    known_points = np.asarray(known_points, dtype=np.float64)
    known_values = np.asarray(known_values, dtype=np.float64)

    # Select nearest neighbors
    if len(known_points) > n_neighbors:
        tree = cKDTree(known_points)
        dists, idx = tree.query(query_point, k=n_neighbors)
        if n_neighbors == 1:
            idx = [idx]
            dists = [dists]
        neighbor_points = known_points[idx]
        neighbor_values = known_values[idx]
    else:
        neighbor_points = known_points
        neighbor_values = known_values

    M = len(neighbor_points)
    if M < 3:
        return float(np.mean(known_values)) if len(known_values) > 0 else 0.0

    # Fit variogram
    nugget, sill, range_val = fit_variogram(neighbor_points, neighbor_values)

    # Build distance matrix
    diffs = neighbor_points[:, None, :] - neighbor_points[None, :, :]
    dists = np.sqrt(np.sum(diffs ** 2, axis=-1))
    gamma_mat = spherical_variogram(dists, nugget, sill, range_val)

    # Kriging system: [Gamma  1] [w] = [gamma_0]
    #                  [1^T   0] [mu]   [1]
    A = np.zeros((M + 1, M + 1), dtype=np.float64)
    A[:M, :M] = gamma_mat
    A[:M, M] = 1.0
    A[M, :M] = 1.0
    A[M, M] = 0.0

    # Right-hand side
    q_diffs = query_point.reshape(1, 3) - neighbor_points
    q_dists = np.sqrt(np.sum(q_diffs ** 2, axis=1))
    b = np.zeros(M + 1, dtype=np.float64)
    b[:M] = spherical_variogram(q_dists, nugget, sill, range_val)
    b[M] = 1.0

    try:
        w = solve(A, b, assume_a='pos')
    except np.linalg.LinAlgError:
        # Fallback: IDW
        w_dist = 1.0 / (q_dists + 1e-6)
        w_dist /= w_dist.sum()
        return float(np.dot(w_dist, neighbor_values))

    prediction = np.dot(w[:M], neighbor_values)

    return float(prediction)


# ========================
# 3. Batch Processing
# ========================
def create_known_points_grid(mesh_size=(18, 34, 35)):
    """Pre-compute normalized grid coordinates for all voxels."""
    xs = np.arange(mesh_size[0], dtype=np.float32) / (mesh_size[0] - 1)
    ys = np.arange(mesh_size[1], dtype=np.float32) / (mesh_size[1] - 1)
    zs = np.arange(mesh_size[2], dtype=np.float32) / (mesh_size[2] - 1)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)  # (H,W,D,3)
    return grid.reshape(-1, 3).astype(np.float64)


def predict_single(field, query_coord, grid_points, n_neighbors=150):
    """
    Predict temperature for a single sample.

    Args:
        field: (4, H, W, D) physical field
        query_coord: (3,) normalized coordinates [0,1]
        grid_points: (N, 3) pre-computed grid coordinates
        n_neighbors: number of nearest neighbors for kriging

    Returns:
        predicted temperature (scaled by 1/100, matching the model output convention)
    """
    # Extract known points from sparse temperature field (channel 0)
    temp_field = field[0]  # (H, W, D) — sparse temperature, scaled by 1/100
    temp_flat = temp_field.ravel()

    # Known points: where temperature is not zero
    known_mask = np.abs(temp_flat) > 1e-8
    if known_mask.sum() < 3:
        return 0.0

    known_points = grid_points[known_mask]
    known_values = temp_flat[known_mask]

    pred = ordinary_kriging(known_points, known_values, query_coord, n_neighbors)
    return pred


# ========================
# 4. Eval Pipeline
# ========================
def calculate_metrics(predictions, targets):
    predictions = np.array(predictions)
    targets = np.array(targets)
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    rmse = np.sqrt(mse)
    return {'MSE': mse, 'MAE': mae, 'RMSE': rmse}


def plot_predictions_vs_targets(targets, predictions, save_path):
    """Scatter plot of predictions vs ground truth."""
    result_dir = os.path.dirname(save_path)
    if result_dir:
        os.makedirs(result_dir, exist_ok=True)

    targets = np.array(targets).flatten()
    predictions = np.array(predictions).flatten()

    plt.figure(figsize=(10, 8))
    plt.scatter(targets, predictions, alpha=0.6, color='blue', s=30)
    plt.xlabel('True Temperature (°C)', fontsize=12)
    plt.ylabel('Predicted Temperature (°C)', fontsize=12)
    plt.title('Kriging - Predicted vs True Temperature', fontsize=14, fontweight='bold')

    min_val = min(np.min(targets), np.min(predictions))
    max_val = max(np.max(targets), np.max(predictions))
    margin = (max_val - min_val) * 0.05
    plt.plot([min_val - margin, max_val + margin],
             [min_val - margin, max_val + margin], 'r--', lw=2, label='Ideal')

    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    rmse = np.sqrt(np.mean((targets - predictions) ** 2))
    plt.text(0.05, 0.95, f'R² = {r2:.4f}\nRMSE = {rmse:.2f}°C',
             transform=plt.gca().transAxes, verticalalignment='top',
             horizontalalignment='left',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             fontsize=11, fontfamily='monospace')

    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"结果图已保存到: {save_path}")


# ========================
# 5. CLI Entry Point
# ========================
if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJ_DIR = os.path.join(SCRIPT_DIR, '..', '..')

    parser = argparse.ArgumentParser(description='Kriging 插值温度预测评估')
    parser.add_argument('--mode', type=str, choices=['eval'], default='eval',
                        help='Kriging 仅支持 eval 模式（无训练）')
    parser.add_argument('--test_data_dir', type=str,
                        default=os.path.join(SCRIPT_DIR, '..', 'mixed_data_new', 'val_data'))
    parser.add_argument('--n_neighbors', type=int, default=150,
                        help='Kriging 使用的最近邻点数')
    parser.add_argument('--max_samples', type=int, default=5000,
                        help='最大评估样本数（Kriging 较慢，可限制样本数）')
    parser.add_argument('--result_dir', type=str,
                        default=os.path.join(PROJ_DIR, 'results'))
    args = parser.parse_args()

    print(f"测试数据目录: {args.test_data_dir}")
    print(f"最近邻点数: {args.n_neighbors}")
    print(f"最大样本数: {args.max_samples}")

    # Load data
    data_path = os.path.join(args.test_data_dir, 'labeled_data.npy')
    labels_path = os.path.join(args.test_data_dir, 'labels.npy')
    coords_path = os.path.join(args.test_data_dir, 'coordinates.npy')

    if not os.path.exists(data_path):
        print(f"错误: 数据文件不存在 {data_path}")
        exit(1)

    all_data = np.load(data_path)
    all_labels = np.load(labels_path)
    all_coords = np.load(coords_path)

    print(f"数据形状: {all_data.shape}")
    print(f"标签形状: {all_labels.shape}")
    print(f"坐标形状: {all_coords.shape}")

    MESH_SIZE = (18, 34, 35)
    n_total = len(all_data)
    n_samples = min(n_total, args.max_samples)

    # Pre-compute grid coordinates
    print("预计算网格坐标...")
    grid_points = create_known_points_grid(MESH_SIZE)

    all_predictions = []
    all_targets = []
    start_time = time.time()

    print(f"\n开始 Kriging 预测 ({n_samples} 个样本)...")
    for i in range(n_samples):
        field = all_data[i]                      # (4, 18, 34, 35) — NOTE: NOT yet normalized
        label = all_labels[i][0]                 # scaled temperature
        coord_raw = all_coords[i]                # raw integer coordinates

        # Normalize coordinates to [0,1]
        query_norm = coord_raw.astype(np.float64) / np.array(
            [MESH_SIZE[0] - 1, MESH_SIZE[1] - 1, MESH_SIZE[2] - 1],
            dtype=np.float64)

        # Channel 0 in labeled_data.npy is already scaled (÷100 per dataset.py).
        # predict_single returns prediction in the same scaled space.
        pred_scaled = predict_single(field.astype(np.float64), query_norm, grid_points,
                                     n_neighbors=args.n_neighbors)

        # Restore to original scale for metrics
        pred_original = pred_scaled * 100.0
        true_original = label * 100.0

        all_predictions.append(pred_original)
        all_targets.append(true_original)

        if (i + 1) % 500 == 0:
            elapsed = time.time() - start_time
            speed = (i + 1) / elapsed
            eta = (n_samples - i - 1) / speed
            print(f"  已处理 {i+1}/{n_samples} ({100*(i+1)/n_samples:.1f}%)"
                  f" | 速度: {speed:.1f} 样本/秒 | 预计剩余: {eta:.0f}s")

    elapsed = time.time() - start_time
    print(f"\nKriging 完成! 总耗时: {elapsed:.1f}s ({n_samples/elapsed:.1f} 样本/秒)")

    metrics = calculate_metrics(all_predictions, all_targets)
    print(f"\n========== Kriging 评估结果 ==========")
    print(f"  样本数: {n_samples}")
    print(f"  MSE:    {metrics['MSE']:.2f}")
    print(f"  MAE:    {metrics['MAE']:.2f} °C")
    print(f"  RMSE:   {metrics['RMSE']:.2f} °C")
    print(f"=======================================")

    # Save plot
    save_path = os.path.join(args.result_dir, 'kriging_predictions_vs_targets.png')
    plot_predictions_vs_targets(all_targets, all_predictions, save_path)
