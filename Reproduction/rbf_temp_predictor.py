"""
Radial Basis Function (RBF) Interpolation for Temperature Field Prediction

RBF interpolation approximates a function as a weighted sum of radial basis
functions centered at known data points. This implementation uses scipy's
RBFInterpolator with a thin-plate spline kernel.

For each query point:
  - Extract non-zero temperature points from channel 0 as "known observations"
  - Select nearest K points for efficiency
  - Fit RBF interpolator and evaluate at query

Since this is a classical method (not a neural network), it operates in eval-only
mode: no training phase, just direct prediction on test data.

Dependencies: numpy, scipy

作者: 根据您的要求创建
日期: 2026-06-20
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator
import os
import argparse
import time
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ========================
# 1. RBF Prediction
# ========================
def create_known_points_grid(mesh_size=(18, 34, 35)):
    """Pre-compute normalized grid coordinates for all voxels."""
    xs = np.arange(mesh_size[0], dtype=np.float32) / (mesh_size[0] - 1)
    ys = np.arange(mesh_size[1], dtype=np.float32) / (mesh_size[1] - 1)
    zs = np.arange(mesh_size[2], dtype=np.float32) / (mesh_size[2] - 1)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)
    return grid.reshape(-1, 3).astype(np.float64)


def predict_single(field, query_coord, grid_points, n_neighbors=200, kernel='thin_plate_spline'):
    """
    Predict temperature for a single sample using RBF interpolation.

    Args:
        field: (4, H, W, D) physical field — channel 0 is scaled temperature
        query_coord: (3,) normalized coordinates [0,1]
        grid_points: (N, 3) pre-computed grid coordinates
        n_neighbors: number of nearest neighbors for local RBF
        kernel: RBF kernel type ('thin_plate_spline', 'multiquadric', 'gaussian', etc.)

    Returns:
        predicted temperature (scaled by 1/100)
    """
    # Extract known points from sparse temperature field (channel 0)
    temp_field = field[0].astype(np.float64)
    temp_flat = temp_field.ravel()

    # Known points: where temperature is not zero
    known_mask = np.abs(temp_flat) > 1e-8
    if known_mask.sum() < 3:
        return 0.0

    known_points = grid_points[known_mask]
    known_values = temp_flat[known_mask]

    # Select nearest neighbors for efficiency
    query = query_coord.reshape(1, 3).astype(np.float64)
    if len(known_points) > n_neighbors:
        tree = cKDTree(known_points)
        dists, idx = tree.query(query, k=n_neighbors)
        if n_neighbors == 1:
            idx = [idx]
        local_points = known_points[idx]
        local_values = known_values[idx]
    else:
        local_points = known_points
        local_values = known_values

    if len(local_points) < 3:
        return float(np.mean(known_values))

    try:
        rbf = RBFInterpolator(
            local_points, local_values,
            kernel=kernel,
            epsilon=0.1,  # shape parameter for multiquadric/gaussian
            degree=1,     # add polynomial trend for thin_plate_spline
        )
        pred = rbf(query)
        return float(pred[0])
    except Exception:
        # Fallback: inverse distance weighting
        dists = np.sqrt(np.sum((local_points - query) ** 2, axis=1))
        weights = 1.0 / (dists + 1e-8)
        weights /= weights.sum()
        return float(np.dot(weights, local_values))


# ========================
# 2. Metrics & Visualization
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
    plt.title('RBF Interpolation - Predicted vs True Temperature', fontsize=14, fontweight='bold')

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
# 3. CLI Entry Point
# ========================
if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJ_DIR = os.path.join(SCRIPT_DIR, '..', '..')

    parser = argparse.ArgumentParser(description='RBF 插值温度预测评估')
    parser.add_argument('--mode', type=str, choices=['eval'], default='eval',
                        help='RBF 仅支持 eval 模式（无训练）')
    parser.add_argument('--test_data_dir', type=str,
                        default=os.path.join(SCRIPT_DIR, '..', 'mixed_data_new', 'val_data'))
    parser.add_argument('--n_neighbors', type=int, default=200,
                        help='RBF 使用的最近邻点数')
    parser.add_argument('--kernel', type=str, default='thin_plate_spline',
                        choices=['thin_plate_spline', 'multiquadric', 'gaussian',
                                 'linear', 'cubic', 'quintic'],
                        help='RBF 核函数类型')
    parser.add_argument('--max_samples', type=int, default=5000,
                        help='最大评估样本数')
    parser.add_argument('--result_dir', type=str,
                        default=os.path.join(PROJ_DIR, 'results'))
    args = parser.parse_args()

    print(f"测试数据目录: {args.test_data_dir}")
    print(f"最近邻点数: {args.n_neighbors}")
    print(f"RBF 核函数: {args.kernel}")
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

    print(f"\n开始 RBF ({args.kernel}) 预测 ({n_samples} 个样本)...")
    for i in range(n_samples):
        field = all_data[i].astype(np.float64)        # (4, 18, 34, 35)
        label = all_labels[i][0]                      # scaled temperature
        coord_raw = all_coords[i]                     # raw integer coordinates

        # Normalize coordinates to [0,1]
        query_norm = coord_raw.astype(np.float64) / np.array(
            [MESH_SIZE[0] - 1, MESH_SIZE[1] - 1, MESH_SIZE[2] - 1],
            dtype=np.float64)

        # Channel 0 is already scaled (÷100). predict_single returns scaled prediction.
        pred_scaled = predict_single(field, query_norm, grid_points,
                                     n_neighbors=args.n_neighbors,
                                     kernel=args.kernel)

        # Restore to original scale for metrics
        pred_original = pred_scaled * 100.0
        true_original = label * 100.0

        all_predictions.append(pred_original)
        all_targets.append(true_original)

        if (i + 1) % 500 == 0:
            elapsed = time.time() - start_time
            speed = (i + 1) / elapsed
            eta = (n_samples - i - 1) / max(speed, 0.01)
            print(f"  已处理 {i+1}/{n_samples} ({100*(i+1)/n_samples:.1f}%)"
                  f" | 速度: {speed:.1f} 样本/秒 | 预计剩余: {eta:.0f}s")

    elapsed = time.time() - start_time
    print(f"\nRBF 完成! 总耗时: {elapsed:.1f}s ({n_samples/elapsed:.1f} 样本/秒)")

    metrics = calculate_metrics(all_predictions, all_targets)
    print(f"\n========== RBF ({args.kernel}) 评估结果 ==========")
    print(f"  样本数: {n_samples}")
    print(f"  MSE:    {metrics['MSE']:.2f}")
    print(f"  MAE:    {metrics['MAE']:.2f} °C")
    print(f"  RMSE:   {metrics['RMSE']:.2f} °C")
    print(f"====================================================")

    # Save plot
    save_path = os.path.join(args.result_dir, 'rbf_predictions_vs_targets.png')
    plot_predictions_vs_targets(all_targets, all_predictions, save_path)
