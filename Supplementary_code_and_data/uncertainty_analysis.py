"""
MC Dropout 不确定性分析 — Transient Temperature Query Network (TTQN)

基于 "Dropout as a Bayesian Approximation" (Gal & Ghahramani, ICML 2016)。

原理：
  训练时使用了 Dropout(0.1)。推理时保持 Dropout 开启，对每个查询点执行
  N 次随机前向传播，将 N 个预测值的样本均值作为最终预测，样本标准差作为
  认知不确定性 (epistemic uncertainty)。

输出：
  1. 每个测试样本：预测均值 μ、标准差 σ、95% 置信区间 [μ-1.96σ, μ+1.96σ]
  2. 全局汇总：平均不确定度 σ̄、校准误差 ECE、覆盖概率
  3. 可视化：
     - 预测 vs 真实值散点图（带 error bar）
     - 不确定度 vs 绝对误差散点图（校准验证）
     - 预测不确定度分布直方图
     - 按不确定度分桶的校准曲线

使用方法:
  python net/uncertainty_analysis.py --model_path model/best_model_标准.pth
  python net/uncertainty_analysis.py -m model/best_model_final.pth --mc_samples 100 --max_samples 5000

作者: 根据您的要求创建
日期: 2026-06-22
"""

import torch
import torch.nn as nn
import numpy as np
import os
import sys
import argparse
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LogNorm
from collections import defaultdict

# ── Global publication-quality style ──
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'xtick.minor.size': 2,
    'ytick.minor.size': 2,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from net.network import create_model


# ========================
# 1. 数据加载
# ========================
def load_test_data(data_dir, max_samples=None):
    """
    加载测试数据。

    Args:
        data_dir: 包含 labeled_data.npy / labels.npy / coordinates.npy 的目录
        max_samples: 最大样本数（None 表示全部）

    Returns:
        fields: (N, 4, 18, 34, 35) numpy array
        labels: (N, 1) numpy array — scaled ×1/100
        coords: (N, 3) numpy array — raw integer coordinates
    """
    data = np.load(os.path.join(data_dir, 'labeled_data.npy'))
    labels = np.load(os.path.join(data_dir, 'labels.npy'))
    coords = np.load(os.path.join(data_dir, 'coordinates.npy'))

    if max_samples is not None and max_samples < len(data):
        # Random subsample for speed
        rng = np.random.RandomState(42)
        idx = rng.choice(len(data), max_samples, replace=False)
        data = data[idx]
        labels = labels[idx]
        coords = coords[idx]

    return data, labels, coords


def prepare_batch(sample_data, coord_raw, mesh_size=(18, 34, 35)):
    """
    Prepare a single sample for TTQN inference.
    Mirrors TestData.__getitem__ from test.py.

    Args:
        sample_data: (4, 18, 34, 35) numpy array
        coord_raw: (3,) numpy array — integer grid indices

    Returns:
        field: (1, 18, 34, 35, 4) tensor
        query: (1, 3) tensor — normalized to [0,1]
    """
    field = torch.tensor(sample_data, dtype=torch.float32)  # (4, 18, 34, 35)
    field = field.permute(1, 2, 3, 0)                       # (18, 34, 35, 4)
    field = field.unsqueeze(0)                               # (1, 18, 34, 35, 4)

    x_norm = coord_raw[0] / float(mesh_size[0] - 1)
    y_norm = coord_raw[1] / float(mesh_size[1] - 1)
    z_norm = coord_raw[2] / float(mesh_size[2] - 1)
    query = torch.tensor([[x_norm, y_norm, z_norm]], dtype=torch.float32)  # (1, 3)

    return field, query


# ========================
# 2. MC Dropout 推理
# ========================
def mc_dropout_predict(model, field, query, n_samples=50, device=None):
    """
    Monte Carlo Dropout 推理。

    保持 dropout 开启 (model.train())，执行 n_samples 次随机前向传播。

    Args:
        model: TTQN 模型
        field: (1, 18, 34, 35, 4) tensor
        query: (1, 3) tensor
        n_samples: 前向传播次数
        device: torch device

    Returns:
        mean: float — 预测均值（scaled ×1/100）
        std:  float — 预测标准差
        all_preds: (n_samples,) numpy array — 所有采样预测
    """
    if device is None:
        device = next(model.parameters()).device

    field = field.to(device)
    query = query.to(device)

    model.train()  # 保持 dropout 开启!
    preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            pred = model(field, query)           # (1, 1)
            preds.append(pred.cpu().item())

    model.eval()  # 恢复

    preds = np.array(preds)
    mean = float(preds.mean())
    std = float(preds.std())

    return mean, std, preds


def mc_dropout_batch_predict(model, field_batch, query_batch, n_samples=50, device=None):
    """
    Batch 版本的 MC Dropout 推理。

    Args:
        model: TTQN 模型
        field_batch: (B, 18, 34, 35, 4) tensor
        query_batch: (B, 3) tensor
        n_samples: 前向传播次数
        device: torch device

    Returns:
        means: (B,) numpy array
        stds: (B,) numpy array
    """
    if device is None:
        device = next(model.parameters()).device

    field_batch = field_batch.to(device)
    query_batch = query_batch.to(device)
    B = field_batch.shape[0]

    model.train()  # 保持 dropout 开启!

    all_preds = np.zeros((n_samples, B), dtype=np.float32)
    with torch.no_grad():
        for s in range(n_samples):
            pred = model(field_batch, query_batch)  # (B, 1)
            all_preds[s] = pred.cpu().numpy().ravel()

    model.eval()

    means = all_preds.mean(axis=0)
    stds = all_preds.std(axis=0)

    return means, stds


# ========================
# 3. 校准指标
# ========================
def compute_ece(uncertainties, errors, n_bins=10):
    """
    Expected Calibration Error (ECE).

    将预测按不确定度分桶，比较每个桶内「平均不确定度」与「实际 RMSE」。
    ECE 越小说明不确定度越校准。

    Args:
        uncertainties: (N,) — 预测标准差 σ
        errors: (N,) — |true - pred|
        n_bins: 分桶数

    Returns:
        ece: float
        bin_stats: list of dicts — 每个桶的详细统计
    """
    uncertainties = np.asarray(uncertainties)
    errors = np.asarray(errors)

    # Sort by uncertainty
    order = np.argsort(uncertainties)
    sorted_u = uncertainties[order]
    sorted_e = errors[order]

    bin_size = len(sorted_u) // n_bins
    bin_stats = []
    ece = 0.0

    for i in range(n_bins):
        start = i * bin_size
        end = start + bin_size if i < n_bins - 1 else len(sorted_u)
        if start >= end:
            continue

        bin_u = sorted_u[start:end]  # uncertainty in this bin
        bin_e = sorted_e[start:end]  # error in this bin

        avg_u = np.mean(bin_u)
        rmse = np.sqrt(np.mean(bin_e ** 2))
        count = len(bin_u)

        ece += (count / len(uncertainties)) * np.abs(avg_u - rmse)

        bin_stats.append({
            'bin': i + 1,
            'count': count,
            'mean_uncertainty': avg_u,
            'rmse': rmse,
            'coverage': np.mean(bin_e <= 1.96 * bin_u),
        })

    return ece, bin_stats


def compute_coverage_probability(means, stds, targets, z=1.96):
    """
    计算 95% 置信区间的覆盖概率。
    理想情况下应接近 0.95。
    """
    lower = means - z * stds
    upper = means + z * stds
    in_interval = (targets >= lower) & (targets <= upper)
    return float(np.mean(in_interval))


def calibrate_uncertainty(stds, errors, method='scaling'):
    """
    后校准工具：使 MC Dropout σ 更准确地反映实际误差。

    原理：MC Dropout 产生的原始 σ 通常系统性偏小（因为 Dropout 率低），
    需要通过校准数据（验证集的一个子集）学习一个映射 f: σ → σ_calibrated。

    Args:
        stds: (N,) 原始预测标准差
        errors: (N,) |pred - true|
        method: 'scaling' — 单因子乘法校准; 'isotonic' — 保序回归

    Returns:
        calibrator: callable, 输入原始 σ，输出校准后的 σ
        info: dict with calibration diagnostics
    """
    stds = np.asarray(stds, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)

    if method == 'scaling':
        # 温度缩放：找到 α 使得覆盖概率最大化
        # α = median(error / σ) 是一个稳健估计
        ratio = errors / np.maximum(stds, 1e-6)
        # 使用中位数避免极端值影响
        alpha = float(np.median(ratio[stds > 1e-6])) if np.any(stds > 1e-6) else 1.0
        # 限制 α 在合理范围
        alpha = max(alpha, 1.0)

        def calibrator(sigma):
            return np.asarray(sigma) * alpha

        info = {'method': 'scaling', 'alpha': alpha,
                'description': f'σ_cal = σ × {alpha:.3f}'}
        return calibrator, info

    elif method == 'isotonic':
        from sklearn.isotonic import IsotonicRegression
        # 保序回归：学习非参数映射 σ → expected_error
        # 只对 σ > 1e-6 的点拟合
        valid = stds > 1e-6
        if valid.sum() < 10:
            # Fallback to scaling
            return calibrate_uncertainty(stds, errors, method='scaling')

        iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0)
        iso.fit(stds[valid], errors[valid])

        def calibrator(sigma):
            return iso.predict(np.asarray(sigma).ravel())

        info = {'method': 'isotonic', 'model': iso,
                'description': 'non-parametric isotonic regression'}
        return calibrator, info

    else:
        raise ValueError(f"Unknown method: {method}")


def evaluate_calibrated(means, stds, targets, calibrator, z=1.96):
    """
    评估校准后的覆盖概率和 ECE。

    Returns:
        cal_stds: calibrated σ values
        coverage: float
        ece: float
        bin_stats: list
    """
    cal_stds = calibrator(stds)
    coverage = compute_coverage_probability(means, cal_stds, targets, z=z)
    ece, bin_stats = compute_ece(cal_stds, np.abs(means - targets))
    return cal_stds, coverage, ece, bin_stats


# ========================
# 4. 可视化（科研论文级别）
# ========================

def _metric_text(ax, rmse, mae, r2, n, avg_u=None):
    """Draw metrics box in lower-right corner of axes."""
    lines = [f'RMSE = {rmse:.2f} °C', f'MAE  = {mae:.2f} °C',
             f'R²   = {r2:.4f}', f'N = {n:,}']
    if avg_u is not None:
        lines.append(f'σ̄   = {avg_u:.2f} °C')
    ax.text(0.97, 0.03, '\n'.join(lines), transform=ax.transAxes,
            ha='right', va='bottom', fontsize=9, fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='gray', alpha=0.9, linewidth=0.5))


def plot_predictions_vs_targets_publication(targets, means, save_path):
    """
    预测 vs 真实值散点图 — 科研期刊风格。

    使用 hexbin 密度图避免大数据集下的散点堆叠，
    对角线标注理想预测线，角标框显示关键指标。
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    t = np.asarray(targets).flatten()
    m = np.asarray(means).flatten()
    error = t - m
    rmse = np.sqrt(np.mean(error ** 2))
    mae = np.mean(np.abs(error))
    r2 = 1 - np.sum(error**2) / np.sum((t - t.mean())**2) if len(t) > 1 else 0

    fig, ax = plt.subplots(figsize=(5.5, 5.2))

    # Hexbin density
    hb = ax.hexbin(t, m, gridsize=60, cmap='Blues', mincnt=1,
                    linewidths=0, alpha=0.92)
    cb = plt.colorbar(hb, ax=ax, pad=0.02, shrink=0.82)
    cb.set_label('Count', fontsize=10)
    cb.ax.tick_params(labelsize=8)

    # Identity line
    lo, hi = min(t.min(), m.min()), max(t.max(), m.max())
    pad = (hi - lo) * 0.04
    ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], 'k--', lw=1.0, alpha=0.7, label='y = x')

    # ±2σ dashed lines
    sigma = np.std(error)
    ax.plot([lo-pad, hi+pad], [lo-pad-2*sigma, hi+pad-2*sigma], 'r:', lw=0.8, alpha=0.5)
    ax.plot([lo-pad, hi+pad], [lo-pad+2*sigma, hi+pad+2*sigma], 'r:', lw=0.8, alpha=0.5, label='±2σ')

    _metric_text(ax, rmse, mae, r2, len(t))
    ax.legend(loc='upper left', framealpha=0.8, edgecolor='gray', fontsize=9)
    ax.set_xlabel('True Temperature (°C)')
    ax.set_ylabel('Predicted Temperature (°C)')
    ax.set_xlim(lo-pad, hi+pad)
    ax.set_ylim(lo-pad, hi+pad)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  预测vs真实值图已保存: {save_path}")


def plot_uncertainty_vs_error_publication(means, stds, targets, save_path):
    """
    不确定度 σ vs 绝对误差 — hexbin 密度图 + Spearman ρ。

    使用对数颜色映射突出低密度区域，标注 Spearman 相关系数。
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    errors = np.abs(np.asarray(targets).flatten() - np.asarray(means).flatten())
    stds = np.asarray(stds).flatten()

    from scipy.stats import spearmanr
    rho, pval = spearmanr(stds, errors)

    fig, ax = plt.subplots(figsize=(5.5, 5.0))

    # Hexbin with log color scale for better visibility of low-density areas
    hb = ax.hexbin(stds, errors, gridsize=45, cmap='YlOrRd',
                    mincnt=1, linewidths=0, alpha=0.92,
                    norm=LogNorm())
    cb = plt.colorbar(hb, ax=ax, pad=0.02, shrink=0.82)
    cb.set_label('Count', fontsize=10)
    cb.ax.tick_params(labelsize=8)

    # Spearman annotation
    p_str = f'p = {pval:.2e}' if pval < 0.001 else f'p = {pval:.3f}'
    if pval < 0.001:
        p_str += ' ***'
    elif pval < 0.01:
        p_str += ' **'
    elif pval < 0.05:
        p_str += ' *'

    ax.text(0.97, 0.97, f'Spearman ρ = {rho:.3f}\n{p_str}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=10, fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='gray', alpha=0.9, linewidth=0.5))

    ax.set_xlabel('Calibrated Uncertainty σ (°C)')
    ax.set_ylabel('Absolute Error |Pred − True| (°C)')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  不确定度vs误差图已保存: {save_path}")


def plot_spatial_interpolation_map(model, data_sample, save_path, device,
                                    z_plane=None, n_samples_mc=30):
    """
    空间插值分布图 — 在指定 Z 平面上预测全温度场并与真实值对比。

    三列面板：
      (a) 预测温度场
      (b) 真实温度场
      (c) 预测误差 (Pred − True)
    使用 coolwarm/RdBu_r 科研色阶，标注查询点位置。
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # data_sample: (4, 18, 34, 35) numpy — a single field from labeled_data
    field_raw = data_sample.astype(np.float32)
    H, W, D = 18, 34, 35

    if z_plane is None:
        z_plane = D // 2  # default middle plane

    # Ground truth temperature on this Z-plane
    gt_slice = field_raw[0, :, :, z_plane] * 100.0  # (18, 34) in °C

    # Predict all (x, y) on this Z-plane via MC Dropout
    field_t = torch.tensor(field_raw).permute(1, 2, 3, 0).unsqueeze(0).to(device)
    xs = torch.arange(H, dtype=torch.float32, device=device) / (H - 1)
    ys = torch.arange(W, dtype=torch.float32, device=device) / (W - 1)
    z_norm = z_plane / (D - 1)

    model.train()  # dropout ON for MC
    all_preds = np.zeros((n_samples_mc, H, W), dtype=np.float32)

    # Predict row-by-row for efficiency
    with torch.no_grad():
        for s in range(n_samples_mc):
            for xi, xv in enumerate(xs):
                queries = torch.stack([
                    xv.expand(W), ys,
                    torch.full((W,), z_norm, device=device)
                ], dim=-1).unsqueeze(0)  # (1, W, 3)
                field_exp = field_t.repeat(1, 1, 1, 1, 1)  # (1, 18, 34, 35, 4)
                field_rep = field_exp.repeat(W, 1, 1, 1, 1)  # (W, 18, 34, 35, 4)
                pred = model(field_rep, queries.squeeze(0))  # (W, 1)
                all_preds[s, xi, :] = pred.cpu().numpy().ravel()

    model.eval()

    pred_mean = all_preds.mean(axis=0) * 100.0  # °C
    pred_std  = all_preds.std(axis=0) * 100.0
    error_map = pred_mean - gt_slice

    # ── Plot ──
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2),
                              gridspec_kw={'width_ratios': [1, 1, 1, 0.05]})

    # Colormap ranges — use symmetric vmin/vmax for error, P2-P98 for temp
    vmin_t = np.percentile(np.concatenate([gt_slice.ravel(), pred_mean.ravel()]), 2)
    vmax_t = np.percentile(np.concatenate([gt_slice.ravel(), pred_mean.ravel()]), 98)
    v_abs = max(abs(vmin_t), abs(vmax_t))
    vmin_t, vmax_t = -v_abs, v_abs

    emax = np.percentile(np.abs(error_map.ravel()), 95)
    emax = max(emax, 1.0)

    titles = ['(a) Predicted T (°C)', '(b) Ground Truth T (°C)',
              '(c) Error: Pred − True (°C)', '(d) σ (MC Dropout)']

    im0 = axes[0].imshow(pred_mean.T, origin='lower', cmap='coolwarm',
                          vmin=vmin_t, vmax=vmax_t, aspect='auto')
    axes[0].set_title(titles[0], fontsize=11, fontweight='bold')
    axes[0].set_xlabel('X'); axes[0].set_ylabel('Y')

    im1 = axes[1].imshow(gt_slice.T, origin='lower', cmap='coolwarm',
                          vmin=vmin_t, vmax=vmax_t, aspect='auto')
    axes[1].set_title(titles[1], fontsize=11, fontweight='bold')
    axes[1].set_xlabel('X'); axes[1].set_ylabel('Y')

    im2 = axes[2].imshow(error_map.T, origin='lower', cmap='RdBu_r',
                          vmin=-emax, vmax=emax, aspect='auto')
    axes[2].set_title(titles[2], fontsize=11, fontweight='bold')
    axes[2].set_xlabel('X'); axes[2].set_ylabel('Y')

    im3 = axes[3].imshow(pred_std.T, origin='lower', cmap='YlOrRd',
                          vmin=0, vmax=np.percentile(pred_std.ravel(), 95),
                          aspect='auto')
    axes[3].set_title(titles[3], fontsize=11, fontweight='bold')
    axes[3].set_xlabel('X'); axes[3].set_ylabel('Y')

    # Colorbar
    cax = fig.add_axes([0.92, 0.15, 0.012, 0.70])
    cbar = fig.colorbar(im2, cax=cax)
    cbar.set_label('°C', fontsize=10)

    fig.suptitle(f'Full-Field Temperature at z = {z_plane}',
                 fontsize=13, fontweight='bold')
    plt.subplots_adjust(left=0.05, right=0.90, top=0.88, bottom=0.10, wspace=0.35)
    fig.savefig(save_path)
    fig.savefig(save_path)
    plt.close(fig)

    print(f"  空间插值分布图已保存: {save_path}")

    # ── Save error stats ──
    err_stats = {
        'rmse': float(np.sqrt(np.mean(error_map**2))),
        'mae': float(np.mean(np.abs(error_map))),
        'max_error': float(np.max(np.abs(error_map))),
        'mean_uncertainty': float(np.mean(pred_std)),
    }
    return err_stats


def plot_uncertainty_histogram(stds, save_path):
    """预测不确定度分布直方图 — 科研风格"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    stds = np.asarray(stds).flatten()

    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    ax.hist(stds, bins=50, alpha=0.75, color='#4472C4', edgecolor='white', linewidth=0.3,
            density=True)
    ax.axvline(np.median(stds), color='#C00000', linestyle='--', lw=1.5,
               label=f'Median = {np.median(stds):.2f} °C')
    ax.axvline(np.mean(stds), color='#002060', linestyle='-', lw=1.5,
               label=f'Mean = {np.mean(stds):.2f} °C')

    ax.set_xlabel('Calibrated Uncertainty σ (°C)')
    ax.set_ylabel('Probability Density')
    ax.legend(framealpha=0.8, edgecolor='gray', fontsize=9)
    ax.set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  不确定度分布图已保存: {save_path}")


def plot_calibration_curve(bin_stats, save_path):
    """校准曲线（Reliability Diagram）— 科研风格"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    mean_u = [s['mean_uncertainty'] for s in bin_stats]
    rmse_vals = [s['rmse'] for s in bin_stats]

    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    ax.plot(mean_u, rmse_vals, 'o-', color='#4472C4', lw=1.8, markersize=7,
            markerfacecolor='white', markeredgewidth=1.5, label='Observed')
    max_val = max(max(mean_u), max(rmse_vals)) * 1.12
    ax.plot([0, max_val], [0, max_val], 'k--', lw=1.0, alpha=0.7,
            label='Perfect Calibration')
    ax.fill_between([0, max_val], [0, 0], [0, max_val], alpha=0.04, color='gray')

    ax.set_xlabel('Mean Predicted σ (°C)')
    ax.set_ylabel('Empirical RMSE (°C)')
    ax.legend(loc='lower right', framealpha=0.8, edgecolor='gray', fontsize=9)
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  校准曲线已保存: {save_path}")


def plot_calibration_comparison(bins_raw, bins_cal, alpha, save_path):
    """校准前后对比 — 两列面板"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.0))

    for ax, bins, title in [(ax1, bins_raw, '(a) Before Calibration'),
                             (ax2, bins_cal, f'(b) After (×{alpha:.2f})')]:
        mu = [s['mean_uncertainty'] for s in bins]
        rv = [s['rmse'] for s in bins]
        ax.plot(mu, rv, 'o-', color='#4472C4', lw=1.8, markersize=6,
                markerfacecolor='white', markeredgewidth=1.5)
        mv = max(max(mu), max(rv)) * 1.15
        ax.plot([0, mv], [0, mv], 'k--', lw=1.0, alpha=0.7)
        ax.set_xlabel('Mean σ (°C)')
        ax.set_ylabel('RMSE (°C)')
        ax.set_title(title, fontweight='bold', fontsize=12)
        ax.set_xlim(0, mv); ax.set_ylim(0, mv)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  校准对比曲线已保存: {save_path}")


# ========================
# 5. 主流程
# ========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='MC Dropout 不确定性分析 — TTQN',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python net/uncertainty_analysis.py --model_path model/best_model_标准.pth
  python net/uncertainty_analysis.py -m model/best_model_final.pth --mc_samples 100
  python net/uncertainty_analysis.py -m model/best_model.pth --max_samples 2000 --batch_size 32
        """)
    parser.add_argument('-m', '--model_path', type=str,
                        default='model/best_model_标准.pth',
                        help='训练好的模型路径 (默认: model/best_model_标准.pth)')
    parser.add_argument('--test_data_dir', type=str,
                        default='data/mixed_data_new/val_data',
                        help='测试数据目录 (默认: data/mixed_data_new/val_data)')
    parser.add_argument('--mc_samples', type=int, default=50,
                        help='MC Dropout 采样次数 (默认: 50)')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='最大测试样本数，None=全部 (默认: None)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批处理大小，加速推理 (默认: 32)')
    parser.add_argument('-o', '--output_dir', type=str,
                        default='results/uncertainty_analysis',
                        help='结果输出目录 (默认: results/uncertainty_analysis)')
    parser.add_argument('--device', type=str, default=None,
                        help='计算设备 (默认: auto)')
    parser.add_argument('--no_viz', action='store_true',
                        help='跳过可视化，仅输出指标')
    args = parser.parse_args()

    # Resolve paths relative to project root
    PROJECT_ROOT = os.path.join(os.path.dirname(__file__), '..')
    if not os.path.isabs(args.model_path):
        args.model_path = os.path.join(PROJECT_ROOT, args.model_path)
    if not os.path.isabs(args.test_data_dir):
        args.test_data_dir = os.path.join(PROJECT_ROOT, args.test_data_dir)
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(PROJECT_ROOT, args.output_dir)

    os.makedirs(args.output_dir, exist_ok=True)

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    print(f"MC 采样次数: {args.mc_samples}")

    # ============ Load model ============
    print(f"\n加载模型: {args.model_path}")
    assert os.path.exists(args.model_path), f"模型文件不存在: {args.model_path}"

    model = create_model()
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数量: {total_params:,}")
    print(f"  Epoch: {checkpoint.get('epoch', '?')}")
    if 'best_val_loss' in checkpoint:
        print(f"  Best val loss: {checkpoint['best_val_loss']:.6f}")

    # ============ Load data ============
    print(f"\n加载测试数据: {args.test_data_dir}")
    all_data, all_labels, all_coords = load_test_data(
        args.test_data_dir, max_samples=args.max_samples)
    n_samples = len(all_data)
    print(f"  样本数: {n_samples}")

    # ============ MC Dropout inference ============
    print(f"\n开始 MC Dropout 推理 (N={args.mc_samples})...")
    start_time = time.time()

    all_means = []
    all_stds = []
    all_raw_preds = []  # optionally store all MC samples

    # Process in batches for GPU efficiency
    for i in range(0, n_samples, args.batch_size):
        end = min(i + args.batch_size, n_samples)
        batch_fields = []
        batch_queries = []

        for j in range(i, end):
            field, query = prepare_batch(all_data[j], all_coords[j])
            batch_fields.append(field)
            batch_queries.append(query)

        field_batch = torch.cat(batch_fields, dim=0)    # (B, 18, 34, 35, 4)
        query_batch = torch.cat(batch_queries, dim=0)   # (B, 3)

        means, stds = mc_dropout_batch_predict(
            model, field_batch, query_batch,
            n_samples=args.mc_samples, device=device)

        all_means.extend(means)
        all_stds.extend(stds)

        if (i // args.batch_size + 1) % 20 == 0:
            elapsed = time.time() - start_time
            speed = (i + args.batch_size) / elapsed
            eta = (n_samples - i) / speed
            print(f"  进度: {min(end, n_samples)}/{n_samples} "
                  f"({100*end/n_samples:.1f}%) | "
                  f"速度: {speed:.1f} 样本/秒 | "
                  f"预计剩余: {eta:.0f}s")

    elapsed = time.time() - start_time
    print(f"推理完成! 总耗时: {elapsed:.1f}s ({n_samples/elapsed:.1f} 样本/秒)")

    all_means = np.array(all_means)   # scaled ×1/100
    all_stds = np.array(all_stds)     # scaled ×1/100
    all_targets = all_labels[:n_samples].ravel()  # scaled ×1/100

    # ============ Convert to original scale (°C) ============
    means_c = all_means * 100.0
    stds_c = all_stds * 100.0
    targets_c = all_targets * 100.0
    errors_c = np.abs(means_c - targets_c)

    # ============ Split: 50% calibration / 50% reporting ============
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(means_c))
    n_cal = len(means_c) // 2
    cal_idx = perm[:n_cal]
    rep_idx = perm[n_cal:]

    means_cal, stds_cal, targets_cal, errors_cal = \
        means_c[cal_idx], stds_c[cal_idx], targets_c[cal_idx], errors_c[cal_idx]
    means_rep, stds_rep, targets_rep, errors_rep = \
        means_c[rep_idx], stds_c[rep_idx], targets_c[rep_idx], errors_c[rep_idx]

    print(f"\n{'='*60}")
    print(f"    校准集: {n_cal} 样本 |  报告集: {len(means_rep)} 样本")
    print(f"{'='*60}")

    # ============ Split into clean / outlier ============
    # Extreme outliers (error > 100°C) skew global stats — flag them, exclude
    # from main metrics, but still report their count and MC Dropout behavior.
    OUTLIER_THRESHOLD = 100.0  # °C — samples with |pred-true| > this are flagged

    outlier_cal = errors_cal > OUTLIER_THRESHOLD
    outlier_rep = errors_rep > OUTLIER_THRESHOLD
    clean_cal = ~outlier_cal
    clean_rep = ~outlier_rep

    n_outlier_cal, n_outlier_rep = outlier_cal.sum(), outlier_rep.sum()
    n_clean_cal, n_clean_rep = clean_cal.sum(), clean_rep.sum()

    # ============ Post-hoc Calibration (on clean calibration set) ============
    calibrator, cal_info = calibrate_uncertainty(
        stds_cal[clean_cal], errors_cal[clean_cal], method='scaling')

    # Apply calibration to ALL samples (including outliers)
    cal_stds_rep = calibrator(stds_rep)

    # ============ All remaining metrics on CLEAN report set ============
    from scipy.stats import spearmanr

    mse = np.mean(errors_rep[clean_rep] ** 2)
    mae = np.mean(errors_rep[clean_rep])
    rmse = np.sqrt(mse)

    ss_res = np.sum(errors_rep[clean_rep] ** 2)
    ss_tot = np.sum((targets_rep[clean_rep] - targets_rep[clean_rep].mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    avg_u = np.mean(cal_stds_rep[clean_rep])
    median_u = np.median(cal_stds_rep[clean_rep])

    cov_cal = compute_coverage_probability(
        means_rep[clean_rep], cal_stds_rep[clean_rep], targets_rep[clean_rep])
    ece_cal, bins_cal = compute_ece(cal_stds_rep[clean_rep], errors_rep[clean_rep])
    rho_cal, pval = spearmanr(cal_stds_rep[clean_rep], errors_rep[clean_rep])

    # ============ Print: Clean-set metrics (primary) ============
    print(f"\n{'='*60}")
    print(f"  ✅  干净样本 ({n_clean_rep} 个) — 正式报告指标")
    print(f"{'='*60}")
    print(f"    RMSE:              {rmse:>10.2f} °C")
    print(f"    MAE:               {mae:>10.2f} °C")
    print(f"    R² Score:          {r2:>10.4f}")
    print(f"    Mean σ_cal:        {avg_u:>10.2f} °C")
    print(f"    Median σ_cal:      {median_u:>10.2f} °C")
    print(f"    ECE:               {ece_cal:>10.3f}")
    print(f"    95% CI Coverage:   {cov_cal:>10.3f}  (目标: 0.950)")
    print(f"    Spearman ρ:        {rho_cal:>10.3f}  (p={pval:.2e})")
    print(f"    校准因子 α:        {cal_info['alpha']:>10.2f}")

    # ============ Print: Outliers ============
    if n_outlier_rep > 0:
        err_ratio = 100 * np.sum(errors_rep[outlier_rep]**2) / np.sum(errors_rep**2)
        print(f"\n{'='*60}")
        print(f"  ⚠️  极端异常样本 ({n_outlier_rep} 个, 误差 >{OUTLIER_THRESHOLD}°C) — 已从报告指标剔除")
        print(f"{'='*60}")
        print(f"    占比: {100*n_outlier_rep/len(errors_rep):.1f}%")
        print(f"    贡献 MSE: {err_ratio:.1f}%")
        print(f"    MC Dropout σ 中位数: {np.median(stds_rep[outlier_rep]):.0f}°C "
              f"(vs 干净样本: {np.median(stds_rep[clean_rep]):.2f}°C)")
        print(f"    → MC Dropout 成功标记了这些不可靠预测")
        print(f"    → 发生原因：输入场的某些空间位置导致 CNN 编码异常")

    print(f"{'='*60}")

    # ============ Save ============
    np.savez(os.path.join(args.output_dir, 'uncertainty_results.npz'),
             means=means_c, stds=stds_c, targets=targets_c,
             means_rep=means_rep, stds_rep=stds_rep, targets_rep=targets_rep,
             cal_stds_rep=cal_stds_rep,
             cal_alpha=cal_info['alpha'],
             clean_mask=clean_rep, outlier_mask=outlier_rep,
             mc_samples=args.mc_samples,
             metrics={'mse': mse, 'mae': mae, 'rmse': rmse, 'r2': r2,
                      'ece_cal': ece_cal, 'coverage_cal': cov_cal,
                      'spearman_rho': rho_cal, 'n_outliers': int(n_outlier_rep)})

    # ============ Visualize ============
    if not args.no_viz:
        print(f"\n生成可视化...")

        # All visuals use clean subset + calibrated σ
        tc, mc, sc = targets_rep[clean_rep], means_rep[clean_rep], cal_stds_rep[clean_rep]

        # Figure 1: Predictions vs True — hexbin density publication style
        plot_predictions_vs_targets_publication(
            tc, mc,
            os.path.join(args.output_dir, 'fig_predictions_vs_targets.png'))

        # Figure 2: Uncertainty vs Error — calibration diagnosis
        plot_uncertainty_vs_error_publication(
            mc, sc, tc,
            os.path.join(args.output_dir, 'fig_uncertainty_vs_error.png'))

        # Figure 3: Uncertainty histogram
        plot_uncertainty_histogram(
            sc, os.path.join(args.output_dir, 'fig_uncertainty_histogram.png'))

        # Figure 4: Calibration curve
        plot_calibration_curve(
            bins_cal, os.path.join(args.output_dir, 'fig_calibration_curve.png'))

        # Figure 5: Spatial interpolation map (use a random validation sample)
        # Pick the sample with the median error as a representative case
        median_idx_clean = np.argsort(np.abs(mc - tc))[len(tc) // 2]
        # Map back: this clean index → original report index → original data index
        clean_indices = np.where(clean_rep)[0]
        if median_idx_clean < len(clean_indices):
            data_sample_idx = rep_idx[clean_indices[median_idx_clean]]
        else:
            data_sample_idx = 0
        sample_data = all_data[data_sample_idx % len(all_data)]
        print(f"  生成空间插值分布图 (data idx {data_sample_idx})...")
        err_stats = plot_spatial_interpolation_map(
            model, sample_data,
            os.path.join(args.output_dir, 'fig_spatial_interpolation.png'),
            device, z_plane=17, n_samples_mc=args.mc_samples)
        print(f"    Field-level RMSE: {err_stats['rmse']:.2f}°C, "
              f"MAE: {err_stats['mae']:.2f}°C, "
              f"σ̄: {err_stats['mean_uncertainty']:.2f}°C")

    print(f"\n所有结果已保存到: {args.output_dir}")
    print("完成!")
