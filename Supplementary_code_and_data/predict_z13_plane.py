"""
预测指定Z平面的温度场，与真实值对比并可视化。

支持两种数据源：
  1. inference_data_with_full_field (推理数据集，已预缩放)
  2. processed_organ_datasets     (器官数据集，原始值，加载时自动缩放)

使用方法:
  # 推理数据集（默认）
  python net/predict_z13_plane.py
  python net/predict_z13_plane.py -d predictv3_data6 -t 70

  # 器官数据集
  python net/predict_z13_plane.py --organ heart/heart1 -t 100

  # 指定z平面、模型、输出路径
  python net/predict_z13_plane.py --organ kidney/kidney2 -t 50 -z 10 -o ./results/out.png

  # 其他选项
  python net/predict_z13_plane.py --organ liver/liver1 -t 200 -m ./model/finetuned_model_final.pth
  python net/predict_z13_plane.py -d predictv3_data1 -t 0 --no-viz --device cpu
  python net/predict_z13_plane.py -d predictv3_data3 --style classic   # 经典风格
  python net/predict_z13_plane.py -d predictv3_data3 --style new       # 新风格 (默认)

  # 查看帮助
  python net/predict_z13_plane.py --help
"""

import argparse
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from net.network import create_model

# 缩放因子，与训练时保持一致
SCALE_TEMP = 100.0
SCALE_CP = 1000.0
SCALE_K = 100.0
SCALE_RHO = 10000.0


def parse_args():
    p = argparse.ArgumentParser(
        description="预测指定Z平面的温度场并与真实值对比",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n"
               "  python net/predict_z13_plane.py\n"
               "  python net/predict_z13_plane.py -d predictv3_data6 -t 70\n"
               "  python net/predict_z13_plane.py --organ heart/heart1 -t 100",
    )
    # 数据源（二选一）
    group = p.add_mutually_exclusive_group()
    group.add_argument("-d", "--dataset", default="predictv3_data13",
                       help="推理数据集名称 (默认: predictv3_data13)")
    group.add_argument("--organ", default=None,
                       help="器官数据集标识，格式: organ/id (如 heart/heart1, kidney/kidney2)")

    p.add_argument("--base-dir", default="./data/inference_data_with_full_field",
                   help="推理数据根目录 (默认: ./data/inference_data_with_full_field)")
    p.add_argument("--organ-dir", default="./data/processed_organ_datasets",
                   help="器官数据根目录 (默认: ./data/processed_organ_datasets)")
    p.add_argument("-t", "--timepoint", type=int, default=10,
                   help="时间点索引 (默认: 10)")
    p.add_argument("-z", "--zplane", type=int, default=13,
                   help="要预测的z平面索引 0-34 (默认: 13)")
    p.add_argument("-m", "--model", default="./model/best_model_标准.pth",
                   help="模型权重路径 (默认: ./model/best_model_final.pth)")
    p.add_argument("-o", "--output", default="./results/z13_plane_prediction.png",
                   help="结果图片保存路径 (默认: ./results/z13_plane_prediction.png)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                   help="计算设备 (默认: auto)")
    p.add_argument("--style", default="new", choices=["new", "classic"],
                   help="可视化风格: new=对称±5°C误差色阶+标注MAE/RMSE, classic=原始风格 (默认: new)")
    p.add_argument("--no-viz", action="store_true",
                   help="只输出指标，不生成图片")
    p.add_argument("--batch-size", type=int, default=16,
                   help="批处理大小 (默认: 16)")
    return p.parse_args()


def load_inference_data(dataset_dir, timepoint, device):
    """从推理数据集加载 (预缩放格式)."""
    tp_dir = os.path.join(dataset_dir, f"timepoint_{timepoint:03d}")
    field_path = os.path.join(tp_dir, "field_data.npy")
    temp_path = os.path.join(tp_dir, "full_temp_field.npy")

    if not os.path.exists(field_path) or not os.path.exists(temp_path):
        raise FileNotFoundError(f"数据文件不存在: {field_path} 或 {temp_path}")

    field_data = np.load(field_path).astype(np.float32)  # (4, 18, 34, 35) 已缩放
    full_temp_field = np.load(temp_path).astype(np.float32)  # (18, 34, 35) 已缩放

    field_data = np.transpose(field_data, (1, 2, 3, 0))  # -> (18, 34, 35, 4)

    field_tensor = torch.tensor(field_data).unsqueeze(0).to(device)
    temp_tensor = torch.tensor(full_temp_field).to(device)

    print(f"数据加载成功: {tp_dir}")
    print(f"  场数据形状: {field_data.shape}  |  温度场形状: {full_temp_field.shape}")
    return field_tensor, temp_tensor


def load_organ_data(organ_path, timepoint, device):
    """从器官数据集加载 (原始值，需缩放)."""
    time_file = os.path.join(organ_path, f"time_{timepoint:03d}.npy")
    mask_file = os.path.join(organ_path, "organ_mask.npy")

    if not os.path.exists(time_file):
        available = sorted([f for f in os.listdir(organ_path) if f.startswith("time_")])
        raise FileNotFoundError(
            f"时间点文件不存在: {time_file}\n"
            f"  可用时间点: {available[0]} ~ {available[-1]} ({len(available)} 个)"
        )

    raw = np.load(time_file).astype(np.float32)  # (4, 18, 34, 35) 原始值

    # 缩放
    scaled = raw.copy()
    scaled[0] /= SCALE_TEMP
    scaled[1] /= SCALE_CP
    scaled[2] /= SCALE_K
    scaled[3] /= SCALE_RHO

    # field: (4, 18, 34, 35) -> (18, 34, 35, 4)
    field_data = np.transpose(scaled, (1, 2, 3, 0))

    # ground truth: 缩放后的温度场 (18, 34, 35)
    full_temp_field = scaled[0]

    # organ mask (可选)
    organ_mask = None
    if os.path.exists(mask_file):
        organ_mask = np.load(mask_file).astype(np.float32)

    field_tensor = torch.tensor(field_data).unsqueeze(0).to(device)
    temp_tensor = torch.tensor(full_temp_field).to(device)

    print(f"数据加载成功: {time_file}")
    print(f"  场数据形状: {field_data.shape}  |  温度场形状: {full_temp_field.shape}")
    if organ_mask is not None:
        print(f"  organ_mask 已加载: {organ_mask.shape}")
    return field_tensor, temp_tensor, organ_mask


def predict_z_plane(model, field_tensor, full_temp_tensor, z_plane, device, batch_size):
    """预测整个z平面的温度.

    Returns:
        predicted: (18, 34) numpy数组，单位°C
        ground_truth: (18, 34) numpy数组，单位°C
    """
    model.to(device)
    model.eval()

    ground_truth = full_temp_tensor[:, :, z_plane].cpu().numpy() * SCALE_TEMP
    H, W = 18, 34
    predicted = np.zeros((H, W), dtype=np.float32)
    coords = [(x, y) for x in range(H) for y in range(W)]

    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            batch = coords[i:i + batch_size]
            bs = len(batch)

            queries = np.array([[x / (H - 1), y / (W - 1), z_plane / 34.0]
                                for x, y in batch], dtype=np.float32)
            query_tensor = torch.tensor(queries).to(device)
            batch_field = field_tensor.repeat(bs, 1, 1, 1, 1)

            pred = model(batch_field, query_tensor)
            pred = pred.cpu().numpy().flatten() * SCALE_TEMP

            for j, (x, y) in enumerate(batch):
                predicted[x, y] = pred[j]

    return predicted, ground_truth


def visualize(predicted, ground_truth, z_plane, save_path, style="new"):
    """可视化预测结果.

    Args:
        style: "new" = 对称±5°C误差色阶 + 标注MAE/RMSE
               "classic" = 原始风格，自动适配误差范围
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['mathtext.fontset'] = 'stix'

    diff = predicted - ground_truth
    mse = np.mean(diff ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(diff))

    if style == "new":
        _visualize_new(predicted, ground_truth, diff, z_plane, save_path, mae, rmse)
    else:
        _visualize_classic(predicted, ground_truth, diff, z_plane, save_path)

    print(f"图片已保存到: {save_path}")


def _visualize_classic(predicted, ground_truth, diff, z_plane, save_path):
    """经典风格: 自动适配误差色阶."""
    vmin, vmax = -100, 100
    max_diff = min(np.max(np.abs(diff)), 50)

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    titles = [
        f'Predicted Temperature (z={z_plane})',
        f'Ground Truth Temperature (z={z_plane})',
        'Temperature Difference (Pred - GT)',
        'Predicted vs True Temperature Values',
    ]

    im1 = axes[0].imshow(predicted, cmap='coolwarm', vmin=vmin, vmax=vmax)
    axes[0].set_title(titles[0], fontsize=12)
    axes[0].set_xlabel('Y', fontsize=10)
    axes[0].set_ylabel('X', fontsize=10)
    plt.colorbar(im1, ax=axes[0], shrink=0.8)

    im2 = axes[1].imshow(ground_truth, cmap='coolwarm', vmin=vmin, vmax=vmax)
    axes[1].set_title(titles[1], fontsize=12)
    axes[1].set_xlabel('Y', fontsize=10)
    axes[1].set_ylabel('X', fontsize=10)
    plt.colorbar(im2, ax=axes[1], shrink=0.8)

    im3 = axes[2].imshow(diff, cmap='RdBu_r', vmin=-max_diff, vmax=max_diff)
    axes[2].set_title(titles[2], fontsize=12)
    axes[2].set_xlabel('Y', fontsize=10)
    axes[2].set_ylabel('X', fontsize=10)
    plt.colorbar(im3, ax=axes[2], shrink=0.8)

    axes[3].scatter(ground_truth.flat, predicted.flat, alpha=0.6, s=10, color='blue')
    lo = min(ground_truth.min(), predicted.min())
    hi = max(ground_truth.max(), predicted.max())
    axes[3].plot([lo, hi], [lo, hi], 'r--', lw=2, label='Perfect Prediction')
    axes[3].set_xlabel('True Temperature (°C)', fontsize=10)
    axes[3].set_ylabel('Predicted Temperature (°C)', fontsize=10)
    axes[3].set_title(titles[3], fontsize=12)
    axes[3].legend(loc='upper left')
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def _visualize_new(predicted, ground_truth, diff, z_plane, save_path, mae, rmse):
    """新风格: 对称±5°C误差色阶 + 每张子图标注MAE/RMSE."""
    vmin, vmax = -100, 100
    diff_vmax = 5.0  # 对称误差色阶 ±5°C

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    titles = [
        f'Predicted Temperature (z={z_plane})',
        f'Ground Truth Temperature (z={z_plane})',
        'Temperature Difference (Pred $-$ GT)',
        'Scatter: Predicted vs True',
    ]

    # --- 子图1: 预测温度 ---
    im1 = axes[0].imshow(predicted, cmap='coolwarm', vmin=vmin, vmax=vmax)
    axes[0].set_title(titles[0], fontsize=12)
    axes[0].set_xlabel('Y', fontsize=10)
    axes[0].set_ylabel('X', fontsize=10)
    plt.colorbar(im1, ax=axes[0], shrink=0.8)
    # 标注 MAE / RMSE
    axes[0].text(0.5, -0.15,
                 f'MAE = {mae:.2f}°C\nRMSE = {rmse:.2f}°C',
                 transform=axes[0].transAxes, ha='center', va='top',
                 fontsize=10, color='black',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9))

    # --- 子图2: 真实温度 ---
    im2 = axes[1].imshow(ground_truth, cmap='coolwarm', vmin=vmin, vmax=vmax)
    axes[1].set_title(titles[1], fontsize=12)
    axes[1].set_xlabel('Y', fontsize=10)
    axes[1].set_ylabel('X', fontsize=10)
    plt.colorbar(im2, ax=axes[1], shrink=0.8)

    gt_min = ground_truth.min()
    gt_max = ground_truth.max()
    axes[1].text(0.5, -0.15,
                 f'Range: [{gt_min:.1f}, {gt_max:.1f}]°C',
                 transform=axes[1].transAxes, ha='center', va='top',
                 fontsize=10, color='black',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9))

    # --- 子图3: 差值图，对称 ±5°C ---
    # 将差值裁剪到 [-diff_vmax, diff_vmax]，超出部分用最深的颜色表示
    diff_clipped = np.clip(diff, -diff_vmax, diff_vmax)
    im3 = axes[2].imshow(diff_clipped, cmap='RdBu_r', vmin=-diff_vmax, vmax=diff_vmax)
    axes[2].set_title(titles[2], fontsize=12)
    axes[2].set_xlabel('Y', fontsize=10)
    axes[2].set_ylabel('X', fontsize=10)
    cbar3 = plt.colorbar(im3, ax=axes[2], shrink=0.8)
    cbar3.set_label('°C', fontsize=9)

    # 标注 MAE / RMSE 和超出范围的比例
    exceeding = np.sum(np.abs(diff) > diff_vmax)
    total = diff.size
    exceed_pct = 100.0 * exceeding / total
    axes[2].text(0.5, -0.15,
                 f'MAE = {mae:.2f}°C\nRMSE = {rmse:.2f}°C',
                 transform=axes[2].transAxes, ha='center', va='top',
                 fontsize=10, color='black',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9))
    if exceed_pct > 0.5:
        axes[2].text(0.5, -0.32,
                     f'({exceed_pct:.1f}% pixels beyond ±{diff_vmax:.0f}°C, clipped)',
                     transform=axes[2].transAxes, ha='center', va='top',
                     fontsize=8, color='red', style='italic')

    # --- 子图4: 散点图 ---
    axes[3].scatter(ground_truth.flat, predicted.flat, alpha=0.6, s=10, color='blue')
    lo = min(ground_truth.min(), predicted.min())
    hi = max(ground_truth.max(), predicted.max())
    axes[3].plot([lo, hi], [lo, hi], 'r--', lw=2, label='$y = x$')
    axes[3].set_xlabel('True Temperature (°C)', fontsize=10)
    axes[3].set_ylabel('Predicted Temperature (°C)', fontsize=10)
    axes[3].set_title(titles[3], fontsize=12)
    axes[3].legend(loc='upper left')
    axes[3].grid(True, alpha=0.3)
    # 标注 MAE / RMSE
    axes[3].text(0.05, 0.92,
                 f'MAE = {mae:.2f}°C\nRMSE = {rmse:.2f}°C',
                 transform=axes[3].transAxes, ha='left', va='top',
                 fontsize=10, color='black',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    # 稍微增大底部边距给标注文字留空间
    plt.subplots_adjust(bottom=0.18)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def compute_metrics(predicted, ground_truth):
    """计算并打印评估指标."""
    diff = predicted - ground_truth
    mse = np.mean(diff ** 2)
    mae = np.mean(np.abs(diff))
    max_err = np.max(np.abs(diff))

    ss_res = np.sum((predicted - ground_truth) ** 2)
    ss_tot = np.sum((ground_truth - np.mean(ground_truth)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0

    print(f"\n========== 评估指标 (z平面) ==========")
    print(f"MSE:       {mse:.4f}")
    print(f"MAE:       {mae:.4f}")
    print(f"Max Error: {max_err:.4f}")
    print(f"R² Score:  {r2:.4f}")
    print(f"预测温度范围: [{predicted.min():.2f}, {predicted.max():.2f}]")
    print(f"真实温度范围: [{ground_truth.min():.2f}, {ground_truth.max():.2f}]")
    print(f"======================================\n")


def main():
    args = parse_args()

    # 设备
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"设备: {device}")

    # 加载模型
    model = create_model()
    if os.path.exists(args.model):
        ckpt = torch.load(args.model, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"模型加载成功 (epoch {ckpt.get('epoch', '?')}): {args.model}")
    else:
        print(f"警告: 模型文件不存在 {args.model}，使用未训练模型")

    # 加载数据
    if args.organ:
        parts = args.organ.split("/")
        if len(parts) != 2:
            raise ValueError(f"--organ 格式应为 organ/id，例如 heart/heart1，收到: {args.organ}")
        organ, organ_id = parts
        organ_path = os.path.join(args.organ_dir, organ, organ_id)
        if not os.path.isdir(organ_path):
            raise FileNotFoundError(f"器官数据集目录不存在: {organ_path}")
        field_tensor, temp_tensor, organ_mask = load_organ_data(organ_path, args.timepoint, device)
    else:
        dataset_dir = os.path.join(args.base_dir, args.dataset)
        if not os.path.isdir(dataset_dir):
            raise FileNotFoundError(f"数据集目录不存在: {dataset_dir}")
        field_tensor, temp_tensor = load_inference_data(dataset_dir, args.timepoint, device)

    # 预测
    print(f"预测 z={args.zplane} 平面...")
    predicted, ground_truth = predict_z_plane(
        model, field_tensor, temp_tensor, args.zplane, device, args.batch_size)

    # 指标
    compute_metrics(predicted, ground_truth)

    # 可视化
    if not args.no_viz:
        visualize(predicted, ground_truth, args.zplane, args.output, style=args.style)

    print("完成!")


if __name__ == "__main__":
    main()
