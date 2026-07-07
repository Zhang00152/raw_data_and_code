import torch
import numpy as np
import os
import sys
import time
import matplotlib.pyplot as plt

# Ensure imports work regardless of CWD
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from network import create_model

# ── Publication-quality global style ──
import matplotlib
matplotlib.rcParams.update({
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
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})
matplotlib.rcParams['axes.unicode_minus'] = False


def load_test_data(test_data_path):
    """
    加载测试数据集
    
    Args:
        test_data_path: 测试数据集路径
        
    Returns:
        test_dataset: 测试数据集 (样本数, 4, 18, 34, 35)
        labels: 标签数据 (样本数, 1) - 目标温度值
        coordinates: 坐标数据 (样本数, 3) - 目标点坐标 (x, y, z)
    """
    # 构建测试数据文件路径
    test_data_file = os.path.join(test_data_path, "labeled_data.npy")
    labels_file = os.path.join(test_data_path, "labels.npy")
    coordinates_file = os.path.join(test_data_path, "coordinates.npy")
    
    if not os.path.exists(test_data_file):
        raise FileNotFoundError(f"测试数据文件不存在: {test_data_file}")
    
    if not os.path.exists(labels_file):
        raise FileNotFoundError(f"标签文件不存在: {labels_file}")
    
    if not os.path.exists(coordinates_file):
        raise FileNotFoundError(f"坐标文件不存在: {coordinates_file}")
    
    # 加载测试数据
    test_dataset = np.load(test_data_file)  # (样本数, 4, 18, 34, 35)
    labels = np.load(labels_file)  # (样本数, 1)
    coordinates = np.load(coordinates_file)  # (样本数, 3)
    
    # 检查数据是否已经过预处理
    print(f"加载的数据范围 - 数据集通道0 (温度): {test_dataset[:, 0, :, :, :].min():.4f} ~ {test_dataset[:, 0, :, :, :].max():.4f}")
    print(f"加载的数据范围 - 数据集通道1 (比热容): {test_dataset[:, 1, :, :, :].min():.4f} ~ {test_dataset[:, 1, :, :, :].max():.4f}")
    print(f"加载的数据范围 - 数据集通道2 (热导率): {test_dataset[:, 2, :, :, :].min():.4f} ~ {test_dataset[:, 2, :, :, :].max():.4f}")
    print(f"加载的数据范围 - 数据集通道3 (密度): {test_dataset[:, 3, :, :, :].min():.4f} ~ {test_dataset[:, 3, :, :, :].max():.4f}")
    print(f"加载的标签范围: {labels.min():.4f} ~ {labels.max():.4f}")
    
    return test_dataset, labels, coordinates


def load_simulation_data(sim_data_path):
    """
    加载仿真数据集用于对比
    
    Args:
        sim_data_path: 仿真数据集路径
        
    Returns:
        sim_dataset: 仿真数据集 (样本数, 4, 18, 34, 35)
        labels: 标签数据 (样本数, 1) - 目标温度值
        coordinates: 坐标数据 (样本数, 3) - 目标点坐标 (x, y, z)
    """
    # 构建仿真数据文件路径
    sim_data_file = os.path.join(sim_data_path, "labeled_data.npy")
    labels_file = os.path.join(sim_data_path, "labels.npy")
    coordinates_file = os.path.join(sim_data_path, "coordinates.npy")
    
    if not os.path.exists(sim_data_file):
        raise FileNotFoundError(f"仿真数据文件不存在: {sim_data_file}")
    
    if not os.path.exists(labels_file):
        raise FileNotFoundError(f"仿真标签文件不存在: {labels_file}")
    
    if not os.path.exists(coordinates_file):
        raise FileNotFoundError(f"仿真坐标文件不存在: {coordinates_file}")
    
    # 加载仿真数据
    sim_dataset = np.load(sim_data_file)  # (样本数, 4, 18, 34, 35)
    labels = np.load(labels_file)  # (样本数, 1)
    coordinates = np.load(coordinates_file)  # (样本数, 3)
    
    return sim_dataset, labels, coordinates


class TestData(torch.utils.data.Dataset):
    """
    测试数据集类
    """
    def __init__(self, test_data, labels, coordinates):
        """
        初始化测试数据集
        
        Args:
            test_data: 测试数据 (样本数, 4, 18, 34, 35)
            labels: 标签数据 (样本数, 1) - 目标温度值
            coordinates: 坐标数据 (样本数, 3) - 目标点坐标 (x, y, z)
        """
        self.test_data = test_data
        self.labels = labels
        self.coordinates = coordinates
    
    def __len__(self):
        return len(self.test_data)
    
    def __getitem__(self, idx):
        # 获取数据 (4, 18, 34, 35)
        sample_data = self.test_data[idx]
        
        # 转换为tensor并调整维度为 (18, 34, 35, 4) 与训练数据保持一致
        field = torch.tensor(sample_data, dtype=torch.float32)  # (4, 18, 34, 35)
        field = field.permute(1, 2, 3, 0)  # (18, 34, 35, 4)
        
        # 获取坐标并归一化到[0,1]范围
        coord = self.coordinates[idx]  # (3,) - (x, y, z)坐标
        # 将坐标归一化到[0,1]范围
        x_norm = coord[0] / 17.0  # x坐标范围是0-17
        y_norm = coord[1] / 33.0  # y坐标范围是0-33
        z_norm = coord[2] / 34.0  # z坐标范围是0-34
        query_point = torch.tensor([x_norm, y_norm, z_norm], dtype=torch.float32)  # (3,)
        
        # 目标温度（测试数据创建时已缩小100倍，在评估时再恢复原始尺度）
        target_temperature = torch.tensor([self.labels[idx, 0]], dtype=torch.float32)  # (1,)
        
        return field, query_point, target_temperature


def plot_temperature_over_time(predictions, targets, time_indices, save_path, title):
    """
    绘制温度随时间变化的对比图
    
    Args:
        predictions: 预测温度值数组
        targets: 真实温度值数组
        time_indices: 时间索引，用于x轴
        save_path: 保存路径
        title: 图表标题
    """
    plt.figure(figsize=(12, 6))
    plt.plot(time_indices, targets, label='Actual Temperature', linewidth=2, color='blue')
    plt.plot(time_indices, predictions, label='Predicted Temperature', linewidth=2, color='red', linestyle='--')
    plt.xlabel('Time Step', fontsize=12)
    plt.ylabel('Temperature (°C)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Temperature over time plot saved to: {save_path}")


def plot_separate_temperature_curves(predictions, targets, time_indices, save_path, title, data_type):
    """
    绘制温度随时间变化的分离曲线图
    
    Args:
        predictions: 预测温度值数组
        targets: 真实温度值数组
        time_indices: 时间索引，用于x轴
        save_path: 保存路径
        title: 图表标题
        data_type: 数据类型 ('real' 或 'simulated')
    """
    plt.figure(figsize=(12, 6))
    
    if data_type == 'real':
        plt.plot(time_indices, targets, label='Actual Temperature', linewidth=2, color='blue')
        plt.plot(time_indices, predictions, label='Predicted Temperature', linewidth=2, color='red', linestyle='--')
    else:  # simulated
        plt.plot(time_indices, targets, label='Simulated Temperature', linewidth=2, color='blue')
        plt.plot(time_indices, predictions, label='Predicted Temperature', linewidth=2, color='red', linestyle='--')
    
    plt.xlabel('Time Step', fontsize=12)
    plt.ylabel('Temperature (°C)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Separate temperature plot saved to: {save_path}")


def test_model(model_path, test_data_path, save_results_path='../results/test_results'):
    """
    测试训练好的模型在测试数据集上的表现
    
    Args:
        model_path: 训练好的模型路径
        test_data_path: 测试数据路径
        sim_data_path: 仿真数据路径 (可选)
        save_results_path: 结果保存路径
    """
    # 获取项目根目录的绝对路径
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 处理模型路径 - 相对于项目根目录
    if not os.path.isabs(model_path):
        model_path = os.path.join(project_root, model_path)
    
    # 处理测试数据路径 - 相对于项目根目录
    if not os.path.isabs(test_data_path):
        test_data_path = os.path.join(project_root, test_data_path)
    
    # 处理结果保存路径 - 相对于项目根目录
    if not os.path.isabs(save_results_path):
        save_results_path = os.path.join(project_root, save_results_path)

    # 转换为绝对路径
    model_path = os.path.abspath(model_path)
    test_data_path = os.path.abspath(test_data_path)
    save_results_path = os.path.abspath(save_results_path)
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    # 检查测试数据目录是否存在
    if not os.path.exists(test_data_path):
        raise FileNotFoundError(f"测试数据目录不存在: {test_data_path}")
    
    # 创建结果保存目录
    if not os.path.exists(save_results_path):
        os.makedirs(save_results_path)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建模型
    model = create_model()
    
    # 加载训练好的模型权重
    checkpoint = torch.load(model_path, map_location=device)
    
    # 尝试加载模型权重，如果结构不匹配则使用strict=False
    try:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("模型权重加载成功")
    except RuntimeError as e:
        print(f"标准加载失败: {e}")
        print("尝试使用strict=False加载模型权重...")
        # 只加载匹配的权重
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print("模型权重已加载（部分参数可能未加载）")
    
    model.to(device)
    print(f"模型已加载: {model_path}")
    
    model.to(device)
    
    # 加载测试数据
    print(f"加载测试数据: {test_data_path}")
    try:
        test_data, labels, coordinates = load_test_data(test_data_path)
        print(f"  数据形状: {test_data.shape}")
        print(f"  标签形状: {labels.shape}")
        print(f"  坐标形状: {coordinates.shape}")
        
        # 检查数据是否已经过预处理（通过检查值的范围）
        print(f"  数据范围 - 通道0 (温度): {test_data[:, 0, :, :, :].min():.4f} ~ {test_data[:, 0, :, :, :].max():.4f}")
        print(f"  数据范围 - 通道1 (比热容): {test_data[:, 1, :, :, :].min():.4f} ~ {test_data[:, 1, :, :, :].max():.4f}")
        print(f"  数据范围 - 通道2 (热导率): {test_data[:, 2, :, :, :].min():.4f} ~ {test_data[:, 2, :, :, :].max():.4f}")
        print(f"  数据范围 - 通道3 (密度): {test_data[:, 3, :, :, :].min():.4f} ~ {test_data[:, 3, :, :, :].max():.4f}")
        print(f"  标签范围: {labels.min():.4f} ~ {labels.max():.4f}")
    except Exception as e:
        print(f"  加载数据失败: {e}")
        return
    
    # 创建数据集和数据加载器
    dataset = TestData(test_data, labels, coordinates)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False)  # 修改batch_size为16以匹配训练时的设置
    
    # 评估模型
    model.eval()
    all_predictions = []
    all_targets = []
    
    # ========== Phase 1: Accuracy evaluation ==========
    all_predictions = []
    all_targets = []
    total_inference_time = 0.0
    total_model_calls = 0

    model.eval()
    total_batches = len(dataloader)
    print(f"  推理中 ({total_batches} batches)...", flush=True)
    with torch.no_grad():
        for idx, (field, query_point, target_temp) in enumerate(dataloader):
            field = field.to(device, non_blocking=True)
            query_point = query_point.to(device, non_blocking=True)
            target_temp = target_temp.to(device, non_blocking=True)

            # 前向传播 + 计时
            if device.type == 'cuda':
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                predicted_temp = model(field, query_point)
                end.record()
                torch.cuda.synchronize()
                elapsed = start.elapsed_time(end) / 1000.0  # ms → s
            else:
                t0 = time.perf_counter()
                predicted_temp = model(field, query_point)
                elapsed = time.perf_counter() - t0

            if (idx + 1) % 500 == 0:
                print(f"    进度: {idx+1}/{total_batches} batches "
                      f"({100*(idx+1)/total_batches:.0f}%)", flush=True)

            total_inference_time += elapsed
            total_model_calls += field.shape[0]

            if torch.isnan(predicted_temp).any() or torch.isinf(predicted_temp).any():
                print(f"警告: 检测到无效的预测值")
                predicted_temp = torch.zeros_like(predicted_temp)
            predicted_temp = torch.clamp(predicted_temp, -10, 10)

            predicted_temp_original = predicted_temp * 100.0
            target_temp_original = target_temp * 100.0

            all_predictions.extend(predicted_temp_original.cpu().numpy())
            all_targets.extend(target_temp_original.cpu().numpy())

    all_predictions = np.array(all_predictions).flatten()
    all_targets = np.array(all_targets).flatten()

    mse = np.mean((all_targets - all_predictions) ** 2)
    mae = np.mean(np.abs(all_targets - all_predictions))
    rmse = np.sqrt(mse)
    ss_res = np.sum((all_targets - all_predictions) ** 2)
    ss_tot = np.sum((all_targets - np.mean(all_targets)) ** 2)
    r2_score = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    avg_single_time = total_inference_time / total_model_calls

    print(f"\n测试结果:")
    print(f"  总样本数: {len(all_targets)}")
    print(f"  MSE: {mse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R² Score: {r2_score:.4f}")
    print(f"\n  推理耗时统计 (eval期间采集):")
    print(f"    总推理耗时: {total_inference_time:.3f}s (共 {total_model_calls} 次forward)")
    print(f"  单点平均: {avg_single_time*1000:.2f} ms/query")

    # ========== Phase 2: Full-field inference benchmark ==========
    print(f"\n{'='*60}")
    print(f"  全温度场推理耗时基准测试")
    print(f"{'='*60}")

    # Get one sample from the test set
    sample_data = test_data[0]
    field_single = torch.tensor(sample_data, dtype=torch.float32)
    field_single = field_single.permute(1, 2, 3, 0)
    field_single = field_single.unsqueeze(0).to(device)

    H, W, D = 18, 34, 35
    total_points = H * W * D  # 21,420

    xs = torch.arange(H, dtype=torch.float32) / (H - 1)
    ys = torch.arange(W, dtype=torch.float32) / (W - 1)
    zs = torch.arange(D, dtype=torch.float32) / (D - 1)
    grid_x, grid_y, grid_z = torch.meshgrid(xs, ys, zs, indexing='ij')
    all_queries = torch.stack([grid_x, grid_y, grid_z], dim=-1).reshape(-1, 3).to(device)

    # Warm-up
    print("  预热中 (3次)...")
    for _ in range(3):
        _ = model(field_single.repeat(64, 1, 1, 1, 1), all_queries[:64])

    # Full-field inference
    BATCH_SIZE = 256
    field_expanded = field_single.repeat(BATCH_SIZE, 1, 1, 1, 1)

    model.eval()
    with torch.no_grad():
        if device.type == 'cuda':
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            t0 = time.perf_counter()

        for i in range(0, total_points, BATCH_SIZE):
            end_idx = min(i + BATCH_SIZE, total_points)
            actual_bs = end_idx - i
            batch_queries = all_queries[i:end_idx]
            batch_field = field_single.repeat(actual_bs, 1, 1, 1, 1) if actual_bs < BATCH_SIZE else field_expanded
            _ = model(batch_field, batch_queries)

        if device.type == 'cuda':
            end.record()
            torch.cuda.synchronize()
            full_field_time = start.elapsed_time(end) / 1000.0
        else:
            full_field_time = time.perf_counter() - t0

    per_point_time = full_field_time / total_points * 1000
    throughput = total_points / full_field_time

    print(f"    网格规模: 18×34×35 = {total_points:,} 点")
    print(f"    推理批大小: {BATCH_SIZE}")
    print(f"    全量一次推理耗时: {full_field_time:.3f}s")
    print(f"    平均每点: {per_point_time:.3f} ms")
    print(f"    吞吐: {throughput:.0f} queries/s")
    print(f"{'='*60}")
    
    # ========== Figure 1: Predictions vs Targets ==========
    t = np.asarray(all_targets).flatten()
    m = np.asarray(all_predictions).flatten()
    error_arr = t - m
    sigma = np.std(error_arr)

    fig, ax = plt.subplots(figsize=(5.8, 5.6))

    # Hexbin with log-norm color scale — makes both low-density and high-density
    # regions clearly visible, unlike linear colormap that washes out tails
    from matplotlib.colors import LogNorm, LinearSegmentedColormap

    # Custom colormap: deep blue → cyan → green → yellow → orange → red
    custom_cmap = LinearSegmentedColormap.from_list('blue2red', [
        (0.0,   '#0D3B66'),   # deep navy blue
        (0.12,  '#1A6FA0'),   # medium blue
        (0.25,  '#2CA0B0'),   # teal/cyan
        (0.40,  '#3CBB75'),   # green
        (0.55,  '#A8D948'),   # yellow-green
        (0.70,  '#F5D44B'),   # bright yellow
        (0.82,  '#F2A03D'),   # orange
        (0.92,  '#E85D3F'),   # red-orange
        (1.0,   '#C92027'),   # deep red
    ])

    hb = ax.hexbin(t, m, gridsize=55, cmap=custom_cmap, mincnt=1,
                    linewidths=0, alpha=0.98,
                    norm=LogNorm(vmin=0.5, vmax=max(10, np.histogram2d(t, m, bins=55)[0].max())))
    cb = plt.colorbar(hb, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label('Count', fontsize=11)
    cb.ax.tick_params(labelsize=9)

    # Identity line
    lo = min(t.min(), m.min())
    hi = max(t.max(), m.max())
    pad = (hi - lo) * 0.04
    ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], 'k--', lw=1.5, alpha=0.9, label='$y = x$')

    # ±2σ lines
    ax.plot([lo-pad, hi+pad], [lo-pad-2*sigma, hi+pad-2*sigma],
            'r:', lw=1.0, alpha=0.7, label=r'$\pm2\sigma$')
    ax.plot([lo-pad, hi+pad], [lo-pad+2*sigma, hi+pad+2*sigma],
            'r:', lw=1.0, alpha=0.7)

    # Metrics box — upper-left this time, more readable against dark bg
    text = (f'RMSE = {rmse:.2f} °C\nMAE  = {mae:.2f} °C\n'
            f'R²   = {r2_score:.4f}\nN = {len(t):,}')
    ax.text(0.03, 0.97, text, transform=ax.transAxes, ha='left', va='top',
            fontsize=10, fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                      edgecolor='white', alpha=0.92, linewidth=0))

    ax.legend(loc='lower right', framealpha=0.9, edgecolor='white', fontsize=10)
    ax.set_xlabel('True Temperature (°C)')
    ax.set_ylabel('Predicted Temperature (°C)')
    ax.set_xlim(lo-pad, hi+pad)
    ax.set_ylim(lo-pad, hi+pad)

    fig.tight_layout()
    test_save_path = os.path.join(save_results_path, 'fig_predictions_vs_targets.png')
    fig.savefig(test_save_path)
    plt.close(fig)
    print(f"预测vs实测图已保存到: {test_save_path}")

    # ========== Figure 2: Error Distribution Histogram ==========
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    p1_e, p99_e = np.percentile(error_arr, [1, 99])
    n_bins = 70
    bins = np.linspace(p1_e, p99_e, n_bins + 1)

    # Two-color bar coloring: negative errors in blue, positive in red
    # Split histogram into negative and positive parts
    neg_mask = error_arr < 0
    pos_mask = error_arr >= 0

    n_neg, _, patches_neg = ax.hist(error_arr[neg_mask], bins=bins,
                                     alpha=0.85, edgecolor='white', linewidth=0.15,
                                     color='#2166AC', label=f'Under-predict ({neg_mask.sum():,})')
    n_pos, _, patches_pos = ax.hist(error_arr[pos_mask], bins=bins,
                                     alpha=0.85, edgecolor='white', linewidth=0.15,
                                     color='#B2182B', label=f'Over-predict ({pos_mask.sum():,})')

    # Reference lines
    ax.axvline(0, color='black', linewidth=1.2, alpha=0.8)
    med_val = np.median(error_arr)
    mean_val = np.mean(error_arr)
    ax.axvline(med_val, color='#DAA520', linestyle='--', linewidth=1.5,
               label=f'Median = {med_val:.2f} °C')
    ax.axvline(mean_val, color='#006400', linestyle='-', linewidth=1.5,
               label=f'Mean = {mean_val:.2f} °C')

    # Percentile annotations at top
    p5, p95 = np.percentile(error_arr, [5, 95])
    ymax = max(n_neg.max(), n_pos.max()) * 0.92
    for pv, name in [(p5, 'P5'), (p95, 'P95')]:
        ax.axvline(pv, color='gray', linestyle=':', linewidth=0.8, alpha=0.6)
        ax.annotate(f'{name}: {pv:.1f}', xy=(pv, ymax),
                    fontsize=8, color='gray', ha='center',
                    xytext=(0, 4), textcoords='offset points')

    # Normal-fit overlay for reference
    from scipy import stats as scistats
    x_fit = np.linspace(p1_e, p99_e, 200)
    normal_fit = scistats.norm.pdf(x_fit, mean_val, sigma) * len(error_arr) * (bins[1] - bins[0])
    ax.plot(x_fit, normal_fit, 'k-', lw=1.2, alpha=0.5, label='Normal fit')

    ax.set_xlabel('Prediction Error (°C)')
    ax.set_ylabel('Count')
    ax.legend(fontsize=9, framealpha=0.8, edgecolor='gray', ncol=2)
    ax.set_xlim(p1_e, p99_e)

    fig.tight_layout()
    error_hist_path = os.path.join(save_results_path, 'fig_error_distribution.png')
    fig.savefig(error_hist_path)
    plt.close(fig)
    print(f"误差分布图已保存到: {error_hist_path}")

    # ========== Figure 3: Error Map — spatial difference on 3 Z-planes ==========
    # Pick the median-error sample for a representative error map
    med_idx = np.argsort(np.abs(error_arr))[len(error_arr) // 2]
    if med_idx >= len(test_data):
        med_idx = 0
    sample_field = test_data[med_idx]
    sample_coord = coordinates[med_idx]
    sample_label = labels[med_idx][0]

    print(f"生成误差空间分布图 (sample {med_idx}, median error = {error_arr[med_idx]:.2f}°C)...")

    # Compute full-field prediction on 3 Z-planes
    field_t = torch.tensor(sample_field, dtype=torch.float32).to(device)
    field_t = field_t.permute(1, 2, 3, 0).unsqueeze(0)  # (1, 18, 34, 35, 4)
    H, W, D = 18, 34, 35

    # Predict all (x,y) on 3 Z-planes at once
    z_planes = [6, 17, 28]
    pred_maps = []
    gt_maps = []

    model.eval()
    with torch.no_grad():
        for zp in z_planes:
            z_n = zp / (D - 1)
            pred_slice = np.zeros((H, W), dtype=np.float32)
            for xi in range(H):
                queries = torch.tensor([[xi/(H-1), yi/(W-1), z_n] for yi in range(W)],
                                       dtype=torch.float32).to(device)
                field_rep = field_t.repeat(W, 1, 1, 1, 1)
                pred = model(field_rep, queries)
                pred_slice[xi, :] = pred.cpu().numpy().ravel()
            pred_maps.append(pred_slice * 100.0)  # °C
            gt_maps.append(sample_field[0, :, :, zp] * 100.0)  # °C

    # Plot: 3×2 grid — top row = predicted, bottom row = error (pred - true)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    vmin_t = np.percentile(np.concatenate([g.ravel() for g in gt_maps] +
                                           [p.ravel() for p in pred_maps]), 2)
    vmax_t = np.percentile(np.concatenate([g.ravel() for g in gt_maps] +
                                           [p.ravel() for p in pred_maps]), 98)
    v_abs = max(abs(vmin_t), abs(vmax_t))
    vmin_t, vmax_t = -v_abs, v_abs

    for col, zp in enumerate(z_planes):
        # Top: Ground truth
        ax = axes[0, col]
        im = ax.imshow(gt_maps[col].T, origin='lower', cmap='coolwarm',
                        vmin=vmin_t, vmax=vmax_t, aspect='auto')
        ax.set_title(f'$z={zp}$', fontsize=12, fontweight='bold')
        ax.set_xlabel('$X$' if col < 2 else '$X$'); ax.set_ylabel('$Y$' if col == 0 else '')

        # Bottom: Error (pred - true)
        ax = axes[1, col]
        err_map = pred_maps[col] - gt_maps[col]
        emax = np.percentile(np.abs(err_map), 98)
        im2 = ax.imshow(err_map.T, origin='lower', cmap='RdBu_r',
                         vmin=-emax, vmax=emax, aspect='auto')
        ax.set_title(f'$z={zp}$', fontsize=12, fontweight='bold')
        ax.set_xlabel('$X$'); ax.set_ylabel('$Y$' if col == 0 else '')

    # Single colorbar for temperature
    cax_t = fig.add_axes([0.92, 0.55, 0.012, 0.32])
    cb_t = fig.colorbar(im, cax=cax_t)
    cb_t.set_label('Temperature (°C)', fontsize=10)

    # Single colorbar for error
    cax_e = fig.add_axes([0.92, 0.12, 0.012, 0.32])
    cb_e = fig.colorbar(im2, cax=cax_e)
    cb_e.set_label('Error (°C)', fontsize=10)

    fig.suptitle(f'Spatial Error Distribution (sample #{med_idx})',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.subplots_adjust(left=0.06, right=0.90, top=0.92, bottom=0.06)
    error_map_path = os.path.join(save_results_path, 'fig_error_spatial_map.png')
    fig.savefig(error_map_path)
    plt.close(fig)
    print(f"误差空间分布图已保存到: {error_map_path}")


if __name__ == "__main__":
    print("Starting evaluation...", flush=True)
    import argparse

    # 获取项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 添加命令行参数解析
    parser = argparse.ArgumentParser(description='测试训练好的温度场预测模型')
    parser.add_argument('--model_path', type=str, default=os.path.join(project_root, 'model/best_model_标准.pth'),
                        help='训练好的模型路径')
    parser.add_argument('--test_data_path', type=str,
                        default=os.path.join(project_root, 'data/mixed_data_new/val_data'),
                        help='测试数据路径')
    parser.add_argument('--save_results_path', type=str, default=os.path.join(project_root, 'results/test_results'),
                        help='结果保存路径')
    parser.add_argument('--device', type=str, default=None,
                        help='指定设备 ("cpu", "cuda", "cuda:0"等)')

    args = parser.parse_args()

    # 解析设备参数
    if args.device:
        try:
            device = torch.device(args.device)
            if args.device.startswith('cuda') and not torch.cuda.is_available():
                print(f"警告: CUDA不可用，使用CPU")
                device = torch.device('cpu')
        except Exception as e:
            print(f"设备参数错误: {e}，使用默认设备")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 测试模型
    test_model(args.model_path, args.test_data_path, save_results_path=args.save_results_path)