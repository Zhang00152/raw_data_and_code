"""
纯监督学习的 Baseline 模型: 使用 3D U-Net 架构进行温度场预测

根据您的要求，此代码:
1.  使用标准的 3D U-Net 架构，包含跳跃连接
2.  仅依赖成对的监督数据 (HSL -> TF) 进行训练，不包含任何物理信息
3.  设计简洁，旨在作为一个 strong baseline，便于与物理信息模型 (PI-UNet) 进行比较

模型结构说明:
-   **编码器 (Encoder)**: 通过一系列卷积逐步下采样特征图，同时增加通道数
-   **瓶颈层 (Bottleneck)**: 在最低分辨率处进行特征提取
-   **解码器 (Decoder)**: 通过上采样逐步上采样回原始分辨率
-   **跳跃连接**: 从编码器到解码器的对应层连接，传递空间信息

使用说明:
1.  **数据集**: 加载由datachange.py生成的4通道数据 (稀疏温度场, 比热容, 热导率, 密度)
2.  **网格大小**: `GRID_SIZE` 必须能适配网络结构
3.  **标准化**: 所有数据已经过标准化处理

作者: 根据您的要求修改
日期: 2026-01-26
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt


# ========================
# 1. 自定义数据集 (使用datachange.py的数据格式)
# ========================
class HeatSourceLayoutDataset(Dataset):
    """
    加载由datachange.py生成的数据集
    数据形状: (样本数, 4, 18, 34, 35)
    通道0: 稀疏温度场 (Sparse Temperature field)
    通道1: 比热容 (Specific heat capacity)
    通道2: 热导率 (Thermal conductivity)
    通道3: 密度 (Density)
    """
    def __init__(self, data_path, labels_path=None, coordinates_path=None, mesh_size=(18, 34, 35)):
        """
        Args:
            data_path: 数据文件路径 (例如 "test_data.npy")
            labels_path: 标签文件路径 (例如 "test_labels.npy")
            coordinates_path: 坐标文件路径 (例如 "test_coordinates.npy")
            mesh_size: 网格分辨率 (H, W, D)
        """
        # 加载数据
        self.data = np.load(data_path)
        self.labels = np.load(labels_path) if labels_path else None
        self.coordinates = np.load(coordinates_path) if coordinates_path else None
        self.mesh_size = mesh_size
        
        # 使用全部4个通道
        # 数据形状: (N, 4, 18, 34, 35) -> (N, 4, 18, 34, 35)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 获取全部4个通道的数据
        all_channels = self.data[idx]  # (4, 18, 34, 35)
        
        # 转换为PyTorch张量
        input_3d = torch.tensor(all_channels, dtype=torch.float32)  # (4, 18, 34, 35)
        
        # 构建返回字典
        result = {'source_layout': input_3d}
        
        # 如果有标签，添加标签
        if self.labels is not None:
            label = torch.tensor(self.labels[idx][0], dtype=torch.float32)  # 取温度值
            result['label'] = label
        
        # 如果有坐标，添加坐标
        if self.coordinates is not None:
            coord = torch.tensor(self.coordinates[idx], dtype=torch.float32)  # (x, y, z)
            result['coordinates'] = coord
        
        return result


# ========================
# 2. 3D U-Net 模型架构
# ========================
class DoubleConv3D(nn.Module):
    """(convolution => [GN] => GELU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            # 使用反射填充 (replicate padding)
            nn.Conv3d(in_channels, mid_channels, kernel_size=3, padding=1, padding_mode='replicate'),
            nn.GroupNorm(num_groups=8, num_channels=mid_channels), # GroupNorm
            nn.GELU(), # GELU 激活函数
            nn.Conv3d(mid_channels, out_channels, kernel_size=3, padding=1, padding_mode='replicate'),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.double_conv(x)


class Down3D(nn.Module):
    """Downscaling with avg pool followed by DoubleConv3D"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.AvgPool3d(2), # 平均池化
            DoubleConv3D(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up3D(nn.Module):
    """Upscaling using trilinear interpolation then DoubleConv3D"""
    def __init__(self, x1_channels, x2_channels, out_channels, trilinear=True):
        super().__init__()
        # 使用三线性插值而非转置卷积
        self.trilinear = trilinear
        self.x1_channels = x1_channels
        self.x2_channels = x2_channels
        self.total_input_channels = x1_channels + x2_channels  # 连接后的总通道数
        
        if trilinear:
            self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
            # 输入通道数是x1和x2连接后的总通道数
            self.conv = DoubleConv3D(self.total_input_channels, out_channels, out_channels)
        else:
            self.up = nn.ConvTranspose3d(x1_channels, x1_channels // 2, kernel_size=2, stride=2)
            # 输入通道数是x1和x2连接后的总通道数
            self.conv = DoubleConv3D(self.total_input_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CDHW
        diffZ = x2.size()[2] - x1.size()[2]
        diffY = x2.size()[3] - x1.size()[3]
        diffX = x2.size()[4] - x1.size()[4]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                         diffY // 2, diffY - diffY // 2,
                         diffZ // 2, diffZ - diffZ // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv3D, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class SL_UNet3D(nn.Module):
    """
    3D Supervised Learning U-Net for Heat Source Layout Temperature Field Prediction.
    纯监督学习的3D U-Net模型，不包含任何物理信息。
    """
    def __init__(self, n_channels=4, n_classes=1, trilinear=True, input_height=18, input_width=34, input_depth=35):
        super(SL_UNet3D, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.trilinear = trilinear

        self.inc = DoubleConv3D(n_channels, 64)
        self.down1 = Down3D(64, 128)
        self.down2 = Down3D(128, 256)
        self.down3 = Down3D(256, 512)
        
        factor = 2 if trilinear else 1
        
        # 根据输入尺寸确定网络深度，防止特征图尺寸过小
        # 计算经过4次下采样后剩余的最小尺寸
        h_after_4_downsamples = input_height // 16  # 经过4次下采样后
        w_after_4_downsamples = input_width // 16  # 经过4次下采样后
        d_after_4_downsamples = input_depth // 16  # 经过4次下采样后
        
        # 只有当4次下采样后尺寸仍然足够大时才添加第4个下采样层
        if h_after_4_downsamples >= 2 and w_after_4_downsamples >= 2 and d_after_4_downsamples >= 2:
            self.down4 = Down3D(512, 1024 // factor)
            self.has_down4 = True
            # 有第4个下采样层的情况
            # x5的通道数是1024//factor，x4的通道数是512，输出是512//factor
            self.up1 = Up3D(1024 // factor, 512, 512 // factor, trilinear)
            self.up2 = Up3D(512, 256, 256, trilinear)
        else:
            self.has_down4 = False
            # 没有第4个下采样层的情况
            # x4的通道数是512，x3的通道数是256，输出是256
            self.up1 = Up3D(512, 256, 256, trilinear)
            self.up2 = Up3D(256, 128, 128, trilinear)
        
        # 无论是否有down4，下面几层都是一样的
        self.up3 = Up3D(128, 64, 64, trilinear)
        self.outc = OutConv3D(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        
        if self.has_down4:
            x5 = self.down4(x4)
            x = self.up1(x5, x4)  # 使用x5和x4进行上采样
        else:
            x = self.up1(x4, x3)  # 使用x4和x3进行上采样
        
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        logits = self.outc(x)
        return logits


# ========================
# 3. 监督学习损失函数
# ========================
def compute_supervised_loss(model_output, query_points, true_temperatures):
    """
    计算监督学习损失，针对查询点的温度预测
    
    Args:
        model_output (Tensor): 模型预测的完整温度场, shape [B, 1, H, W, D]
        query_points (Tensor): 查询点的归一化坐标, shape [B, 3] (x, y, z)
        true_temperatures (Tensor): 真实温度值, shape [B, 1]
        
    Returns:
        loss (Tensor): 监督损失值
    """
    import torch.nn.functional as F
    
    device = model_output.device
    B, _, H, W, D = model_output.shape
    
    # 将归一化坐标转换为-1到1之间的坐标（用于grid_sample）
    x_norm = query_points[:, 0]  # x对应width
    y_norm = query_points[:, 1]  # y对应height  
    z_norm = query_points[:, 2]  # z对应depth
    
    # 转换到grid_sample所需的坐标系 [-1, 1]
    x_grid = 2.0 * x_norm - 1.0  # [0,1] -> [-1,1]
    y_grid = 2.0 * y_norm - 1.0  # [0,1] -> [-1,1] 
    z_grid = 2.0 * z_norm - 1.0  # [0,1] -> [-1,1]
    
    # 创建采样网格 [B, 1, 1, 1, 3]，顺序是 [z, y, x]，因为grid_sample期望[D, H, W]顺序
    grid = torch.stack((z_grid, y_grid, x_grid), dim=-1).unsqueeze(1).unsqueeze(1).unsqueeze(1)  # [B, 1, 1, 1, 3]
    
    # 重排模型输出张量，使其符合grid_sample的格式要求 [B, C, D, H, W]
    temp_reorder = model_output.permute(0, 1, 4, 2, 3)  # [B, 1, D, H, W]
    
    # 使用三线性插值提取查询点的温度
    sampled_temps = F.grid_sample(
        temp_reorder, 
        grid, 
        mode='bilinear', 
        padding_mode='border',  # 使用边界值填充，避免NaN
        align_corners=True
    )  # [B, 1, 1, 1, 1]
    
    # 展平结果
    pred_temps = sampled_temps.squeeze(-1).squeeze(-1).squeeze(-1)  # [B, 1]
    
    # 计算MSE损失
    supervised_loss = F.mse_loss(pred_temps, true_temperatures)
    
    return supervised_loss


# ========================
# 4. 评估指标计算
# ========================
def calculate_metrics(predictions, targets):
    """
    计算预测结果的评估指标
    
    Args:
        predictions: 预测值 (numpy array)
        targets: 真实值 (numpy array)
    
    Returns:
        dict: 包含MSE和MAE指标的字典
    """
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    # 计算MSE (均方误差)
    mse = np.mean((predictions - targets) ** 2)
    
    # 计算MAE (平均绝对误差)
    mae = np.mean(np.abs(predictions - targets))
    
    # 计算RMSE (均方根误差)
    rmse = np.sqrt(mse)
    
    return {
        'MSE': mse,
        'MAE': mae,
        'RMSE': rmse
    }


def extract_point_prediction(model_output, query_point, device):
    """
    从模型输出的温度场中提取查询点的温度值
    
    Args:
        model_output (Tensor): 模型预测的温度场, shape [B, 1, H, W, D].
        query_point (Tensor): 查询点坐标, shape [B, 3] (x, y, z)
        device: 运行设备
    
    Returns:
        extracted_temps (Tensor): 提取的温度值, shape [B, 1]
    """
    import torch.nn.functional as F
    
    B, _, H, W, D = model_output.shape
    
    # 将归一化坐标转换为-1到1之间的坐标（用于grid_sample）
    x_norm = query_point[:, 0]  # x对应width
    y_norm = query_point[:, 1]  # y对应height  
    z_norm = query_point[:, 2]  # z对应depth
    
    # 转换到grid_sample所需的坐标系 [-1, 1]
    x_grid = 2.0 * x_norm - 1.0  # [0,1] -> [-1,1]
    y_grid = 2.0 * y_norm - 1.0  # [0,1] -> [-1,1] 
    z_grid = 2.0 * z_norm - 1.0  # [0,1] -> [-1,1]
    
    # 创建采样网格 [B, 1, 1, 1, 3]，顺序是 [z, y, x]，因为grid_sample期望[D, H, W]顺序
    grid = torch.stack((z_grid, y_grid, x_grid), dim=-1).unsqueeze(1).unsqueeze(1).unsqueeze(1).to(device)  # [B, 1, 1, 1, 3]，移动到指定设备
    
    # 重排模型输出张量，使其符合grid_sample的格式要求 [B, C, D, H, W]
    temp_reorder = model_output.permute(0, 1, 4, 2, 3)  # [B, 1, D, H, W]
    
    # 使用三线性插值提取查询点的温度
    sampled_temps = F.grid_sample(
        temp_reorder, 
        grid, 
        mode='bilinear', 
        padding_mode='border',  # 使用边界值填充，避免NaN
        align_corners=True
    )  # [B, 1, 1, 1, 1]
    
    # 展平结果
    extracted_temps = sampled_temps.squeeze(-1).squeeze(-1).squeeze(-1)  # [B, 1]
    
    return extracted_temps


# ========================
# 5. 可视化功能
# ========================
def plot_predictions_vs_targets(targets, predictions, save_path='../results/predictions_vs_targets_scatter.png'):
    """
    绘制预测值与真实值的对比图
    
    Args:
        targets: 真实值数组
        predictions: 预测值数组
        save_path: 图像保存路径
    """
    # 创建保存目录
    result_dir = os.path.dirname(save_path)
    if result_dir and not os.path.exists(result_dir):
        os.makedirs(result_dir, exist_ok=True)
    
    # 转换为numpy数组并展平
    targets = np.array(targets).flatten()
    predictions = np.array(predictions).flatten()
    
    # 绘制散点图
    plt.figure(figsize=(10, 8))
    plt.scatter(targets, predictions, alpha=0.6, color='blue', s=30)
    plt.xlabel('True Temperature (°C)', fontsize=12)
    plt.ylabel('Predicted Temperature (°C)', fontsize=12)
    plt.title('Predicted vs True Temperature Values', fontsize=14, fontweight='bold')
    
    # 绘制理想预测线
    min_val = min(np.min(targets), np.min(predictions))
    max_val = max(np.max(targets), np.max(predictions))
    margin = (max_val - min_val) * 0.05  # 添加5%的边距
    min_val -= margin
    max_val += margin
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal Prediction')
    
    # 计算R²分数和RMSE
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2_score = 1 - (ss_res / ss_tot)
    rmse = np.sqrt(np.mean((targets - predictions) ** 2))
    
    text_str = f'R² = {r2_score:.4f}\nRMSE = {rmse:.2f}°C'
    plt.text(0.05, 0.95, text_str, transform=plt.gca().transAxes, 
             verticalalignment='top', horizontalalignment='left',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             fontsize=11, fontfamily='monospace')
    
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"预测结果对比图已保存到: {save_path}")


def visualize_temperature_field_and_comparison(model, test_dataloader, test_dataset, device, save_path='../results/temperature_field_visualization.png'):
    """
    可视化温度场预测结果和真实值与预测值的对比
    
    Args:
        model: 训练好的模型
        test_dataloader: 测试数据加载器
        test_dataset: 测试数据集
        device: 运行设备
        save_path: 可视化结果保存路径
    """
    # 创建保存目录
    result_dir = os.path.dirname(save_path)
    if result_dir and not os.path.exists(result_dir):
        os.makedirs(result_dir, exist_ok=True)
    
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        # 遍历整个测试数据集
        for batch_idx, batch in enumerate(test_dataloader):
            source_layout = batch['source_layout'].to(device)
            
            if 'label' in batch:
                labels = batch['label']  # 不移到GPU，因为计算指标时需要原始值
            else:
                print("没有标签数据用于可视化")
                continue
            
            # 检查是否有坐标数据
            if 'coordinates' not in batch:
                print("警告: 批次中没有坐标信息，无法进行精确预测")
                continue
            
            # 预测完整温度场
            temp_pred = model(source_layout)  # [B, 1, H, W, D]
            
            # 处理批次中的每个样本
            batch_size = source_layout.shape[0]
            
            for i in range(batch_size):
                # 获取当前样本的坐标
                coords = batch['coordinates'][i]  # (x, y, z) 归一化坐标
                
                # 使用可微分插值提取温度值
                query_point = coords.unsqueeze(0)  # [1, 3]
                
                # 从预测的温度场中提取查询点的温度
                pred_temp_scaled = extract_point_prediction(temp_pred[i:i+1], query_point, device)  # [1, 1]
                
                # 将预测温度还原到原始尺度（乘以100）
                pred_temp_original = pred_temp_scaled.cpu().item() * 100.0
                
                # 将标签温度还原到原始尺度（乘以100）
                true_temp_original = labels[i].item() * 100.0
                
                # 收集预测值、真实值和坐标
                all_predictions.append(pred_temp_original)
                all_targets.append(true_temp_original)
        
        # 绘制所有样本的预测值vs真实值散点图（使用原始尺度）
        if all_predictions and all_targets:
            plot_predictions_vs_targets(all_targets, all_predictions, 
                                      save_path=os.path.join(os.path.dirname(save_path), 'predictions_vs_targets_scatter.png'))
            print(f"已完成所有{len(all_predictions)}个样本的预测vs真实值对比图（原始尺度）")


# ========================
# 6. 训练循环示例
# ========================
if __name__ == "__main__":
    # --- 解析命令行参数 ---
    parser = argparse.ArgumentParser(description='3D U-Net 温度场预测模型训练和评估')
    parser.add_argument('--mode', type=str, choices=['train', 'eval', 'both', 'finetune'], default='both',
                        help='运行模式: train(仅训练), eval(仅评估), both(训练+评估), finetune(微调)')
    parser.add_argument('--model_path', type=str, default='../../sl_unet_3d_model_finetuned.pth',
                        help='模型保存/加载路径')
    parser.add_argument('--data_dir', type=str, default='../mixed_data_new/train_data',
                        help='训练数据目录')
    parser.add_argument('--test_data_dir', type=str, default='../mixed_data_new/organ_labeled_data_liver',
                        help='测试数据目录')
    parser.add_argument('--contaminated_data_dir', type=str, default='../mixed_data_new/contaminated_data',
                        help='用于微调的数据目录')
    parser.add_argument('--batch_size', type=int, default=16,  # 3D数据需要较小的batch size
                        help='批处理大小')
    parser.add_argument('--num_epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--finetune_epochs', type=int, default=30,
                        help='微调轮数')
    parser.add_argument('--learning_rate', type=float, default=0.0001,  # 降低学习率
                        help='学习率')
    parser.add_argument('--finetune_lr', type=float, default=0.00001,  # 更低的学习率用于微调
                        help='微调时的学习率')
    parser.add_argument('--device', type=str, default=None,
                        help='指定设备 ("cpu", "cuda", "cuda:0", "cuda:1"等)')
    parser.add_argument('--result_dir', type=str, default='../results',
                        help='结果保存目录')
    
    args = parser.parse_args()
    
    # 网格和模型参数
    MESH_SIZE = (18, 34, 35)  # (H, W, D) Resolution of the grid
    BATCH_SIZE = args.batch_size
    NUM_EPOCHS = args.num_epochs
    FINETUNE_EPOCHS = args.finetune_epochs
    LEARNING_RATE = args.learning_rate
    FINETUNE_LR = args.finetune_lr

    # 设备
    if args.device:
        try:
            device = torch.device(args.device)
            # 检查设备是否可用
            if args.device.startswith('cuda') and not torch.cuda.is_available():
                print(f"警告: CUDA不可用，使用CPU")
                device = torch.device('cpu')
            else:
                print(f"使用设备: {device}")
        except Exception as e:
            print(f"设备参数错误: {e}，使用默认设备")
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")

    # 初始化模型
    model = SL_UNet3D(
        n_channels=4,  # 4通道输入
        n_classes=1,   # 1通道输出
        trilinear=True  # 使用三线性上采样
    ).to(device)

    # 初始化优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 添加学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.85)

    # 根据模式决定是否执行训练
    if args.mode in ['train', 'both']:
        print("开始训练模型...")
        
        # 准备数据集 (使用datachange.py生成的数据)
        # 使用混合数据集中的训练数据
        data_path = os.path.join(args.data_dir, "labeled_data.npy")
        labels_path = os.path.join(args.data_dir, "labels.npy")
        coordinates_path = os.path.join(args.data_dir, "coordinates.npy")
        
        if os.path.exists(data_path):
            dataset = HeatSourceLayoutDataset(data_path, labels_path, coordinates_path, mesh_size=(18, 34, 35))
            dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
            print(f"Loaded training data from {args.data_dir}")
            print(f"Dataset size: {len(dataset)}")
            print(f"Data shape: {dataset[0]['source_layout'].shape}")  # 应该是 (4, 18, 34, 35)
        else:
            print(f"Warning: Could not find training data at {data_path}, using random data for demonstration")
            # 为演示目的，我们使用一个简单的随机数据集
            class RandomDataset3D(Dataset):
                def __init__(self, size=100, mesh_size=(18,34,35)):
                    self.size = size
                    self.mesh_size = mesh_size
                def __len__(self): return self.size
                def __getitem__(self, idx):
                    # 创建4通道数据
                    layout = torch.rand(4, *self.mesh_size) * 10000
                    label = torch.rand(1) * 100  # 随机温度标签
                    return {'source_layout': layout, 'label': label}
            
            dataset = RandomDataset3D(size=100, mesh_size=MESH_SIZE)
            dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

        # --- 训练循环 ---
        model.train()
        for epoch in range(NUM_EPOCHS):
            epoch_loss = 0.0
            for batch_idx, batch in enumerate(dataloader):
                source_layout = batch['source_layout'].to(device)  # [B, 4, H, W, D]
                
                # 如果有标签数据，也获取标签用于评估
                labels = batch.get('label', None)
                if labels is not None:
                    labels = labels.to(device)  # [B]
                
                # 预测完整温度场
                temp_pred = model(source_layout)  # [B, 1, H, W, D]

                # 计算监督损失
                supervised_loss = torch.tensor(0.0, device=device)
                coords_batch = batch.get('coordinates', None)
                if labels is not None and coords_batch is not None:
                    coords_batch = coords_batch.to(device)
                    
                    # 计算监督损失
                    supervised_loss = compute_supervised_loss(
                        model_output=temp_pred,
                        query_points=coords_batch,
                        true_temperatures=labels.unsqueeze(1),  # 确保维度正确 [B, 1]
                    )
                
                # 总损失就是监督损失
                combined_loss = supervised_loss

                # 反向传播
                optimizer.zero_grad()
                combined_loss.backward()
                optimizer.step()

                epoch_loss += combined_loss.item()
                
                # 每隔一定批次打印一次进度
                if (batch_idx + 1) % 50 == 0:
                    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Batch [{batch_idx+1}/{len(dataloader)}], "
                          f"Loss: {combined_loss.item():.6f}")

            # 更新学习率
            scheduler.step()
            
            avg_loss = epoch_loss / len(dataloader)
            print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Average Loss: {avg_loss:.6f}, Supervised Loss: {supervised_loss.item():.6f}")

        print("Training finished!")
        
        # 保存模型
        torch.save(model.state_dict(), args.model_path)
        print(f"Model saved to {args.model_path}")
    
    elif args.mode == 'finetune':
        # 微调模式：加载预训练模型并在新数据上继续训练
        print(f"微调模式：加载预训练模型 {args.model_path}")
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print("预训练模型加载成功")
        
        # 准备微调数据集
        contaminated_data_path = os.path.join(args.contaminated_data_dir, "labeled_data.npy")
        contaminated_labels_path = os.path.join(args.contaminated_data_dir, "labels.npy")
        contaminated_coordinates_path = os.path.join(args.contaminated_data_dir, "coordinates.npy")
        
        if os.path.exists(contaminated_data_path):
            contaminated_dataset = HeatSourceLayoutDataset(
                contaminated_data_path, 
                contaminated_labels_path, 
                contaminated_coordinates_path, 
                mesh_size=(18, 34, 35)
            )
            contaminated_dataloader = DataLoader(contaminated_dataset, batch_size=BATCH_SIZE, shuffle=True)
            print(f"Loaded contaminated data from {args.contaminated_data_dir}")
            print(f"Contaminated dataset size: {len(contaminated_dataset)}")
        else:
            print(f"Warning: Could not find contaminated data at {contaminated_data_path}")
            exit(1)
        
        # 使用较低的学习率进行微调
        finetune_optimizer = torch.optim.Adam(model.parameters(), lr=FINETUNE_LR)
        finetune_scheduler = torch.optim.lr_scheduler.StepLR(finetune_optimizer, step_size=5, gamma=0.85)
        
        print(f"开始微调模型，使用 {FINETUNE_EPOCHS} 轮训练...")
        
        # 微调训练循环
        model.train()
        for epoch in range(FINETUNE_EPOCHS):
            epoch_loss = 0.0
            for batch_idx, batch in enumerate(contaminated_dataloader):
                source_layout = batch['source_layout'].to(device)  # [B, 4, H, W, D]
                
                # 如果有标签数据，也获取标签用于评估
                labels = batch.get('label', None)
                if labels is not None:
                    labels = labels.to(device)  # [B]
                
                # 预测完整温度场
                temp_pred = model(source_layout)  # [B, 1, H, W, D]

                # 计算监督损失
                supervised_loss = torch.tensor(0.0, device=device)
                coords_batch = batch.get('coordinates', None)
                if labels is not None and coords_batch is not None:
                    coords_batch = coords_batch.to(device)
                    
                    # 计算监督损失
                    supervised_loss = compute_supervised_loss(
                        model_output=temp_pred,
                        query_points=coords_batch,
                        true_temperatures=labels.unsqueeze(1),  # 确保维度正确 [B, 1]
                    )
                
                # 总损失就是监督损失
                combined_loss = supervised_loss

                # 反向传播
                finetune_optimizer.zero_grad()
                combined_loss.backward()
                finetune_optimizer.step()

                epoch_loss += combined_loss.item()
                
                # 每隔一定批次打印一次进度
                if (batch_idx + 1) % 20 == 0:  # 减少打印频率
                    print(f"Finetune Epoch [{epoch+1}/{FINETUNE_EPOCHS}], Batch [{batch_idx+1}/{len(contaminated_dataloader)}], "
                          f"Loss: {combined_loss.item():.6f}")

            # 更新学习率
            finetune_scheduler.step()
            
            avg_loss = epoch_loss / len(contaminated_dataloader)
            print(f"Finetune Epoch [{epoch+1}/{FINETUNE_EPOCHS}], Average Loss: {avg_loss:.6f}")

        print("微调完成！")
        
        # 保存微调后的模型
        finetuned_model_path = args.model_path.replace('.pth', '_finetuned.pth')
        torch.save(model.state_dict(), finetuned_model_path)
        print(f"微调后模型保存到 {finetuned_model_path}")
        
    else:
        # 如果只评估，需要加载训练好的模型
        print(f"仅评估模式，加载模型: {args.model_path}")
        # 加载模型状态字典
        state_dict = torch.load(args.model_path, map_location=device)
        
        # 检查是否是DataParallel保存的模型（包含module.前缀）
        if any(key.startswith('module.') for key in state_dict.keys()):
            # 移除module.前缀
            new_state_dict = {}
            for key, value in state_dict.items():
                if key.startswith('module.'):
                    new_key = key[7:]  # 移除'module.'前缀
                    new_state_dict[new_key] = value
                else:
                    new_state_dict[key] = value
            state_dict = new_state_dict
        
        model.load_state_dict(state_dict)
        print("模型加载成功")

    if args.mode in ['eval', 'both']:
        print("\nEvaluating model...")
        
        # 使用测试数据集进行评估
        test_data_path = os.path.join(args.test_data_dir, "labeled_data.npy")
        test_labels_path = os.path.join(args.test_data_dir, "labels.npy")
        test_coordinates_path = os.path.join(args.test_data_dir, "coordinates.npy")
        
        if os.path.exists(test_data_path):
            # 测试数据集
            test_dataset = HeatSourceLayoutDataset(test_data_path, test_labels_path, test_coordinates_path, mesh_size=(18, 34, 35))
            test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
            print(f"Loaded test data from {args.test_data_dir}")
            print(f"Test dataset size: {len(test_dataset)}")
            
            model.eval()
            all_predictions = []
            all_targets = []
            
            with torch.no_grad():
                for batch in test_dataloader:
                    source_layout = batch['source_layout'].to(device)  # [B, 4, H, W, D]
                    
                    # 检查是否包含标签信息
                    if 'label' in batch:
                        labels = batch['label']  # 不移到GPU，因为计算指标时需要原始值
                    else:
                        continue  # 如果没有标签，跳过这个批次
                        
                    # 预测完整温度场
                    temp_pred = model(source_layout)  # [B, 1, H, W, D]
                    
                    # 检查是否可以获取坐标信息
                    if 'coordinates' in batch:
                        batch_size = source_layout.shape[0]
                        
                        # 提取坐标（如果可用）
                        for i in range(batch_size):
                            # 获取当前样本的坐标（注意坐标应该是归一化的）
                            coords = batch['coordinates'][i]  # (x, y, z) 归一化坐标
                            
                            # 使用可微分插值提取温度值
                            query_point = coords.unsqueeze(0)  # [1, 3]
                            
                            # 从预测的温度场中提取查询点的温度
                            pred_temp_scaled = extract_point_prediction(temp_pred[i:i+1], query_point, device)  # [1, 1]
                            
                            # 将预测温度还原到原始尺度（乘以100）
                            pred_temp_original = pred_temp_scaled.cpu().item() * 100.0
                            
                            # 将标签温度还原到原始尺度（乘以100）
                            true_temp_original = labels[i].item() * 100.0
                            
                            all_predictions.append(pred_temp_original)
                            all_targets.append(true_temp_original)
                    else:
                        # 如果没有坐标信息，暂时沿用原来的方法，但会打印警告
                        print("警告：没有坐标信息，使用中心点温度进行评估（这不是最优方法）")
                        batch_predictions = temp_pred[:, 0, temp_pred.shape[2]//2, temp_pred.shape[3]//2, temp_pred.shape[4]//2].cpu().numpy()
                        
                        # 将预测温度还原到原始尺度
                        batch_predictions_original = batch_predictions * 100.0
                        
                        # 将标签温度还原到原始尺度
                        labels_original = labels.numpy() * 100.0
                        
                        # 收集预测值和真实值
                        all_predictions.extend(batch_predictions_original)
                        all_targets.extend(labels_original.numpy() if hasattr(labels_original, 'numpy') else labels_original)
            
            if all_predictions:  # 确保有数据才计算指标
                # 计算评估指标
                metrics = calculate_metrics(all_predictions, all_targets)
                print(f"MSE: {metrics['MSE']:.6f}")
                print(f"MAE: {metrics['MAE']:.6f}")
                print(f"RMSE: {metrics['RMSE']:.6f}")
                
                # 进行可视化
                visualization_save_path = os.path.join(args.result_dir, 'sl_unet_temperature_field_visualization.png')
                visualize_temperature_field_and_comparison(model, test_dataloader, test_dataset, device, 
                                                         save_path=visualization_save_path)
            else:
                print("没有有效的预测数据用于评估")
        else:
            print(f"Warning: Could not find test data at {test_data_path}")
    
    # 如果是训练或微调模式，保存模型
    if args.mode in ['train', 'both', 'finetune']:
        if args.mode == 'finetune':
            # 微调模式下已经保存过了
            pass
        else:
            torch.save(model.state_dict(), args.model_path)
