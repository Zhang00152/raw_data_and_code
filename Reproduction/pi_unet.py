# 将"""
# 根据论文 "Physics-informed convolutional neural networks for temperature field prediction 
# of heat source layout without labeled data" 实现的 PyTorch 代码。

# 核心功能:
# 1. 物理信息损失函数 (基于热传导方程和有限差分)
# 2. 硬边界条件处理 (Dirichlet & Neumann)
# 3. 3D版本 UNet 架构
# 4. 像素级在线难例挖掘 (P-OHEM)

# 使用说明:
# 1. 您需要提供一个 `HeatSourceLayoutDataset` 类来加载您的热源布局数据。
#    - 数据应为 3D 张量 (或可转换为 3D 张量)，形状为 `[H, W, D]` 或 `[1, H, W, D]`。
#    - 论文中的输入是热源强度分布 φ(x, y, z)。
# 2. 在 `__main__` 部分或您的训练脚本中，根据您的物理问题设置以下关键参数:
#    - `domain_size`: 计算域的物理尺寸 (例如 [0.1, 0.1, 0.1] 米)。
#    - `thermal_conductivity` (λ): 材料的热导率。
#    - `dirichlet_bc_value` (T0): Dirichlet 边界（恒温边界）的温度值。
#    - `dirichlet_bc_location`: 指定哪个边界是 Dirichlet 边界 (例如 'left', 'bottom', 'front' 等)。
#    - `mesh_size`: 网格分辨率 (H, W, D)，这决定了输入/输出图像的大小。
# 3. 调整 `PI_UNet` 的超参数 (如 `eta1`, `eta2`) 以适应您的任务。
# 4. 由于是无标签训练，您不需要提供真实的温度场。但为了验证，您可能需要一个数值求解器（如FDM）来生成真值用于评估。

# 作者: 根据论文实现
# 日期: 2026-01-20
# """

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math
import os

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
        # 使用全部4个通道，无需额外处理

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
# 2. 3D PI-UNet 模型架构 (针对3D输入)
# ========================
class DoubleConv3D(nn.Module):
    """(convolution => [GN] => GELU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            # 使用反射填充 (reflect padding) 以匹配论文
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
            nn.AvgPool3d(2), # 论文中使用平均池化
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


class PI_UNet3D(nn.Module):
    """
    3D Physics-Informed UNet for Heat Source Layout Temperature Field Prediction.
    This is the main model architecture based on the paper adapted for 3D inputs.
    """
    def __init__(self, n_channels=4, n_classes=1, trilinear=True, input_height=18, input_width=34, input_depth=35):
        super(PI_UNet3D, self).__init__()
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
# 3. 3D 物理信息损失函数与边界处理
# ========================
def apply_hard_boundary_conditions_3d(temp_field, dirichlet_mask, neumann_mask, dirichlet_value):
    """
    对预测的3D温度场应用硬边界条件。
    
    Args:
        temp_field (Tensor): 预测的温度场, shape [B, 1, H, W, D].
        dirichlet_mask (Tensor): Dirichlet 边界掩码, shape [1, 1, H, W, D]. 值为1的位置是Dirichlet边界。
        neumann_mask (Tensor): Neumann 边界掩码, shape [1, 1, H, W, D]. 值为1的位置是Neumann边界。
        dirichlet_value (float): Dirichlet 边界温度值 T0.
    
    Returns:
        temp_field_bc (Tensor): 应用了硬边界的温度场。
    """
    # 1. 处理 Dirichlet 边界: 直接用 T0 替换
    temp_field_bc = temp_field.clone()
    temp_field_bc[dirichlet_mask.expand_as(temp_field)] = dirichlet_value
    
    # 2. 处理 Neumann 边界: 通过反射填充来隐式满足 dT/dn = 0
    # 这里我们返回一个更大的张量，以便在计算损失时使用中心差分
    # 我们将在损失函数内部处理这个填充
    return temp_field_bc


def compute_physics_informed_loss_3d(model_output, input_channels, 
                                     dirichlet_mask, neumann_mask, interior_mask,
                                     domain_size, dirichlet_value, eta1=0.0, eta2=10.0):
    """
    计算3D物理信息损失函数，适用于静态传热问题。
    现在正确使用输入数据的所有通道：稀疏温度场、比热容、热导率、密度
    使用软边界条件，不直接修改模型输出
    
    Args:
        model_output (Tensor): 模型预测的温度场, shape [B, 1, H, W, D].
        input_channels (Tensor): 输入的4通道数据 [B, 4, H, W, D] 
                                 通道0: 稀疏温度场, 通道1: 比热容, 通道2: 热导率, 通道3: 密度
        dirichlet_mask, neumann_mask, interior_mask (Tensor): 各种边界和内部区域的掩码。
        domain_size (list): [Lx, Ly, Lz] 计算域的物理尺寸。
        dirichlet_value (float): T0, Dirichlet 边界温度。
        eta1, eta2 (float): P-OHEM 的超参数。
    
    Returns:
        loss (Tensor): 标量损失值。
    """
    device = model_output.device
    B, _, H, W, D = model_output.shape
    Lx, Ly, Lz = domain_size
    dx = Lx / (W - 1)  # x方向网格间距
    dy = Ly / (H - 1)  # y方向网格间距
    dz = Lz / (D - 1)  # z方向网格间距

    # 提取输入的各个物理量通道
    sparse_temp_field = input_channels[:, 0:1, :, :, :]  # 稀疏温度场
    specific_heat = input_channels[:, 1:2, :, :, :]       # 比热容
    thermal_cond = input_channels[:, 2:3, :, :, :]        # 热导率
    density = input_channels[:, 3:4, :, :, :]             # 密度

    # 保留原始预测，不直接修改模型输出
    temp_field = model_output

    # Step 1: 计算内部区域的物理损失（热传导方程约束）
    # 为温度场创建填充后的版本 (用于中心差分)
    temp_padded = F.pad(temp_field, pad=(1, 1, 1, 1, 1, 1), mode='replicate') # [B, 1, H+2, W+2, D+2]

    # Step 2: 从填充后的场中提取邻居点
    T_front = temp_padded[:, :, :-2, 1:-1, 1:-1]    # (i, j, k-1) - 前邻居
    T_back = temp_padded[:, :, 2:, 1:-1, 1:-1]      # (i, j, k+1) - 后邻居
    T_top = temp_padded[:, :, 1:-1, :-2, 1:-1]      # (i-1, j, k) - 上邻居
    T_bottom = temp_padded[:, :, 1:-1, 2:, 1:-1]    # (i+1, j, k) - 下邻居
    T_left = temp_padded[:, :, 1:-1, 1:-1, :-2]     # (i, j-1, k) - 左邻居
    T_right = temp_padded[:, :, 1:-1, 1:-1, 2:]     # (i, j, k+1) - 右邻居

    # 获取热导率在各方向上的值
    k_field = input_channels[:, 2:3, :, :, :]  # [B, 1, H, W, D] 热导率场
    k_padded = F.pad(k_field, pad=(1, 1, 1, 1, 1, 1), mode='replicate')  # [B, 1, H+2, W+2, D+2]

    # 获取在半网格点处的热导率值（通过相邻节点的平均值）
    k_x_pos = (k_field + k_padded[:, :, 1:-1, 2:, 1:-1]) / 2  # 在(i, j+1/2, k)处的平均热导率 (x方向正侧)
    k_x_neg = (k_padded[:, :, 1:-1, :-2, 1:-1] + k_field) / 2  # 在(i, j-1/2, k)处的平均热导率 (x方向负侧)
    
    k_y_pos = (k_field + k_padded[:, :, 2:, 1:-1, 1:-1]) / 2  # 在(i+1/2, j, k)处的平均热导率 (y方向正侧)
    k_y_neg = (k_padded[:, :, :-2, 1:-1, 1:-1] + k_field) / 2  # 在(i-1/2, j, k)处的平均热导率 (y方向负侧)
    
    k_z_pos = (k_field + k_padded[:, :, 1:-1, 1:-1, 2:]) / 2  # 在(i, j, k+1/2)处的平均热导率 (z方向正侧)
    k_z_neg = (k_padded[:, :, 1:-1, 1:-1, :-2] + k_field) / 2  # 在(i, j, k-1/2)处的平均热导率 (z方向负侧)

    # 计算温度梯度的有限差分
    dT_dx_pos = (T_right - temp_field) / dx  # 在位置(i+1/2, j, k)的x方向梯度
    dT_dx_neg = (temp_field - T_left) / dx   # 在位置(i-1/2, j, k)的x方向梯度
    
    dT_dy_pos = (T_bottom - temp_field) / dy  # 在位置(i, j+1/2, k)的y方向梯度
    dT_dy_neg = (temp_field - T_top) / dy     # 在位置(i, j-1/2, k)的y方向梯度
    
    dT_dz_pos = (T_back - temp_field) / dz    # 在位置(i, j, k+1/2)的z方向梯度
    dT_dz_neg = (temp_field - T_front) / dz   # 在位置(i, j, k-1/2)的z方向梯度

    # 计算带空间变化热导率的热通量
    flux_x_pos = k_x_pos * dT_dx_pos  # 在(i+1/2, j, k)处的x方向热通量
    flux_x_neg = k_x_neg * dT_dx_neg  # 在(i-1/2, j, k)处的x方向热通量
    
    flux_y_pos = k_y_pos * dT_dy_pos  # 在(i, j+1/2, k)处的y方向热通量
    flux_y_neg = k_y_neg * dT_dy_neg  # 在(i, j-1/2, k)处的y方向热通量
    
    flux_z_pos = k_z_pos * dT_dz_pos  # 在(i, j, k+1/2)处的z方向热通量
    flux_z_neg = k_z_neg * dT_dz_neg  # 在(i, j, k-1/2)处的z方向热通量

    # 计算热通量的散度（使用k随位置变化的形式）
    flux_divergence = (
        (flux_x_neg - flux_x_pos) / dx +  # x方向的热通量散度
        (flux_y_neg - flux_y_pos) / dy +  # y方向的热通量散度
        (flux_z_neg - flux_z_pos) / dz    # z方向的热通量散度
    )

    # 稳态无内热源情况下，热通量散度应为0
    physics_residual = torch.abs(flux_divergence) # [B, 1, H, W, D]

    # Step 3: 计算Dirichlet边界条件损失（软边界条件）
    dirichlet_residual = torch.abs(temp_field[dirichlet_mask.expand_as(temp_field)] - dirichlet_value)
    
    # Step 4: 计算内部和Neumann边界区域的物理损失
    valid_mask = (interior_mask | neumann_mask).expand_as(physics_residual) # 合并内部和Neumann区域
    physics_errors = physics_residual[valid_mask]
    
    # Step 5: P-OHEM - 为每个物理约束误差像素计算权重
    if physics_errors.numel() > 0:
        min_err = physics_errors.min()
        max_err = physics_errors.max()
        # 避免除零错误
        if max_err > min_err:
            normalized_errors = (physics_errors - min_err) / (max_err - min_err)
        else:
            normalized_errors = torch.zeros_like(physics_errors)
        physics_weights = eta1 + eta2 * normalized_errors
        physics_loss = (physics_weights * physics_errors).mean()
    else:
        physics_loss = physics_residual.mean() # 安全回退

    # Step 6: 计算Dirichlet边界条件损失
    if dirichlet_residual.numel() > 0:
        dirichlet_loss = dirichlet_residual.mean()
    else:
        dirichlet_loss = torch.tensor(0.0, device=device)

    # 组合物理损失和边界条件损失
    total_loss = physics_loss + dirichlet_loss

    return total_loss


def compute_supervised_loss(model_output, query_points, true_temperatures, coordinates):
    """
    计算监督学习损失，针对查询点的温度预测。使用可微分的三线性插值。
    
    Args:
        model_output (Tensor): 模型预测的完整温度场, shape [B, 1, H, W, D]
        query_points (Tensor): 查询点的归一化坐标, shape [B, 3] (x, y, z)
        true_temperatures (Tensor): 真实温度值, shape [B, 1]
        coordinates (Tensor): 所有样本的坐标信息, shape [B, 3]
        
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
# 4. 3D 边界掩码生成器 (需根据您的问题配置)
# ========================
def create_boundary_masks_3d(mesh_size, dirichlet_bc_location='left', dirichlet_length_ratio=0.1):
    """
    根据指定的边界条件生成3D掩码。
    
    Args:
        mesh_size (tuple): (H, W, D) 网格分辨率。
        dirichlet_bc_location (str): 'left', 'right', 'top', 'bottom', 'front', 'back' or 'custom'.
        dirichlet_length_ratio (float): Dirichlet 边界的长度占总边长的比例。
    
    Returns:
        masks (dict): 包含 'dirichlet', 'neumann', 'interior' 掩码的字典。
    """
    H, W, D = mesh_size
    dirichlet_mask = torch.zeros(1, 1, H, W, D, dtype=torch.bool)
    neumann_mask = torch.zeros(1, 1, H, W, D, dtype=torch.bool)

    if dirichlet_bc_location == 'left':  # y方向的左侧
        # 左边界 (y=0)
        dirichlet_height = int(H * dirichlet_length_ratio)
        start_h = (H - dirichlet_height) // 2
        end_h = start_h + dirichlet_height
        dirichlet_mask[:, :, start_h:end_h, 0, :] = True
        # 其余边界为 Neumann
        neumann_mask[:, :, :, -1, :] = True  # 右边界
        neumann_mask[:, :, 0, :, :] = True   # 上边界
        neumann_mask[:, :, -1, :, :] = True  # 下边界
        neumann_mask[:, :, :, 0, :] = True   # 左边界 (除了Dirichlet部分)
        neumann_mask[:, :, :, :, 0] = True   # 前边界
        neumann_mask[:, :, :, :, -1] = True  # 后边界
        neumann_mask[dirichlet_mask] = False # 确保Dirichlet区域不是Neumann

    elif dirichlet_bc_location == 'front':  # z方向的前面
        # 前边界 (z=0)
        dirichlet_area = int(H * W * dirichlet_length_ratio)
        dirichlet_h = int(np.sqrt(dirichlet_area))
        dirichlet_w = dirichlet_area // dirichlet_h
        start_h = (H - dirichlet_h) // 2
        end_h = start_h + dirichlet_h
        start_w = (W - dirichlet_w) // 2
        end_w = start_w + dirichlet_w
        dirichlet_mask[:, :, start_h:end_h, start_w:end_w, 0] = True
        # 其余边界为 Neumann
        neumann_mask[:, :, :, :, -1] = True  # 后边界
        neumann_mask[:, :, 0, :, :] = True   # 上边界
        neumann_mask[:, :, -1, :, :] = True  # 下边界
        neumann_mask[:, :, :, 0, :] = True   # 左边界
        neumann_mask[:, :, :, -1, :] = True   # 右边界
        neumann_mask[:, :, :, :, 0] = True   # 前边界 (除了Dirichlet部分)
        neumann_mask[dirichlet_mask] = False # 确保Dirichlet区域不是Neumann

    # TODO: 可以根据需要添加更多边界条件配置 ('right', 'top', 'bottom', 'back', 'custom')

    # 内部区域是既非Dirichlet也非Neumann的区域
    boundary_mask = dirichlet_mask | neumann_mask
    interior_mask = ~boundary_mask

    return {
        'dirichlet': dirichlet_mask,
        'neumann': neumann_mask,
        'interior': interior_mask
    }


# ========================
# 5. 评估指标计算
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
    import matplotlib.pyplot as plt
    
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


def plot_predictions_vs_targets(targets, predictions, save_path='../results/predictions_vs_targets_scatter.png'):
    """
    绘制预测值与真实值的对比图
    
    Args:
        targets: 真实值数组
        predictions: 预测值数组
        save_path: 图像保存路径
    """
    import matplotlib.pyplot as plt
    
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


# ========================
# 6. 训练循环示例
# ========================
if __name__ == "__main__":
    import argparse
    
    # --- 解析命令行参数 ---
    parser = argparse.ArgumentParser(description='PI-UNet 3D 模型训练和评估')
    parser.add_argument('--mode', type=str, choices=['train', 'eval', 'both', 'finetune'], default='both',
                        help='运行模式: train(仅训练), eval(仅评估), both(训练+评估), finetune(微调)')
    parser.add_argument('--model_path', type=str, default='../../pi_unet_3d_model_finetuned.pth',
                        help='模型保存/加载路径')
    parser.add_argument('--data_dir', type=str, default='../mixed_data_new/train_data',
                        help='训练数据目录')
    parser.add_argument('--test_data_dir', type=str, default='../mixed_data_new/organ_labeled_data_liver',
                        help='测试数据目录')
    parser.add_argument('--contaminated_data_dir', type=str, default='../mixed_data_new/contaminated_data',
                        help='用于微调的数据目录')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='批处理大小')
    parser.add_argument('--num_epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--finetune_epochs', type=int, default=30,
                        help='微调轮数')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='学习率')
    parser.add_argument('--finetune_lr', type=float, default=0.0001,  # 更低的学习率用于微调
                        help='微调时的学习率')
    parser.add_argument('--device', type=str, default=None,
                        help='指定设备 ("cpu", "cuda", "cuda:0", "cuda:1"等)')
    parser.add_argument('--result_dir', type=str, default='../results',
                        help='结果保存目录')
    
    args = parser.parse_args()
    
    # --- 用户需要在此处配置您的具体问题参数 ---
    # 物理参数
    DOMAIN_SIZE = [0.1, 0.1, 0.1]  # [Lx, Ly, Lz] in meters, e.g., a 0.1m x 0.1m x 0.1m cube
    THERMAL_CONDUCTIVITY = 1.0  # λ in W/(m·K)
    DIRICHLET_BC_VALUE = 298.0  # T0 in Kelvin (or Celsius, as it's a difference)
    DIRICHLET_BC_LOCATION = 'front'  # 'left', 'front', etc.
    DIRICHLET_LENGTH_RATIO = 0.1  # Length of the Dirichlet BC / total boundary length

    # 网格和模型参数
    MESH_SIZE = (18, 34, 35)  # (H, W, D) Resolution of the grid (using full 3D data)
    BATCH_SIZE = args.batch_size
    NUM_EPOCHS = args.num_epochs
    FINETUNE_EPOCHS = args.finetune_epochs
    LEARNING_RATE = args.learning_rate
    FINETUNE_LR = args.finetune_lr
    ETA1, ETA2 = 0.0, 10.0  # P-OHEM hyperparameters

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

    # --- 初始化 ---
    # 1. 创建边界掩码
    masks = create_boundary_masks_3d(
        mesh_size=MESH_SIZE,
        dirichlet_bc_location=DIRICHLET_BC_LOCATION,
        dirichlet_length_ratio=DIRICHLET_LENGTH_RATIO
    )
    dirichlet_mask = masks['dirichlet'].to(device)
    neumann_mask = masks['neumann'].to(device)
    interior_mask = masks['interior'].to(device)

    # 2. 初始化3D模型 - 确保使用4个输入通道
    model = PI_UNet3D(n_channels=4, n_classes=1, trilinear=True, 
                      input_height=MESH_SIZE[0], input_width=MESH_SIZE[1], input_depth=MESH_SIZE[2]).to(device)

    # 3. 初始化优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 可选: 添加学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.85)

    # 4. 准备数据集 (使用datachange.py生成的数据)
    # 使用混合数据集中的训练数据
    data_path = os.path.join(args.data_dir, "labeled_data.npy")
    labels_path = os.path.join(args.data_dir, "labels.npy")
    coordinates_path = os.path.join(args.data_dir, "coordinates.npy")
    
    if os.path.exists(data_path):
        dataset = HeatSourceLayoutDataset(data_path, labels_path, coordinates_path, mesh_size=(18, 34, 35))
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        print(f"Loaded training data from {args.data_dir}")
        print(f"Dataset size: {len(dataset)}")
        print(f"Data shape: {dataset[0]['source_layout'].shape}")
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

    # 根据模式决定是否执行训练
    if args.mode in ['train', 'both']:
        print("开始训练模型...")
        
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

                # 计算3D物理信息损失 - 使用完整的4通道输入
                physics_loss = compute_physics_informed_loss_3d(
                    model_output=temp_pred,
                    input_channels=source_layout,  # 使用完整的4通道输入
                    dirichlet_mask=dirichlet_mask,
                    neumann_mask=neumann_mask,
                    interior_mask=interior_mask,
                    domain_size=DOMAIN_SIZE,
                    dirichlet_value=DIRICHLET_BC_VALUE,
                    eta1=ETA1,
                    eta2=ETA2
                )
                
                # 如果有标签和坐标数据，计算监督损失
                supervised_loss = torch.tensor(0.0, device=device)
                coords_batch = batch.get('coordinates', None)
                if labels is not None and coords_batch is not None:
                    coords_batch = coords_batch.to(device)
                    
                    # 计算监督损失
                    supervised_loss = compute_supervised_loss(
                        model_output=temp_pred,
                        query_points=coords_batch,
                        true_temperatures=labels.unsqueeze(1),  # 确保维度正确 [B, 1]
                        coordinates=coords_batch
                    )
                
                # 调整物理损失和监督损失的权重，增加监督损失的权重
                combined_loss = 0.00001 * physics_loss + supervised_loss

                # 反向传播
                optimizer.zero_grad()
                combined_loss.backward()
                optimizer.step()

                epoch_loss += combined_loss.item()

            # 更新学习率
            scheduler.step()
            
            avg_loss = epoch_loss / len(dataloader)
            print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Average Loss: {avg_loss:.6f}, Physics Loss: {physics_loss.item():.6f}, Supervised Loss: {supervised_loss.item():.6f}")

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

                # 计算3D物理信息损失 - 使用完整的4通道输入
                physics_loss = compute_physics_informed_loss_3d(
                    model_output=temp_pred,
                    input_channels=source_layout,  # 使用完整的4通道输入
                    dirichlet_mask=dirichlet_mask,
                    neumann_mask=neumann_mask,
                    interior_mask=interior_mask,
                    domain_size=DOMAIN_SIZE,
                    dirichlet_value=DIRICHLET_BC_VALUE,
                    eta1=ETA1,
                    eta2=ETA2
                )
                
                # 如果有标签和坐标数据，计算监督损失
                supervised_loss = torch.tensor(0.0, device=device)
                coords_batch = batch.get('coordinates', None)
                if labels is not None and coords_batch is not None:
                    coords_batch = coords_batch.to(device)
                    
                    # 计算监督损失
                    supervised_loss = compute_supervised_loss(
                        model_output=temp_pred,
                        query_points=coords_batch,
                        true_temperatures=labels.unsqueeze(1),  # 确保维度正确 [B, 1]
                        coordinates=coords_batch
                    )
                
                # 调整物理损失和监督损失的权重，增加监督损失的权重############################################################################
                combined_loss = 0.00001 * physics_loss + supervised_loss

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
            print(f"Finetune Epoch [{epoch+1}/{FINETUNE_EPOCHS}], Average Loss: {avg_loss:.6f}, Physics Loss: {physics_loss.item():.6f}, Supervised Loss: {supervised_loss.item():.6f}")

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
        test_data_path = os.path.join(args.test_data_dir, "labeled_data.npy")  # 根据实际文件名调整
        test_labels_path = os.path.join(args.test_data_dir, "labels.npy")     # 根据实际文件名调整
        test_coordinates_path = os.path.join(args.test_data_dir, "coordinates.npy")  # 根据实际文件名调整
        
        if os.path.exists(test_data_path):
            # 注意：这里需要确保测试数据集也能加载坐标信息
            test_dataset = HeatSourceLayoutDataset(test_data_path, test_labels_path, test_coordinates_path, mesh_size=(18, 34, 35))
            test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
            print(f"Loaded test data from {args.test_data_dir}")
            print(f"Test dataset size: {len(test_dataset)}")
            
            model.eval()
            all_predictions = []
            all_targets = []
            
            with torch.no_grad():
                for batch in test_dataloader:
                    source_layout = batch['source_layout'].to(device)
                    
                    # 检查是否包含坐标信息
                    if 'label' in batch:
                        labels = batch['label']  # 不移到GPU，因为计算指标时需要原始值
                    else:
                        continue  # 如果没有标签，跳过这个批次
                        
                    # 预测完整温度场
                    temp_pred = model(source_layout)  # [B, 1, H, W, D]
                    
                    # 检查是否可以获取坐标信息
                    # 注意：这里的实现依赖于HeatSourceLayoutDataset是否能提供坐标
                    # 如果当前的数据集类不支持坐标，我们需要扩展它
                    
                    # 根据数据结构，我们可能需要重新创建一个支持坐标的测试数据集类
                    if hasattr(test_dataset, 'coordinates') and test_dataset.coordinates is not None:
                        # 如果数据集有坐标信息，我们可以按索引顺序匹配
                        batch_size = source_layout.shape[0]
                        
                        # 提取坐标（如果可用）
                        for i in range(batch_size):
                            # 获取当前样本的坐标（注意坐标应该是归一化的）
                            if 'coordinates' in batch:
                                coords = batch['coordinates'][i]  # (x, y, z) 归一化坐标
                                
                                # 将归一化坐标转换为实际索引
                                h_idx = int(coords[1] * (temp_pred.shape[2] - 1))  # y对应height
                                w_idx = int(coords[0] * (temp_pred.shape[3] - 1))  # x对应width
                                d_idx = int(coords[2] * (temp_pred.shape[4] - 1))  # z对应depth
                                
                                # 确保索引在范围内
                                h_idx = min(h_idx, temp_pred.shape[2] - 1)
                                w_idx = min(w_idx, temp_pred.shape[3] - 1)
                                d_idx = min(d_idx, temp_pred.shape[4] - 1)
                                
                                # 提取对应坐标的预测温度
                                pred_temp_scaled = temp_pred[i, 0, h_idx, w_idx, d_idx].cpu().item()
                                
                                # 将预测温度还原到原始尺度（乘以100）
                                pred_temp_original = pred_temp_scaled * 100.0
                                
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
                visualization_save_path = os.path.join(args.result_dir, 'temperature_field_visualization.png')
                # 需要将还原后的数据传递给可视化函数
                # 但我们需要修改可视化函数以接受原始尺度的数据
                visualize_temperature_field_and_comparison(model, test_dataloader, test_dataset, device, 
                                                         save_path=visualization_save_path)
            else:
                print("没有有效的预测数据用于评估")
        else:
            print(f"Warning: Could not find test data at {test_data_path}")
    
    # 保存模型
    torch.save(model.state_dict(), args.model_path)