"""
基于Transformer的温度场预测模型

根据您的要求，此代码:
1.  使用Transformer架构替代U-Net进行温度场预测
2.  采用监督学习方式进行训练
3.  接收4通道物理属性输入（稀疏温度场、密度、比热容、热导率）
4.  设计简洁，便于与U-Net模型进行性能对比

模型结构说明:
-   **Patch Embedding**: 将3D体积数据划分为多个patch并嵌入到高维空间
-   **Transformer Encoder**: 多层Transformer编码器处理patch序列
-   **Positional Encoding**: 为patch添加位置信息
-   **MLP Head**: 用于最终预测的多层感知机

使用说明:
1.  **数据集**: 加载由datachange.py生成的4通道数据 (稀疏温度场, 比热容, 热导率, 密度)
2.  **网格大小**: `GRID_SIZE` 必须能适配网络结构
3.  **标准化**: 所有数据已经过标准化处理

作者: 根据您的要求创建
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
from einops import rearrange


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
# 2. Transformer 模型架构
# ========================
class PatchEmbedding(nn.Module):
    """将3D体积数据划分为patch并嵌入到高维空间"""
    def __init__(self, in_channels, patch_size, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        # 使用卷积来提取patch特征
        self.projection = nn.Conv3d(in_channels, embed_dim, 
                                   kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x shape: (B, C, H, W, D)
        x = self.projection(x)  # (B, embed_dim, H//patch_size, W//patch_size, D//patch_size)
        # 将patch展平为序列
        x = rearrange(x, 'b c h w d -> b (h w d) c')
        return x


class TransformerBlock(nn.Module):
    """单个Transformer块"""
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # 注意：MultiheadAttention需要 (batch, seq, feature) 格式
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """多层Transformer编码器"""
    def __init__(self, embed_dim, num_heads, num_layers, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class PositionalEncoding3D(nn.Module):
    """3D位置编码"""
    def __init__(self, embed_dim, max_h, max_w, max_d):
        super().__init__()
        # 确保embed_dim能被3整除，否则使用不同的分配策略
        if embed_dim % 3 != 0:
            # 如果不能被3整除，则分配剩余维度给第一个维度
            self.h_dim = embed_dim // 3 + (embed_dim % 3)
            self.w_dim = embed_dim // 3
            self.d_dim = embed_dim // 3
        else:
            self.h_dim = self.w_dim = self.d_dim = embed_dim // 3
        
        # 创建3D网格
        pos_h = torch.arange(max_h).float()  # (H,)
        pos_w = torch.arange(max_w).float()  # (W,)
        pos_d = torch.arange(max_d).float()  # (D,)
        
        # 分别计算各维度的位置编码
        div_term_h = torch.exp(torch.arange(0, self.h_dim).float() * (-torch.log(torch.tensor(10000.0)) / self.h_dim))
        div_term_w = torch.exp(torch.arange(0, self.w_dim).float() * (-torch.log(torch.tensor(10000.0)) / self.w_dim))
        div_term_d = torch.exp(torch.arange(0, self.d_dim).float() * (-torch.log(torch.tensor(10000.0)) / self.d_dim))
        
        # 计算各维度的位置编码
        pe_h = torch.zeros(max_h, self.h_dim)
        pe_w = torch.zeros(max_w, self.w_dim)
        pe_d = torch.zeros(max_d, self.d_dim)
        
        # 填充位置编码 - 对所有位置交替应用sin/cos
        for i in range(0, self.h_dim, 2):
            if i+1 < self.h_dim:
                pe_h[:, i] = torch.sin(pos_h * div_term_h[i])
                pe_h[:, i+1] = torch.cos(pos_h * div_term_h[i+1])
            else:
                pe_h[:, i] = torch.sin(pos_h * div_term_h[i])
        
        for i in range(0, self.w_dim, 2):
            if i+1 < self.w_dim:
                pe_w[:, i] = torch.sin(pos_w * div_term_w[i])
                pe_w[:, i+1] = torch.cos(pos_w * div_term_w[i+1])
            else:
                pe_w[:, i] = torch.sin(pos_w * div_term_w[i])
        
        for i in range(0, self.d_dim, 2):
            if i+1 < self.d_dim:
                pe_d[:, i] = torch.sin(pos_d * div_term_d[i])
                pe_d[:, i+1] = torch.cos(pos_d * div_term_d[i+1])
            else:
                pe_d[:, i] = torch.sin(pos_d * div_term_d[i])
        
        # 扩展并拼接各维度编码
        pe_h_expanded = pe_h.unsqueeze(1).unsqueeze(2).expand(-1, max_w, max_d, -1)
        pe_w_expanded = pe_w.unsqueeze(0).unsqueeze(2).expand(max_h, -1, max_d, -1)
        pe_d_expanded = pe_d.unsqueeze(0).unsqueeze(1).expand(max_h, max_w, -1, -1)
        
        # 拼接各维度编码
        pe = torch.cat([
            pe_h_expanded,
            pe_w_expanded,
            pe_d_expanded
        ], dim=-1)  # (H, W, D, embed_dim)
        
        # 重塑为序列格式 (H*W*D, embed_dim)
        pe = pe.view(-1, pe.size(-1))
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (B, num_patches, embed_dim)
        # num_patches 应该等于 H*W*D
        x = x + self.pe[:x.size(1), :].unsqueeze(0)  # (1, num_patches, embed_dim)
        return x


class TransTempPredictor(nn.Module):
    """
    基于Transformer的温度场预测模型
    """
    def __init__(self, in_channels=4, embed_dim=256, num_heads=8, num_layers=6, 
                 patch_size=(2, 2, 2), grid_size=(18, 34, 35), mlp_ratio=4.0, dropout=0.1):
        super(TransTempPredictor, self).__init__()
        self.grid_size = grid_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # 计算patch数量
        self.ph = grid_size[0] // patch_size[0]  # height patches
        self.pw = grid_size[1] // patch_size[1]  # width patches  
        self.pd = grid_size[2] // patch_size[2]  # depth patches
        self.num_patches = self.ph * self.pw * self.pd
        
        # Patch embedding - 将4个输入通道映射到embed_dim
        self.patch_embed = PatchEmbedding(in_channels, patch_size, embed_dim)
        
        # 3D位置编码
        self.pos_encoding = PositionalEncoding3D(
            embed_dim, 
            self.ph,  # height patches
            self.pw,  # width patches
            self.pd   # depth patches
        )
        
        # Transformer编码器
        self.transformer = TransformerEncoder(
            embed_dim, num_heads, num_layers, mlp_ratio, dropout
        )
        
        # 坐标嵌入层 - 将查询点坐标信息嵌入到模型中
        self.coord_embedding = nn.Sequential(
            nn.Linear(3, embed_dim//4),  # 3D坐标输入
            nn.GELU(),
            nn.Linear(embed_dim//4, embed_dim)
        )
        
        # 输出预测层 - 将transformer输出和坐标信息结合起来预测查询点温度
        self.output_layer = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),  # concat transformer output + coord embedding
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim//2),
            nn.GELU(),
            nn.Linear(embed_dim//2, 1)
        )
        
        # 重建层 - 用于生成完整温度场
        self.reconstruction = nn.Sequential(
            nn.Conv3d(embed_dim, embed_dim//2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(embed_dim//2, embed_dim//4, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(embed_dim//4, 1, kernel_size=1)  # 输出单通道温度场
        )

    def forward(self, x, query_coords=None):
        # x shape: (B, C, H, W, D)
        B, C, H, W, D = x.shape
        
        # Patch embedding: (B, num_patches, embed_dim)
        patches = self.patch_embed(x)
        
        # 添加位置编码
        patches = self.pos_encoding(patches)
        
        # Transformer编码
        encoded_patches = self.transformer(patches)  # (B, num_patches, embed_dim)
        
        if query_coords is not None:
            # 使用查询坐标进行预测
            # 对每个batch，使用对应坐标的邻近patches做加权平均
            batch_outputs = []
            
            for b in range(B):
                # 获取当前样本的查询坐标
                coord = query_coords[b:b+1]  # (1, 3)
                
                # 将坐标嵌入到相同维度
                coord_emb = self.coord_embedding(coord)  # (1, embed_dim)
                
                # 将3D坐标归一化到patch空间
                norm_h = coord[0, 1] * self.ph  # y -> h
                norm_w = coord[0, 0] * self.pw  # x -> w
                norm_d = coord[0, 2] * self.pd  # z -> d
                
                # 计算最近的patch坐标
                h_idx = torch.clamp(torch.round(norm_h).long(), 0, self.ph-1)
                w_idx = torch.clamp(torch.round(norm_w).long(), 0, self.pw-1)
                d_idx = torch.clamp(torch.round(norm_d).long(), 0, self.pd-1)
                
                # 计算在展开的patch序列中的索引
                patch_idx = h_idx * (self.pw * self.pd) + w_idx * self.pd + d_idx
                patch_features = encoded_patches[b, patch_idx, :]  # (embed_dim,)
                
                # 连接patch特征和坐标嵌入
                combined_features = torch.cat([patch_features, coord_emb[0]], dim=-1)  # (embed_dim*2,)
                
                # 预测温度
                temp_pred = self.output_layer(combined_features)  # (1,)
                batch_outputs.append(temp_pred)
            
            # 返回批次预测结果
            batch_outputs = torch.stack(batch_outputs, dim=0)  # (B, 1)
            
            # 创建一个占位张量，实际预测值会在损失函数中使用
            dummy_output = torch.zeros(B, 1, H, W, D, device=x.device, dtype=x.dtype)
            # 将预测值存储在固定位置，损失函数会直接使用batch_outputs
            return dummy_output, batch_outputs
        else:
            # 如果没有查询坐标，返回完整的温度场
            # 将encoded_patches reshape回3D体积
            encoded_vol = encoded_patches.transpose(-2, -1).view(B, self.embed_dim, self.ph, self.pw, self.pd)
            
            # 使用转置卷积重建完整体积
            out = F.interpolate(encoded_vol, size=(H, W, D), mode='trilinear', align_corners=True)
            out = self.reconstruction(out)  # Apply final conv to get single channel
            return out


# ========================
# 3. 监督学习损失函数
# ========================
def compute_supervised_loss(model_output, query_points, true_temperatures):
    """
    计算监督学习损失，针对查询点的温度预测
    
    Args:
        model_output (tuple): 模型预测的元组 (dummy_output, actual_predictions)
        query_points (Tensor): 查询点的归一化坐标, shape [B, 3] (x, y, z)
        true_temperatures (Tensor): 真实温度值, shape [B, 1]
        
    Returns:
        loss (Tensor): 监督损失值
    """
    import torch.nn.functional as F
    
    # 从模型输出中提取实际预测值
    if isinstance(model_output, tuple):
        _, actual_predictions = model_output
    else:
        # 如果模型没有提供特定查询点的预测，则需要从完整温度场中提取
        actual_predictions = extract_point_prediction(model_output, query_points, query_points.device)
    
    # 计算MSE损失
    supervised_loss = F.mse_loss(actual_predictions, true_temperatures)
    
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
            
            # 使用坐标信息进行预测
            coords_batch = batch['coordinates'].to(device)
            
            # 使用坐标进行预测，模型会返回实际预测值
            temp_pred_tuple = model(source_layout, coords_batch)  # 返回 (dummy_output, actual_predictions)
            
            # 从模型输出中提取实际预测值
            if isinstance(temp_pred_tuple, tuple):
                _, actual_predictions = temp_pred_tuple
            else:
                actual_predictions = temp_pred_tuple
            
            # 处理批次中的每个样本
            batch_size = source_layout.shape[0]
            
            for i in range(batch_size):
                # 从模型预测中提取温度值
                pred_temp_scaled = actual_predictions[i].cpu().item()
                
                # 将预测温度还原到原始尺度（乘以100）
                pred_temp_original = pred_temp_scaled * 100.0
                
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
    parser = argparse.ArgumentParser(description='基于Transformer的温度场预测模型训练和评估')
    parser.add_argument('--mode', type=str, choices=['train', 'eval', 'both', 'finetune'], default='both',
                        help='运行模式: train(仅训练), eval(仅评估), both(训练+评估), finetune(微调)')
    parser.add_argument('--model_path', type=str, default='../../trans_temp_predictor_model.pth',
                        help='模型保存/加载路径')
    parser.add_argument('--data_dir', type=str, default='../mixed_data_new/train_data',
                        help='训练数据目录')
    parser.add_argument('--test_data_dir', type=str, default='../mixed_data_new/organ_labeled_data_liver',
                        help='测试数据目录')
    parser.add_argument('--contaminated_data_dir', type=str, default='../mixed_data_new/contaminated_data',
                        help='用于微调的数据目录')
    parser.add_argument('--batch_size', type=int, default=4,  # Transformer处理3D数据需要较小的batch size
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
                        help='指定设备 ("cpu", "cuda", "cuda:0", "cuda:1", "multi:0,1"表示使用多GPU)')
    parser.add_argument('--result_dir', type=str, default='../results',
                        help='结果保存目录')
    
    args = parser.parse_args()
    
    # 网格和模型参数
    MESH_SIZE = (18, 34, 35)  # (H, W, D) Resolution of the grid
    PATCH_SIZE = (2, 2, 2)  # Patch size for dividing the volume
    EMBED_DIM = 256  # Embedding dimension
    NUM_HEADS = 8  # Number of attention heads
    NUM_LAYERS = 6  # Number of transformer layers
    BATCH_SIZE = args.batch_size
    NUM_EPOCHS = args.num_epochs
    FINETUNE_EPOCHS = args.finetune_epochs
    LEARNING_RATE = args.learning_rate
    FINETUNE_LR = args.finetune_lr

    # 设备处理
    if args.device:
        if args.device.startswith('multi:'):
            # 处理多GPU模式，如 multi:0,1 表示使用GPU 0和1
            try:
                gpu_ids_str = args.device.split(':', 1)[1]  # 提取"multi:"后面的GPU ID部分
                gpu_ids = [int(id.strip()) for id in gpu_ids_str.split(',')]  # 解析GPU ID列表
            except (IndexError, ValueError):
                print(f"错误: 无法解析GPU ID，请使用格式 multi:0,1")
                exit(1)
                
            if len(gpu_ids) > 1 and torch.cuda.device_count() >= len(gpu_ids):
                device = torch.device(f'cuda:{gpu_ids[0]}' if torch.cuda.is_available() else 'cpu')
                print(f"使用多个GPU: {gpu_ids}")
                multi_gpu = True
            else:
                print(f"警告: GPU数量不足或配置错误，使用默认设备")
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                multi_gpu = False
        else:
            try:
                device = torch.device(args.device)
                multi_gpu = False
                # 检查设备是否可用
                if args.device.startswith('cuda') and not torch.cuda.is_available():
                    print(f"警告: CUDA不可用，使用CPU")
                    device = torch.device('cpu')
                else:
                    print(f"使用设备: {device}")
            except Exception as e:
                print(f"设备参数错误: {e}，使用默认设备")
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                multi_gpu = False
    else:
        # 如果没有指定设备，使用默认设置
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        multi_gpu = False
        print(f"使用设备: {device}")

    # 初始化模型
    model = TransTempPredictor(
        in_channels=4,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        patch_size=PATCH_SIZE,
        grid_size=MESH_SIZE
    )

    # 使用多GPU（如果指定）
    if multi_gpu:
        print(f"使用 {torch.cuda.device_count()} 个GPU进行并行训练")
        model = nn.DataParallel(model, device_ids=gpu_ids)
    model = model.to(device)

    # 初始化优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 添加学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.85)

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
                # 生成随机坐标 (x, y, z) 归一化到 [0, 1]
                coordinates = torch.rand(3)  # 随机坐标
                return {'source_layout': layout, 'label': label, 'coordinates': coordinates}
        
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
                
                # 检查是否有坐标数据
                coords_batch = batch.get('coordinates', None)
                
                # 根据是否有坐标数据来预测温度场
                if coords_batch is not None:
                    coords_batch = coords_batch.to(device)
                    temp_pred = model(source_layout, coords_batch)  # 使用坐标进行预测
                else:
                    temp_pred = model(source_layout)  # [B, 1, H, W, D]
                
                # 计算监督损失
                supervised_loss = torch.tensor(0.0, device=device)
                if labels is not None and coords_batch is not None:
                    # 计算监督损失
                    supervised_loss = compute_supervised_loss(
                        model_output=temp_pred,
                        query_points=coords_batch,
                        true_temperatures=labels.unsqueeze(1),  # 确保维度正确 [B, 1],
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
                
                # 检查是否有坐标数据
                coords_batch = batch.get('coordinates', None)
                
                # 根据是否有坐标数据来预测温度场
                if coords_batch is not None:
                    coords_batch = coords_batch.to(device)
                    temp_pred = model(source_layout, coords_batch)  # 使用坐标进行预测
                else:
                    temp_pred = model(source_layout)  # [B, 1, H, W, D]
                
                # 计算监督损失
                supervised_loss = torch.tensor(0.0, device=device)
                if labels is not None and coords_batch is not None:
                    # 计算监督损失
                    supervised_loss = compute_supervised_loss(
                        model_output=temp_pred,
                        query_points=coords_batch,
                        true_temperatures=labels.unsqueeze(1),  # 确保维度正确 [B, 1],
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
            print(f"Finetune Epoch [{epoch+1}/{FINETUNE_EPOCHS}], Average Loss: {avg_loss:.6f}, Supervised Loss: {supervised_loss.item():.6f}")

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
                        
                    # 检查是否可以获取坐标信息
                    if 'coordinates' in batch:
                        coords_batch = batch['coordinates'].to(device)
                        
                        # 使用坐标进行预测，模型会返回实际预测值
                        temp_pred_tuple = model(source_layout, coords_batch)  # 返回 (dummy_output, actual_predictions)
                        
                        # 从模型输出中提取实际预测值
                        if isinstance(temp_pred_tuple, tuple):
                            _, actual_predictions = temp_pred_tuple
                        else:
                            actual_predictions = temp_pred_tuple
                            
                        # 处理批次中的每个样本
                        batch_size = source_layout.shape[0]
                        for i in range(batch_size):
                            # 提取预测温度
                            pred_temp_scaled = actual_predictions[i].cpu().item()
                            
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
                visualize_temperature_field_and_comparison(model, test_dataloader, test_dataset, device, 
                                                         save_path=visualization_save_path)
            else:
                print("没有有效的预测数据用于评估")
        else:
            print(f"Warning: Could not find test data at {test_data_path}")
    
    # 保存模型
    torch.save(model.state_dict(), args.model_path)