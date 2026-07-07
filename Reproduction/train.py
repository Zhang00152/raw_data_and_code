import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import os
import matplotlib.pyplot as plt


class TemperatureFieldDataset(Dataset):
    """
    温度场数据集类
    每个样本包含物理场、查询点和目标温度
    """
    def __init__(self, data_path="/home/dzw/projects/tempareture/data/mixed_data_new/train_data", mode="train"):
        """
        初始化数据集
        
        Args:
            data_path: 数据路径
            mode: 数据模式 ("train", "val", "test")
        """
        # 加载数据
        data_file = os.path.join(data_path, "labeled_data.npy")
        labels_file = os.path.join(data_path, "labels.npy")
        coordinates_file = os.path.join(data_path, "coordinates.npy")
        
        all_data = np.load(data_file, allow_pickle=True)  # (N, 4, 18, 34, 35) N为总样本数
        all_labels = np.load(labels_file, allow_pickle=True)  # (N, 1) N为总样本数
        all_coordinates = np.load(coordinates_file, allow_pickle=True)  # (N, 3) N为总样本数，对应(x, y, z)坐标
        
        # 获取数据维度信息
        self.spatial_dims = all_data.shape[2:]  # 获取空间维度 (18, 34, 35)
        self.spatial_shape = all_data.shape[2:]  # 空间维度大小
        print(f"数据集空间维度: {self.spatial_shape}")
        
        # 根据数据规模调整划分比例
        total_samples = all_data.shape[0]
        train_samples = int(0.8 * total_samples)      # 80% 用于训练
        val_samples = int(0.1 * total_samples)        # 10% 用于验证
        test_samples = total_samples - train_samples - val_samples  # 10% 用于测试
        
        print(f"数据集划分: 训练集 {train_samples}, 验证集 {val_samples}, 测试集 {test_samples}")
        
        # 根据模式划分数据
        if mode == "train":
            self.data = all_data[:train_samples]  
            self.labels = all_labels[:train_samples]
            self.coordinates = all_coordinates[:train_samples]
        elif mode == "val":
            self.data = all_data[train_samples:train_samples + val_samples]  
            self.labels = all_labels[train_samples:train_samples + val_samples]
            self.coordinates = all_coordinates[train_samples:train_samples + val_samples]
        else:  # test
            self.data = all_data[train_samples + val_samples:]  
            self.labels = all_labels[train_samples + val_samples:]
            self.coordinates = all_coordinates[train_samples + val_samples:]
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # 获取数据 (4, 18, 34, 35)
        sample_data = self.data[idx]
        
        # 获取物理场数据: [稀疏温度场，比热容, 热导率, 密度]
        field = torch.tensor(sample_data, dtype=torch.float32)  # (4, 18, 34, 35)
        
        # 调整维度为 (18, 34, 35, 4)
        field = field.permute(1, 2, 3, 0)
        
        # 稀疏温度场（仅在部分点有值，用于模型输入）
        sparse_temp_field = field[:, :, :, 0]  # (18, 34, 35)
        
        # 获取坐标并归一化到[0,1]范围
        coord = self.coordinates[idx]  # (3,) - (x, y, z)坐标
        # 将坐标归一化到[0,1]范围
        D, H, W = self.spatial_shape
        x_norm = coord[0] / (D - 1) if D > 1 else 0.0  # x坐标范围是0-(D-1)
        y_norm = coord[1] / (H - 1) if H > 1 else 0.0  # y坐标范围是0-(H-1)
        z_norm = coord[2] / (W - 1) if W > 1 else 0.0  # z坐标范围是0-(W-1)
        query_point = torch.tensor([x_norm, y_norm, z_norm], dtype=torch.float32)  # (3,)
        
        # 获取目标温度（已经缩小100倍）
        target_temperature = torch.tensor([self.labels[idx][0]], dtype=torch.float32)  # (1,)
        
        return field, sparse_temp_field, query_point, target_temperature


class PhysicsInformedLoss(nn.Module):
    """
    损失函数
    包含数据拟合损失和空间平滑损失
    """
    def __init__(self, lambda_smooth=1.0, lambda_data=1.0):
        """
        初始化损失函数
        
        Args:
            lambda_smooth: 空间平滑损失的权重
            lambda_data: 数据拟合损失的权重
        """
        super(PhysicsInformedLoss, self).__init__()
        self.lambda_smooth = lambda_smooth
        self.lambda_data = lambda_data
        self.mse_loss = nn.MSELoss()
    
    def forward(self, predicted_temp, target_temp, smooth_loss=None):
        """
        计算损失函数
        
        Args:
            predicted_temp: 预测温度 (B, 1)
            target_temp: 目标温度 (B, 1)
            smooth_loss: 平滑损失项 (B,)，可选
            
        Returns:
            total_loss: 总损失
            data_loss: 数据拟合损失
            smooth_loss: 平滑损失
        """
        # 数据拟合损失
        data_loss = self.mse_loss(predicted_temp, target_temp)
        
        # 总损失
        if smooth_loss is not None:
            # 计算平均平滑损失，确保是标量
            mean_smooth_loss = smooth_loss.mean()
            
            # 应用权重系数以平衡两项损失
            total_loss = self.lambda_data * data_loss + self.lambda_smooth * mean_smooth_loss
            
            # 调试输出，帮助分析损失比例
            if torch.rand(1).item() < 0.01:  # 1%的概率输出调试信息
                print(f"Debug Loss - Data: {data_loss.item():.6f}, Smooth: {mean_smooth_loss.item():.6f}, "
                      f"Weighted Data: {self.lambda_data * data_loss.item():.6f}, "
                      f"Weighted Smooth: {self.lambda_smooth * mean_smooth_loss.item():.6f}")
            
            return total_loss, data_loss, mean_smooth_loss
        else:
            # 只使用数据损失
            total_loss = self.lambda_data * data_loss
            return total_loss, data_loss, None


def compute_smoothness_loss(model, field, full_temp_field, query_points, device=None):
    """
    计算空间平滑损失 - 向量化实现
    L_smooth = mean((T_center - T_neighbor)^2) 
    
    基于查询点邻域偏移的向量化实现，不依赖完整温度场，确保梯度可回传
    
    Args:
        model: 训练的模型
        field: 物理场张量 (B, 18, 34, 35, 4)
               通道 = [热导率 k, 比热容 cp, 密度 ρ, 稀疏温度场]
        full_temp_field: 完整温度场 (B, 18, 34, 35) - 已不使用，但保留接口兼容性
        query_points: 查询点坐标 (B, 3) - 归一化坐标
        device: 指定设备(None表示使用field所在的设备)
        
    Returns:
        smooth_loss: 平滑损失标量 (B,)
    """
    if device is None:
        device = field.device

    # 定义邻域偏移量 (±x, ±y, ±z 六个方向)
    # 偏移量需要根据网格尺寸进行归一化
    offsets = torch.tensor([
        [1.0/17.0, 0.0, 0.0],    # +x方向 (1网格单位)
        [-1.0/17.0, 0.0, 0.0],   # -x方向 (1网格单位)
        [0.0, 1.0/33.0, 0.0],    # +y方向 (1网格单位)
        [0.0, -1.0/33.0, 0.0],   # -y方向 (1网格单位)
        [0.0, 0.0, 1.0/34.0],    # +z方向 (1网格单位)
        [0.0, 0.0, -1.0/34.0]    # -z方向 (1网格单位)
    ], dtype=torch.float32, device=device)  # (6, 3)
    
    batch_size = query_points.shape[0]
    num_offsets = offsets.shape[0]  # 6个偏移方向
    
    # 扩展查询点，为中心点和邻域点创建批量
    # 中心点: (B, 3) -> (B, 1, 3) -> (B, 7, 3) 其中包含1个中心点和6个邻域点
    center_points = query_points.unsqueeze(1)  # (B, 1, 3)
    
    # 邻域点: (B, 1, 3) + (1, 6, 3) -> (B, 6, 3)
    neighbor_points = center_points + offsets.unsqueeze(0)  # (B, 6, 3)
    
    # 将所有点拼接: (B, 7, 3)
    all_points = torch.cat([center_points, neighbor_points], dim=1)  # (B, 7, 3)
    
    # 限制坐标在[0, 1]范围内
    all_points = torch.clamp(all_points, 0.0, 1.0)  # (B, 7, 3)
    
    # 重塑为批量格式: (B*7, 3)
    all_points_flat = all_points.view(-1, 3)  # (B*7, 3)
    
    # 扩展field以匹配查询点数量: (B, 18, 34, 35, 4) -> (B, 7, 18, 34, 35, 4) -> (B*7, 18, 34, 35, 4)
    field_expanded = field.unsqueeze(1).expand(-1, 7, -1, -1, -1, -1)  # (B, 7, 18, 34, 35, 4)
    field_flat = field_expanded.reshape(batch_size * 7, 18, 34, 35, 4)  # (B*7, 18, 34, 35, 4)
    
    # 一次前向传播获取所有点的预测温度
    all_temperatures = model(field_flat, all_points_flat)  # (B*7, 1)
    
    # 重塑回原始格式: (B, 7, 1)
    all_temperatures = all_temperatures.view(batch_size, 7, -1)  # (B, 7, 1)
    
    # 分离中心点和邻域点的温度
    center_temps = all_temperatures[:, 0, :]  # (B, 1) - 中心点温度
    neighbor_temps = all_temperatures[:, 1:, :]  # (B, 6, 1) - 邻域点温度
    
    # 计算中心点与各邻域点的温度差平方
    temp_diff = center_temps.unsqueeze(1) - neighbor_temps  # (B, 6, 1)
    temp_diff_sq = temp_diff ** 2  # (B, 6, 1)
    
    # 计算平均平滑损失
    smooth_loss = temp_diff_sq.mean(dim=1).squeeze(-1)  # (B,) - 每个样本的平滑损失
    
    return smooth_loss


def train_model(model, train_loader, val_loader, num_epochs=50, learning_rate=1e-4, lambda_smooth=0.4, lambda_data=1.0,
                save_path='/home/dzw/projects/tempareture/model/best_model.pth', device=None, use_multi_gpu=False):
    """
    训练模型

    本函数使用数据驱动和空间平滑约束的方法训练模型，结合了两个主要损失项：
    1. 数据拟合损失：预测温度与真实标签之间的均方误差
    2. 空间平滑损失：基于模型预测温度场在空间上的梯度平滑性约束

    通过引入平滑损失作为正则项，模型不仅学习数据中的模式，还保持温度场的空间连续性，
    从而提高泛化能力和预测的物理合理性。平滑损失基于模型预测的温度场计算，
    而不是依赖于完整的温度场。

    Args:
        model: 待训练的模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        num_epochs: 训练轮数
        learning_rate: 学习率 (降低学习率以提高稳定性)
        lambda_smooth: 平滑损失权重
        lambda_data: 数据损失权重 (调节数据损失的重要性)
        save_path: 最佳模型保存路径
        device: 指定设备(None表示自动选择)
        use_multi_gpu: 是否使用多GPU训练
    Returns:
        训练历史记录
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 设置多GPU训练
    if use_multi_gpu and torch.cuda.device_count() > 1:
        print(f"使用 {torch.cuda.device_count()} 张GPU进行训练")
        model = nn.DataParallel(model)
    
    model.to(device)
    
    # 使用更稳定的优化器和学习率调度
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    criterion = PhysicsInformedLoss(lambda_smooth=lambda_smooth, lambda_data=lambda_data)
    
    # 创建模型保存目录
    model_dir = os.path.dirname(save_path)
    if model_dir and not os.path.exists(model_dir):  # 确保model_dir不为空
        os.makedirs(model_dir, exist_ok=True)
    
    # 初始化最佳验证损失
    best_val_loss = float('inf')
    
    train_history = {
        'train_loss': [],
        'val_loss': [],
        'train_data_loss': [],
        'val_data_loss': [],
        'train_smooth_loss': [],
        'val_smooth_loss': []
    }
    
    # 梯度裁剪阈值
    gradient_clip_value = 1.0
    
    for epoch in range(num_epochs):
        print(f"\n{'='*50}")
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"{'='*50}")
        
        # 训练阶段
        model.train()
        train_total_loss = 0.0
        train_data_loss = 0.0
        train_smooth_loss = 0.0
        train_batches = 0
        
        # 用于收集调试信息
        grad_norms = []
        pred_temps = []
        smooth_loss_values = []  # 收集所有平滑损失值
        
        for batch_idx, (field, sparse_temp_field, query_point, target_temp) in enumerate(train_loader):
            # 确保所有数据都传输到正确的设备上
            field = field.to(device, non_blocking=True)
            sparse_temp_field = sparse_temp_field.to(device, non_blocking=True)
            query_point = query_point.to(device, non_blocking=True)
            target_temp = target_temp.to(device, non_blocking=True)
            
            # 前向传播
            predicted_temp = model(field, query_point)
            
            # 收集预测温度统计信息
            pred_temps.extend(predicted_temp.detach().cpu().numpy())
            
            # 计算平滑损失
            smooth_loss = compute_smoothness_loss(model, field, sparse_temp_field, query_point, device=device)
            
            # 收集平滑损失的原始值
            smooth_loss_values.extend(smooth_loss.detach().cpu().numpy())
            
            # 计算损失
            total_loss, data_loss, smooth_loss_item = criterion(predicted_temp, target_temp, smooth_loss)
            
            # 检查损失是否为NaN或inf
            if torch.isnan(total_loss).any() or torch.isinf(total_loss).any():
                print(f"警告: 检测到异常损失值 at epoch {epoch+1}, batch {train_batches+1}")
                continue
            
            # 反向传播
            optimizer.zero_grad()
            total_loss.backward()
            
            # 记录梯度范数（用于分析）
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** (1. / 2)
            grad_norms.append(total_norm)
            
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # 更新参数
            optimizer.step()
            
            # 累积损失（兼容标量和张量）
            train_total_loss += total_loss.item()
            train_data_loss += data_loss.item() if isinstance(data_loss, torch.Tensor) else data_loss
            if smooth_loss_item is not None:
                train_smooth_loss += smooth_loss_item.item() if isinstance(smooth_loss_item, torch.Tensor) else smooth_loss_item
            
            # 每10个batch输出一次调试信息
            if batch_idx % 10 == 0 and batch_idx > 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"  Batch [{batch_idx}/{len(train_loader)}] - "
                      f"Loss: {total_loss.item():.6f}, "
                      f"Data Loss: {data_loss.item():.6f}, "
                      f"Smooth Loss: {smooth_loss_item.item():.6f}, "
                      f"Grad Norm: {total_norm:.4f}, "
                      f"LR: {current_lr:.2e}")
                
                # 警告：损失过大
                if total_loss.item() > 10000:
                    print("⚠️ 警告: 损失值异常大，可能存在训练不稳定问题")
                
                # 检查预测值范围
                pred_min = predicted_temp.min().item()
                pred_max = predicted_temp.max().item()
                if abs(pred_min) > 100 or abs(pred_max) > 100:
                    print(f"⚠️ 警告: 预测温度范围异常 [{pred_min:.4f}, {pred_max:.4f}]")
            
            train_batches += 1
            
            # 每10个batch打印一次调试信息
            if batch_idx % 10 == 0 and batch_idx > 0:
                print(f"  Batch [{batch_idx}/{len(train_loader)}] - "
                      f"Loss: {total_loss.item():.4f}, "
                      f"Data Loss: {data_loss.item():.4f}, "
                      f"Smooth Loss: {smooth_loss_item.item() if smooth_loss_item is not None else 0:.4f}, "
                      f"Grad Norm: {total_norm:.4f}")
        
        # 验证阶段
        model.eval()
        val_total_loss = 0.0
        val_data_loss = 0.0
        val_smooth_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for field, sparse_temp_field, query_point, target_temp in val_loader:
                # 确保所有数据都传输到正确的设备上
                field = field.to(device, non_blocking=True)
                sparse_temp_field = sparse_temp_field.to(device, non_blocking=True)
                query_point = query_point.to(device, non_blocking=True)
                target_temp = target_temp.to(device, non_blocking=True)
                
                # 前向传播
                predicted_temp = model(field, query_point)
                
                # 检查预测值是否异常
                if torch.isnan(predicted_temp).any() or torch.isinf(predicted_temp).any():
                    print(f"警告: 检测到异常预测值 at epoch {epoch+1}, validation batch {val_batches+1}")
                    continue
                
                # 计算平滑损失
                smooth_loss = compute_smoothness_loss(model, field, sparse_temp_field, query_point, device=device)
                
                # 计算损失
                total_loss, data_loss, smooth_loss_item = criterion(predicted_temp, target_temp, smooth_loss)
                
                # 检查损失是否为NaN或inf
                if torch.isnan(total_loss).any() or torch.isinf(total_loss).any():
                    print(f"警告: 检测到异常验证损失值 at epoch {epoch+1}, batch {val_batches+1}")
                    continue
                
                val_total_loss += total_loss.item()
                val_data_loss += data_loss.item()
                if smooth_loss_item is not None:
                    val_smooth_loss += smooth_loss_item.item()
                val_batches += 1
        
        # 记录平均损失
        avg_train_loss = train_total_loss / train_batches if train_batches > 0 else 0
        avg_train_data_loss = train_data_loss / train_batches if train_batches > 0 else 0
        avg_train_smooth_loss = train_smooth_loss / train_batches if train_batches > 0 else 0
        avg_val_loss = val_total_loss / val_batches if val_batches > 0 else 0
        avg_val_data_loss = val_data_loss / val_batches if val_batches > 0 else 0
        avg_val_smooth_loss = val_smooth_loss / val_batches if val_batches > 0 else 0
        
        # 打印调试统计信息
        if len(pred_temps) > 0:
            pred_temps = np.array(pred_temps)
            print(f"\n训练统计信息:")
            print(f"  预测温度 - 最小值: {pred_temps.min():.4f}, "
                  f"最大值: {pred_temps.max():.4f}, "
                  f"均值: {pred_temps.mean():.4f}, "
                  f"标准差: {pred_temps.std():.4f}")
        
        if len(grad_norms) > 0:
            print(f"  梯度范数 - 最小值: {min(grad_norms):.4f}, "
                  f"最大值: {max(grad_norms):.4f}, "
                  f"均值: {np.mean(grad_norms):.4f}")
        
        if len(smooth_loss_values) > 0:
            smooth_loss_array = np.array(smooth_loss_values)
            print(f"  平滑损失 - 均值: {smooth_loss_array.mean():.6f}, "
                  f"标准差: {smooth_loss_array.std():.6f}")
        
        train_history['train_loss'].append(avg_train_loss)
        train_history['val_loss'].append(avg_val_loss)
        train_history['train_data_loss'].append(avg_train_data_loss)
        train_history['val_data_loss'].append(avg_val_data_loss)
        train_history['train_smooth_loss'].append(avg_train_smooth_loss)
        train_history['val_smooth_loss'].append(avg_val_smooth_loss)
        
        # 更新学习率
        scheduler.step(avg_val_loss)
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss and not (np.isnan(avg_val_loss) or np.isinf(avg_val_loss)):
            best_val_loss = avg_val_loss
            # 如果使用了多GPU训练，需要保存模型的原始状态字典
            model_state_dict = model.module.state_dict() if use_multi_gpu and torch.cuda.device_count() > 1 else model.state_dict()
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_state_dict,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'train_loss': avg_train_loss,
            }, save_path)
            print(f"Epoch [{epoch+1}/{num_epochs}] - 模型已保存，验证损失: {best_val_loss:.6f}")
        
        # 打印训练信息（每10个epoch打印一次详细信息）
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch Summary [{epoch+1}/{num_epochs}]:")
        print(f"  Train Loss: {avg_train_loss:.6f} (Data: {avg_train_data_loss:.6f}, Smooth: {avg_train_smooth_loss:.6f})")
        print(f"  Val Loss: {avg_val_loss:.6f} (Data: {avg_val_data_loss:.6f}, Smooth: {avg_val_smooth_loss:.6f})")
        print(f"  LR: {current_lr:.2e}, Best Val Loss: {best_val_loss:.6f}")
        
        # 每10个epoch打印一行简洁信息
        if (epoch + 1) % 10 == 0:
            print(f"\nEpoch [{epoch+1}/{num_epochs}] Summary:")
            print(f"Train: {avg_train_loss:.4f}, Val: {avg_val_loss:.4f}, "
                  f"Data(L/V):{avg_train_data_loss:.4f}/{avg_val_data_loss:.4f}, "
                  f"Smooth(L/V):{avg_train_smooth_loss:.4f}/{avg_val_smooth_loss:.4f}, "
                  f"LR:{current_lr:.2e}")
    
    # 训练结束后，保存最终的模型参数
    final_model_path = save_path.replace('.pth', '_final.pth')
    model_state_dict = model.module.state_dict() if use_multi_gpu and torch.cuda.device_count() > 1 else model.state_dict()
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model_state_dict,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_loss': best_val_loss,
        'train_history': train_history
    }, final_model_path)
    print(f"最终模型已保存: {final_model_path}")
    
    print(f"训练完成，最佳验证损失: {best_val_loss:.6f}")
    return train_history


def plot_training_history(train_history, save_path='./results/training_history.png'):
    """
    绘制训练历史记录
    
    Args:
        train_history: 训练历史记录字典
        save_path: 图像保存路径
    """
    # 创建保存目录
    result_dir = os.path.dirname(save_path)
    if result_dir and not os.path.exists(result_dir):
        os.makedirs(result_dir, exist_ok=True)
    
    # 绘制损失曲线
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Training History')
    
    # 总损失
    axes[0, 0].plot(train_history['train_loss'], label='Train')
    axes[0, 0].plot(train_history['val_loss'], label='Validation')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 数据损失
    axes[0, 1].plot(train_history['train_data_loss'], label='Train')
    axes[0, 1].plot(train_history['val_data_loss'], label='Validation')
    axes[0, 1].set_title('Data Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 平滑损失
    axes[1, 0].plot(train_history['train_smooth_loss'], label='Train')
    axes[1, 0].plot(train_history['val_smooth_loss'], label='Validation')
    axes[1, 0].set_title('Smooth Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 损失对比
    axes[1, 1].plot(train_history['train_data_loss'], label='Data Loss')
    axes[1, 1].plot(train_history['train_smooth_loss'], label='Smooth Loss')
    axes[1, 1].set_title('Loss Components (Training)')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    
    print(f"训练历史图像已保存到: {save_path}")


def evaluate_model(model, test_loader, save_path='../results/predictions_vs_targets.png', device=None, use_multi_gpu=False):
    """
    评估模型精度
    
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        save_path: 预测结果图像保存路径
        device: 指定设备(None表示自动选择)
        use_multi_gpu: 是否使用多GPU训练
        
    Returns:
        评估指标
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 设置多GPU评估
    if use_multi_gpu and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    
    model.to(device)
    model.eval()
    
    total_mse = 0.0
    total_mae = 0.0
    total_samples = 0
    
    predictions = []
    targets = []
    
    with torch.no_grad():
        for field, sparse_temp_field, query_point, target_temp in test_loader:
            # 确保所有数据都传输到正确的设备上
            field = field.to(device, non_blocking=True)
            query_point = query_point.to(device, non_blocking=True)
            target_temp = target_temp.to(device, non_blocking=True)
            
            # 前向传播
            predicted_temp = model(field, query_point)
            
            # 还原温度值（放大100倍）以进行评估
            predicted_temp_original = predicted_temp * 100.0
            target_temp_original = target_temp * 100.0
            
            # 累积误差
            mse = F.mse_loss(predicted_temp_original, target_temp_original, reduction='sum')
            mae = F.l1_loss(predicted_temp_original, target_temp_original, reduction='sum')
            
            total_mse += mse.item()
            total_mae += mae.item()
            total_samples += target_temp.shape[0]
            
            # 保存预测结果和目标值（原始尺度）
            predictions.extend(predicted_temp_original.cpu().numpy())
            targets.extend(target_temp_original.cpu().numpy())
    
    # 计算平均指标
    avg_mse = total_mse / total_samples
    avg_mae = total_mae / total_samples
    rmse = np.sqrt(avg_mse)
    
    # 计算R²分数
    targets = np.array(targets)
    predictions = np.array(predictions)
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2_score = 1 - (ss_res / ss_tot)
    
    metrics = {
        'MSE': avg_mse,
        'MAE': avg_mae,
        'RMSE': rmse,
        'R2 Score': r2_score
    }
    
    # 绘制预测值与真实值的对比图
    plot_predictions_vs_targets(targets, predictions, save_path)
    
    return metrics


def plot_predictions_vs_targets(targets, predictions, save_path='../results/predictions_vs_targets.png'):
    """
    绘制预测值与真实值的对比图
    
    Args:
        targets: 真实值数组 (已经还原到原始温度尺度)
        predictions: 预测值数组 (已经还原到原始温度尺度)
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
    
    # 添加R²分数和RMSE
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


# 示例用法
if __name__ == "__main__":
    from network import create_model
    import argparse
    
    # 添加命令行参数解析
    parser = argparse.ArgumentParser(description='训练温度场预测模型')
    parser.add_argument('--device', type=str, default=None, 
                        help='指定设备 ("cpu", "cuda", "cuda:0", "cuda:1"等)')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='批处理大小')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载器的工作进程数')
    parser.add_argument('--lambda_smooth', type=float, default=0,
                        help='平滑损失权重')
    parser.add_argument('--lambda_data', type=float, default=1.0,
                        help='数据损失权重')
    parser.add_argument('--debug', action='store_true',
                        help='启用调试模式')
    parser.add_argument('--use_multi_gpu', action='store_true',
                        help='启用多GPU训练')
    args = parser.parse_args()
    
    # 解析设备参数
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
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"自动选择设备: {device}")
    
    # 创建模型
    model = create_model()
    
    # 确定是否使用多GPU
    use_multi_gpu = args.use_multi_gpu and torch.cuda.device_count() > 1
    if use_multi_gpu:
        print(f"检测到 {torch.cuda.device_count()} 张GPU，将使用多GPU训练")
    else:
        print("使用单GPU或CPU训练")
    
    # 创建数据集和数据加载器
    train_dataset = TemperatureFieldDataset(mode="train")
    val_dataset = TemperatureFieldDataset(mode="val")
    test_dataset = TemperatureFieldDataset(mode="test")
    
    # 根据数据集大小调整批处理大小，确保至少为2以满足BatchNorm要求
    batch_size = max(2, args.batch_size)  # 使用命令行参数或默认值，但至少为2
    if use_multi_gpu:
        batch_size *= torch.cuda.device_count()  # 多GPU时增加批处理大小
        print(f"多GPU训练，调整批处理大小为: {batch_size}")
    else:
        print(f"设置批处理大小为: {batch_size} (BatchNorm要求至少为2)")
    
    # 优化数据加载器设置
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True if args.num_workers > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True if args.num_workers > 0 else False
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True if args.num_workers > 0 else False
    )
    
    # 调试模式下检查数据
    if args.debug:
        print("调试模式: 检查数据...")
        for field, full_temp_field, query_point, target_temp in train_loader:
            print(f"Field shape: {field.shape}")
            print(f"Full temp field shape: {full_temp_field.shape}")
            print(f"Query point shape: {query_point.shape}")
            print(f"Target temp shape: {target_temp.shape}")
            print(f"Field range: [{field.min():.4f}, {field.max():.4f}]")
            print(f"Full temp field range: [{full_temp_field.min():.4f}, {full_temp_field.max():.4f}]")
            print(f"Query point range: [{query_point.min():.4f}, {query_point.max():.4f}]")
            print(f"Target temp range: [{target_temp.min():.4f}, {target_temp.max():.4f}]")
            break
    
    # 训练模型
    print("开始训练模型...")
    train_history = train_model(
        model, 
        train_loader, 
        val_loader, 
        num_epochs=args.epochs, 
        learning_rate=1e-4, 
        lambda_smooth=args.lambda_smooth,
        lambda_data=args.lambda_data,
        save_path='../model/best_model.pth',  # 使用相对路径
        device=device,
        use_multi_gpu=use_multi_gpu
    )
    
    # 绘制训练历史
    plot_training_history(train_history, save_path='../results/training_history.png')  # 同样修改绘图保存路径
    
    # 评估模型
    print("评估模型...")
    metrics = evaluate_model(model, test_loader, device=device, use_multi_gpu=use_multi_gpu)
    print("评估指标:")
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")