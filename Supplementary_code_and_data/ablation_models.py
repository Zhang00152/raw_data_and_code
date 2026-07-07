"""
消融实验模型文件
包含两种消融实验：
1. 通道消融：仅使用稀疏温度场（通道0）作为输入
2. 多尺度特征消融：仅使用单一尺度特征提取
"""

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F


class ResidualBlock3D(nn.Module):
    """
    3D残差块，用于加深网络并保留局部特征
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.bn1 = nn.GroupNorm(num_groups=min(32, out_channels//4), num_channels=out_channels)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, stride=1, padding=1)
        self.bn2 = nn.GroupNorm(num_groups=min(32, out_channels//4), num_channels=out_channels)
        self.act2 = nn.GELU()
        
        # 如果输入和输出通道不匹配，使用1x1卷积调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, stride=stride),
                nn.BatchNorm3d(out_channels)
            )
    
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.act2(out)
        return out


class AttentionBlock3D(nn.Module):
    """
    3D注意力块，用于增强重要特征
    """
    def __init__(self, channels):
        super(AttentionBlock3D, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, channels // 8, 1),
            nn.GELU(),
            nn.Conv3d(channels // 8, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        attention_weights = self.attention(x)
        return x * attention_weights


class AblationChannelModel(nn.Module):
    """
    通道消融模型：仅使用稀疏温度场（通道0）作为输入
    输入: 18×34×35×1 的稀疏温度场
    查询点: q=(x_q, y_q, z_q) 归一化坐标 (3维)
    输出: 该点在下一时刻的瞬态温度 T_pred(q)
    """
    
    def __init__(self, latent_dim=128, fourier_dim=8):
        """
        初始化网络
        
        Args:
            latent_dim: 全局特征维度
            fourier_dim: Fourier编码维度 (L) - 保留此参数以保持接口一致性
        """
        super(AblationChannelModel, self).__init__()
        self.latent_dim = latent_dim
        self.fourier_dim = fourier_dim
        
        # 3D CNN 编码器 - 提取全局物理场特征 (仅使用1个通道)
        self.encoder = nn.Sequential(
            # 输入: (B, 1, 18, 34, 35) - 仅1个通道：[稀疏温度场]
            nn.Conv3d(1, 32, 3, padding=1),  # 修改输入通道数为1
            nn.GroupNorm(num_groups=min(32, 32//4), num_channels=32),
            nn.GELU(),
            nn.Conv3d(32, 32, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, 32//4), num_channels=32),
            nn.GELU(),
            AttentionBlock3D(32),  # 在较高分辨率(18,34,35)添加注意力机制
            nn.MaxPool3d(2),  # → (9, 17, 17)
            
            # 添加残差块增加深度
            ResidualBlock3D(32, 64, stride=2),  # → (4, 8, 8)
            AttentionBlock3D(64),  # 在较高分辨率(4,8,8)添加注意力机制
            ResidualBlock3D(64, 64),
            ResidualBlock3D(64, 128, stride=2),  # → (2, 4, 4)
            ResidualBlock3D(128, 128),
            ResidualBlock3D(128, 256),  # → (2, 4, 4)
            
            # 全局平均池化前的局部特征提取
            nn.AdaptiveAvgPool3d((2, 4, 4)),  # → (2, 4, 4)
            ResidualBlock3D(256, 512),  # → (2, 4, 4)
            nn.AdaptiveAvgPool3d((1, 1, 1)),  # → (1, 1, 1)
            nn.Flatten()  # → (B, 512)
        )
        
        # 单一尺度特征提取分支 - 仅使用原始分辨率 (18, 34, 35)
        self.local_feature_extractor = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1),  # 输入通道数改为1
            nn.GroupNorm(num_groups=min(16, 16//4), num_channels=16),
            nn.GELU(),
            AttentionBlock3D(16),  # 在原始分辨率添加注意力机制
        )  # 输出形状: (B, 16, 18, 34, 35)
        
        # 查询点特征编码器 (处理3维位置编码)
        self.query_encoder = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Linear(128, 256)
        )
        
        # 特征融合模块 - 融合全局特征、单一尺度局部特征和查询点特征
        self.feature_fusion = nn.Sequential(
            nn.Linear(784, 4096),  # 512 (全局特征) + 16 (单一尺度局部特征) + 256 (查询点特征) = 784
            nn.GELU(),
            nn.GroupNorm(num_groups=min(32, 4096//128), num_channels=4096),
            nn.Dropout(0.1),
            nn.Linear(4096, 2048),
            nn.GELU(),
            nn.GroupNorm(num_groups=min(32, 2048//128), num_channels=2048),
            nn.Dropout(0.1),
            nn.Linear(2048, 1024),
            nn.GELU(),
            nn.GroupNorm(num_groups=min(32, 1024//128), num_channels=1024),
            nn.Dropout(0.1),
        )
        
        # 输出头
        self.head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1)  # 输出温度值（缩小100倍后的值）
        )
              
        # 初始化权重
        self._initialize_weights()
  
    def forward(self, field, query_point):
        """
        前向传播
        
        Args:
            field: (B, 18, 34, 35, 1) 物理场张量，仅包含 [稀疏温度场]
            query_point: (B, 3) 查询点坐标 (x_q, y_q, z_q) ∈ [0,1]
            
        Returns:
            predicted_temperature: (B, 1) 预测温度
        """
        # 提取稀疏温度场（通道0）
        sparse_temp_field = field[:, :, :, :, 0:1]  # (B, 18, 34, 35, 1)
        
        # 调整field维度以适应3D CNN: (B, 1, 18, 34, 35)
        sparse_temp_field = sparse_temp_field.permute(0, 4, 1, 2, 3)
        
        # 提取全局特征
        global_features = self.encoder(sparse_temp_field)  # (B, 512)
        
        # 提取单一尺度局部特征
        local_feat = self.local_feature_extractor(sparse_temp_field)  # (B, 16, 18, 34, 35)
        
        # 获取批次大小
        B = sparse_temp_field.size(0)
        
        # 将 query_point 映射到 grid_sample 坐标
        # query_point ∈ [0,1] → [-1,1]
        grid = query_point.clone()
        grid = grid * 2 - 1  # 转换到[-1,1]范围
        grid = grid.view(B, 1, 1, 1, 3)  # (B, 1, 1, 1, 3)
        
        # 在单一尺度局部特征图上采样
        local_feat_at_q = F.grid_sample(
            local_feat,
            grid,  # 直接使用grid，因为坐标范围已经适配
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        local_feat_at_q = local_feat_at_q.view(B, -1)  # (B, 16)
        
        # 编码查询点特征
        query_features = self.query_encoder(query_point)  # (B, 256)
        
        # 融合全局特征、单一尺度局部特征和查询点特征
        fused_features = torch.cat(
            [global_features, 
             local_feat_at_q, 
             query_features],
            dim=-1
        )  # (B, 512 + 16 + 256) = (B, 784)
        
        # 特征融合
        fused_features = self.feature_fusion(fused_features)  # (B, 784) -> (B, 1024)
        
        # 预测温度
        predicted_temperature = self.head(fused_features)  # (B, 1)
        
        return predicted_temperature

    def _initialize_weights(self):
        """
        初始化网络权重
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # 对线性层使用 Xavier 初始化
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv3d):
                # 对3D卷积层使用 Kaiming 初始化
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GroupNorm):
                # 对GroupNorm层初始化
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


class AblationScaleModel(nn.Module):
    """
    多尺度特征消融模型：仅使用单一尺度特征提取
    输入: 18×34×35×4 的物理场张量，包含 [稀疏温度场，比热容, 热导率, 密度]
    查询点: q=(x_q, y_q, z_q) 归一化坐标 (3维)
    输出: 该点在下一时刻的瞬态温度 T_pred(q)
    """
    
    def __init__(self, latent_dim=128, fourier_dim=8):
        """
        初始化网络
        
        Args:
            latent_dim: 全局特征维度
            fourier_dim: Fourier编码维度 (L) - 保留此参数以保持接口一致性
        """
        super(AblationScaleModel, self).__init__()
        self.latent_dim = latent_dim
        self.fourier_dim = fourier_dim
        
        # 3D CNN 编码器 - 提取全局物理场特征
        self.encoder = nn.Sequential(
            # 输入: (B, 4, 18, 34, 35) - 4个通道：[稀疏温度场，比热容, 热导率, 密度]
            nn.Conv3d(4, 32, 3, padding=1),  # 修改输入通道数为4
            nn.GroupNorm(num_groups=min(32, 32//4), num_channels=32),
            nn.GELU(),
            nn.Conv3d(32, 32, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, 32//4), num_channels=32),
            nn.GELU(),
            AttentionBlock3D(32),  # 在较高分辨率(18,34,35)添加注意力机制
            nn.MaxPool3d(2),  # → (9, 17, 17)
            
            # 添加残差块增加深度
            ResidualBlock3D(32, 64, stride=2),  # → (4, 8, 8)
            AttentionBlock3D(64),  # 在较高分辨率(4,8,8)添加注意力机制
            ResidualBlock3D(64, 64),
            ResidualBlock3D(64, 128, stride=2),  # → (2, 4, 4)
            ResidualBlock3D(128, 128),
            ResidualBlock3D(128, 256),  # → (2, 4, 4)
            
            # 全局平均池化前的局部特征提取
            nn.AdaptiveAvgPool3d((2, 4, 4)),  # → (2, 4, 4)
            ResidualBlock3D(256, 512),  # → (2, 4, 4)
            nn.AdaptiveAvgPool3d((1, 1, 1)),  # → (1, 1, 1)
            nn.Flatten()  # → (B, 512)
        )
        
        # 单一尺度特征提取分支 - 仅使用原始分辨率 (18, 34, 35)
        self.local_feature_extractor = nn.Sequential(
            nn.Conv3d(4, 32, 3, padding=1),  # 输入通道数改为4
            nn.GroupNorm(num_groups=min(32, 32//4), num_channels=32),
            nn.GELU(),
            AttentionBlock3D(32),  # 在原始分辨率添加注意力机制
        )  # 输出形状: (B, 32, 18, 34, 35)
        
        # 查询点特征编码器 (处理3维位置编码)
        self.query_encoder = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Linear(128, 256)
        )
        
        # 特征融合模块 - 融合全局特征、单一尺度局部特征和查询点特征
        self.feature_fusion = nn.Sequential(
            nn.Linear(800, 4096),  # 512 (全局特征) + 32 (单一尺度局部特征) + 256 (查询点特征) = 800
            nn.GELU(),
            nn.GroupNorm(num_groups=min(32, 4096//128), num_channels=4096),
            nn.Dropout(0.1),
            nn.Linear(4096, 2048),
            nn.GELU(),
            nn.GroupNorm(num_groups=min(32, 2048//128), num_channels=2048),
            nn.Dropout(0.1),
            nn.Linear(2048, 1024),
            nn.GELU(),
            nn.GroupNorm(num_groups=min(32, 1024//128), num_channels=1024),
            nn.Dropout(0.1),
        )
        
        # 输出头
        self.head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1)  # 输出温度值（缩小100倍后的值）
        )
              
        # 初始化权重
        self._initialize_weights()
  
    def forward(self, field, query_point):
        """
        前向传播
        
        Args:
            field: (B, 18, 34, 35, 4) 物理场张量，包含 [稀疏温度场，比热容, 热导率, 密度]
            query_point: (B, 3) 查询点坐标 (x_q, y_q, z_q) ∈ [0,1]
            
        Returns:
            predicted_temperature: (B, 1) 预测温度
        """
        # 调整field维度以适应3D CNN: (B, 4, 18, 34, 35)
        field = field.permute(0, 4, 1, 2, 3)
        
        # 提取全局特征
        global_features = self.encoder(field)  # (B, 512)
        
        # 提取单一尺度局部特征
        local_feat = self.local_feature_extractor(field)  # (B, 32, 18, 34, 35)
        
        # 获取批次大小
        B = field.size(0)
        
        # 将 query_point 映射到 grid_sample 坐标
        # query_point ∈ [0,1] → [-1,1]
        grid = query_point.clone()
        grid = grid * 2 - 1  # 转换到[-1,1]范围
        grid = grid.view(B, 1, 1, 1, 3)  # (B, 1, 1, 1, 3)
        
        # 在单一尺度局部特征图上采样
        local_feat_at_q = F.grid_sample(
            local_feat,
            grid,  # 直接使用grid，因为坐标范围已经适配
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        local_feat_at_q = local_feat_at_q.view(B, -1)  # (B, 32)
        
        # 编码查询点特征
        query_features = self.query_encoder(query_point)  # (B, 256)
        
        # 融合全局特征、单一尺度局部特征和查询点特征
        fused_features = torch.cat(
            [global_features, 
             local_feat_at_q, 
             query_features],
            dim=-1
        )  # (B, 512 + 32 + 256) = (B, 800)
        
        # 特征融合
        fused_features = self.feature_fusion(fused_features)  # (B, 800) -> (B, 1024)
        
        # 预测温度
        predicted_temperature = self.head(fused_features)  # (B, 1)
        
        return predicted_temperature

    def _initialize_weights(self):
        """
        初始化网络权重
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # 对线性层使用 Xavier 初始化
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv3d):
                # 对3D卷积层使用 Kaiming 初始化
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GroupNorm):
                # 对GroupNorm层初始化
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


def create_ablation_channel_model(**kwargs):
    """
    创建通道消融模型实例的工厂函数
    
    Returns:
        AblationChannelModel 实例
    """
    return AblationChannelModel(**kwargs)


def create_ablation_scale_model(**kwargs):
    """
    创建多尺度特征消融模型实例的工厂函数
    
    Returns:
        AblationScaleModel 实例
    """
    return AblationScaleModel(**kwargs)


if __name__ == "__main__":
    # 测试网络
    print("测试通道消融模型...")
    channel_model = AblationChannelModel()
    channel_model.train()  # 设置为训练模式以测试dropout等
    
    # 创建测试输入 - 仅包含稀疏温度场
    batch_size = 4
    field_channel = torch.randn(batch_size, 18, 34, 35, 1)  # (B, H, W, D, C) = (B, 18, 34, 35, 1)
    query_point = torch.rand(batch_size, 3)  # (B, 3) 归一化坐标 (x_q, y_q, z_q) ∈ [0,1]
    
    # 前向传播
    output_channel = channel_model(field_channel, query_point)
    
    print(f"通道消融模型 - 输入物理场张量形状: {field_channel.shape}")
    print(f"通道消融模型 - 输入查询点形状: {query_point.shape}")
    print(f"通道消融模型 - 输出温度预测形状: {output_channel.shape}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in channel_model.parameters())
    print(f"通道消融模型 - 总参数量: {total_params:,}")
    
    print("\n测试多尺度特征消融模型...")
    scale_model = AblationScaleModel()
    scale_model.train()  # 设置为训练模式以测试dropout等
    
    # 创建测试输入 - 包含4个通道：[稀疏温度场，比热容, 热导率, 密度]
    field_scale = torch.randn(batch_size, 18, 34, 35, 4)  # (B, H, W, D, C) = (B, 18, 34, 35, 4)
    query_point = torch.rand(batch_size, 3)  # (B, 3) 归一化坐标 (x_q, y_q, z_q) ∈ [0,1]
    
    # 前向传播
    output_scale = scale_model(field_scale, query_point)
    
    print(f"多尺度特征消融模型 - 输入物理场张量形状: {field_scale.shape}")
    print(f"多尺度特征消融模型 - 输入查询点形状: {query_point.shape}")
    print(f"多尺度特征消融模型 - 输出温度预测形状: {output_scale.shape}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in scale_model.parameters())
    print(f"多尺度特征消融模型 - 总参数量: {total_params:,}")