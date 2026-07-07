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


class TransientTemperatureQueryNetwork(nn.Module):
    """
    Transient Temperature Query Network (TTQN)
    PhysFormer-3D 增强版实现
    输入: 18×34×35×4 的物理场张量，包含 [比热容 cp, 热导率 k, 密度 ρ, 稀疏温度场]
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
        super(TransientTemperatureQueryNetwork, self).__init__()
        self.latent_dim = latent_dim
        self.fourier_dim = fourier_dim
        
        # 3D CNN 编码器 - 提取全局物理场特征
        self.encoder = nn.Sequential(
            # 输入: (B, 4, 18, 34, 35) - 仅4个通道：[比热容, 热导率, 密度, 稀疏温度场]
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
        
        # 局部特征提取分支 - 多尺度特征提取
        # 尺度1: 原始分辨率 (18, 34, 35)
        self.local_feature_extractor_scale1 = nn.Sequential(
            nn.Conv3d(4, 16, 3, padding=1),  # 输入通道数改为4
            nn.GroupNorm(num_groups=min(16, 16//4), num_channels=16),
            nn.GELU(),
            AttentionBlock3D(16),  # 在原始分辨率添加注意力机制
        )  # 输出形状: (B, 16, 18, 34, 35)
        
        # 尺度2: 降采样一次 (9, 17, 17)
        self.local_feature_extractor_scale2 = nn.Sequential(
            nn.Conv3d(4, 32, 3, padding=1),  # 输入通道数改为4
            nn.GroupNorm(num_groups=min(32, 32//4), num_channels=32),
            nn.GELU(),
            nn.MaxPool3d(2),  # → (9, 17, 17)
            AttentionBlock3D(32),  # 在中等分辨率添加注意力机制
            nn.Conv3d(32, 32, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, 32//4), num_channels=32),
            nn.GELU(),
        )  # 输出形状: (B, 32, 9, 17, 17)
        
        # 尺度3: 降采样两次 (4, 8, 8)
        self.local_feature_extractor_scale3 = nn.Sequential(
            nn.Conv3d(4, 64, 3, padding=1),  # 输入通道数改为4
            nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64),
            nn.GELU(),
            nn.MaxPool3d(2),  # → (9, 17, 17)
            ResidualBlock3D(64, 64, stride=2),  # → (4, 8, 8)
            AttentionBlock3D(64),  # 在较低分辨率添加注意力机制
            ResidualBlock3D(64, 64),
        )  # 输出形状: (B, 64, 4, 8, 8)
        
        # 查询点特征编码器 (处理3维位置编码)
        self.query_encoder = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Linear(128, 256)
        )
        
        # 特征融合模块 - 融合全局特征、多尺度局部特征和查询点特征
        self.feature_fusion = nn.Sequential(
            nn.Linear(880, 4096),  # 512 (全局特征) + 16+32+64 (多尺度局部特征) + 256 (查询点特征) = 880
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
            field: (B, 18, 34, 35, 4) 物理场张量，包含 [比热容, 热导率, 密度, 稀疏温度场]
            query_point: (B, 3) 查询点坐标 (x_q, y_q, z_q) ∈ [0,1]
            
        Returns:
            predicted_temperature: (B, 1) 预测温度
        """
        # 调整field维度以适应3D CNN: (B, 4, 18, 34, 35)
        field = field.permute(0, 4, 1, 2, 3)
        
        # 提取全局特征
        global_features = self.encoder(field)  # (B, 512)
        
        # 提取多尺度局部特征
        local_feat_scale1 = self.local_feature_extractor_scale1(field)  # (B, 16, 18, 34, 35)
        local_feat_scale2 = self.local_feature_extractor_scale2(field)  # (B, 32, 9, 17, 17)
        local_feat_scale3 = self.local_feature_extractor_scale3(field)  # (B, 64, 4, 8, 8)
        
        # 获取批次大小
        B = field.size(0)
        
        # 将 query_point 映射到 grid_sample 坐标
        # query_point ∈ [0,1] → [-1,1]
        grid = query_point.clone()
        grid = grid * 2 - 1  # 转换到[-1,1]范围
        grid = grid.view(B, 1, 1, 1, 3)  # (B, 1, 1, 1, 3)
        
        # 在多尺度局部特征图上采样
        # 尺度1采样: (B, 16, 1, 1, 1)
        local_feat_at_q_scale1 = F.grid_sample(
            local_feat_scale1,
            grid,  # 直接使用grid，因为坐标范围已经适配
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        local_feat_at_q_scale1 = local_feat_at_q_scale1.view(B, -1)  # (B, 16)
        
        # 尺度2采样: (B, 32, 1, 1, 1)
        local_feat_at_q_scale2 = F.grid_sample(
            local_feat_scale2,
            grid,  # 使用原始grid
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        local_feat_at_q_scale2 = local_feat_at_q_scale2.view(B, -1)  # (B, 32)
        
        # 尺度3采样: (B, 64, 1, 1, 1)
        local_feat_at_q_scale3 = F.grid_sample(
            local_feat_scale3,
            grid,  # 使用原始grid
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        local_feat_at_q_scale3 = local_feat_at_q_scale3.view(B, -1)  # (B, 64)
        
        # 编码查询点特征
        query_features = self.query_encoder(query_point)  # (B, 256)
        
        # 融合全局特征、多尺度局部特征和查询点特征
        fused_features = torch.cat(
            [global_features, 
             local_feat_at_q_scale1, 
             local_feat_at_q_scale2, 
             local_feat_at_q_scale3, 
             query_features],
            dim=-1
        )  # (B, 512 + 16 + 32 + 64 + 256) = (B, 820)
        
        # 特征融合
        fused_features = self.feature_fusion(fused_features)  # (B, 820) -> (B, 1024)
        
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

def create_model(**kwargs):
    """
    创建模型实例的工厂函数
    
    Returns:
        TransientTemperatureQueryNetwork 实例
    """
    return TransientTemperatureQueryNetwork(**kwargs)


if __name__ == "__main__":
    # 测试网络
    model = TransientTemperatureQueryNetwork()
    model.train()  # 设置为训练模式以测试dropout等
    
    # 创建测试输入 - 现在只有4个通道：[比热容, 热导率, 密度, 稀疏温度场]
    batch_size = 4
    field = torch.randn(batch_size, 18, 34, 35, 4)  # (B, H, W, D, C) = (B, 18, 34, 35, 4)
    query_point = torch.rand(batch_size, 3)  # (B, 3) 归一化坐标 (x_q, y_q, z_q) ∈ [0,1]
    
    # 前向传播
    output = model(field, query_point)
    
    print(f"输入物理场张量形状: {field.shape}")
    print(f"输入查询点形状: {query_point.shape}")
    print(f"输出温度预测形状: {output.shape}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")