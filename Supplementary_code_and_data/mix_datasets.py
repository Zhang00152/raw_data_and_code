import numpy as np
import os
from sklearn.model_selection import train_test_split


def mix_organ_and_regular_datasets(organ_data_path="./organ_labeled_data", 
                                  regular_data_path="./labeled_data_new",
                                  output_dir="./mixed_data_new",
                                  organ_split_ratio=0.025):
    """
    将器官数据集和常规数据集混合，并分割为训练集和验证集
    确保混合后的数据集保持 (N, 4, 18, 34, 35) 的格式
    
    参数:
    organ_data_path: 器官数据集路径
    regular_data_path: 常规数据集路径
    output_dir: 输出目录
    organ_split_ratio: 器官数据集中用于训练的比例
    """
    
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("正在加载器官数据集...")
    organ_labeled_data = np.load(os.path.join(organ_data_path, "labeled_data.npy"), allow_pickle=True)  # 添加allow_pickle=True
    organ_labels = np.load(os.path.join(organ_data_path, "labels.npy"), allow_pickle=True)  # 添加allow_pickle=True
    organ_coordinates = np.load(os.path.join(organ_data_path, "coordinates.npy"), allow_pickle=True)  # 添加allow_pickle=True
    
    print(f"器官数据集形状:")
    print(f"  labeled_data: {organ_labeled_data.shape}")
    print(f"  labels: {organ_labels.shape}")
    print(f"  coordinates: {organ_coordinates.shape}")
    
    print("正在加载常规数据集...")
    regular_labeled_data = np.load(os.path.join(regular_data_path, "labeled_data.npy"), allow_pickle=True)  # 添加allow_pickle=True
    regular_labels = np.load(os.path.join(regular_data_path, "labels.npy"), allow_pickle=True)  # 添加allow_pickle=True
    regular_coordinates = np.load(os.path.join(regular_data_path, "coordinates.npy"), allow_pickle=True)  # 添加allow_pickle=True
    
    print(f"常规数据集形状:")
    print(f"  labeled_data: {regular_labeled_data.shape}")
    print(f"  labels: {regular_labels.shape}")
    print(f"  coordinates: {regular_coordinates.shape}")
    
    # 检查数据维度是否兼容
    if organ_labeled_data.shape[1:] != regular_labeled_data.shape[1:]:
        print("错误: 数据维度不匹配，无法混合数据集")
        print(f"器官数据维度: {organ_labeled_data.shape[1:]}")
        print(f"常规数据维度: {regular_labeled_data.shape[1:]}")
        return
    
    # 确保数据维度是 (4, 18, 34, 35)
    expected_shape = (4, 18, 34, 35)
    if organ_labeled_data.shape[1:] != expected_shape or regular_labeled_data.shape[1:] != expected_shape:
        print(f"错误: 数据维度不符合预期 (4, 18, 34, 35)")
        print(f"器官数据实际维度: {organ_labeled_data.shape[1:]}")
        print(f"常规数据实际维度: {regular_labeled_data.shape[1:]}")
        return
    
    # 将器官数据集按比例分割为训练集和验证集
    organ_total_samples = organ_labeled_data.shape[0]
    organ_indices = np.arange(organ_total_samples)
    organ_train_idx, organ_val_idx = train_test_split(
        organ_indices,
        test_size=1-organ_split_ratio, 
        random_state=42
    )
    
    print(f"器官训练集大小: {len(organ_train_idx)}")
    print(f"器官验证集大小: {len(organ_val_idx)}")
    print(f"常规训练集大小: {regular_labeled_data.shape[0]}")
    
    # 创建输出目录
    train_output_dir = os.path.join(output_dir, "train_data")
    val_output_dir = os.path.join(output_dir, "val_data")
    
    if not os.path.exists(train_output_dir):
        os.makedirs(train_output_dir)
    if not os.path.exists(val_output_dir):
        os.makedirs(val_output_dir)
    
    # 混合训练集：器官训练数据 + 全部常规数据
    combined_train_size = len(organ_train_idx) + regular_labeled_data.shape[0]
    print(f"混合训练集总大小: {combined_train_size}")
    
    # 创建完整的训练数据集
    combined_train_data = np.empty((combined_train_size,) + expected_shape, dtype=np.float32)
    combined_train_labels = np.empty((combined_train_size, 1), dtype=np.float32)
    combined_train_coords = np.empty((combined_train_size, 3), dtype=np.float32)
    
    # 复制器官训练数据
    for i, idx in enumerate(organ_train_idx):
        combined_train_data[i] = organ_labeled_data[idx]
        combined_train_labels[i] = organ_labels[idx]
        combined_train_coords[i] = organ_coordinates[idx]
    
    # 复制常规数据
    start_idx = len(organ_train_idx)
    for i in range(regular_labeled_data.shape[0]):
        combined_train_data[start_idx + i] = regular_labeled_data[i]
        combined_train_labels[start_idx + i] = regular_labels[i]
        combined_train_coords[start_idx + i] = regular_coordinates[i]
    
    # 打乱训练集
    print("正在打乱训练集...")
    shuffle_idx = np.random.permutation(combined_train_size)
    combined_train_data = combined_train_data[shuffle_idx]
    combined_train_labels = combined_train_labels[shuffle_idx]
    combined_train_coords = combined_train_coords[shuffle_idx]
    
    # 保存训练集
    print("正在保存训练集...")
    np.save(os.path.join(train_output_dir, "labeled_data.npy"), combined_train_data)
    np.save(os.path.join(train_output_dir, "labels.npy"), combined_train_labels)
    np.save(os.path.join(train_output_dir, "coordinates.npy"), combined_train_coords)
    
    # 创建验证集：仅器官验证数据
    combined_val_size = len(organ_val_idx)
    print(f"验证集大小: {combined_val_size}")
    
    combined_val_data = np.empty((combined_val_size,) + expected_shape, dtype=np.float32)
    combined_val_labels = np.empty((combined_val_size, 1), dtype=np.float32)
    combined_val_coords = np.empty((combined_val_size, 3), dtype=np.float32)
    
    # 复制器官验证数据
    for i, idx in enumerate(organ_val_idx):
        combined_val_data[i] = organ_labeled_data[idx]
        combined_val_labels[i] = organ_labels[idx]
        combined_val_coords[i] = organ_coordinates[idx]
    
    # 保存验证集
    print("正在保存验证集...")
    np.save(os.path.join(val_output_dir, "labeled_data.npy"), combined_val_data)
    np.save(os.path.join(val_output_dir, "labels.npy"), combined_val_labels)
    np.save(os.path.join(val_output_dir, "coordinates.npy"), combined_val_coords)
    
    print(f"混合数据集创建完成!")
    print(f"训练集已保存到: {train_output_dir}")
    print(f"验证集已保存到: {val_output_dir}")
    print(f"训练集形状: {combined_train_data.shape}")
    print(f"验证集形状: {combined_val_data.shape}")


if __name__ == "__main__":
    # 设置随机种子以确保结果可复现
    np.random.seed(42)
    
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    organ_data_path = os.path.join(current_dir, "organ_labeled_data")
    regular_data_path = os.path.join(current_dir, "labeled_data_new")
    output_dir = os.path.join(current_dir, "mixed_data_new")
    
    # 混合数据集
    try:
        mix_organ_and_regular_datasets(
            organ_data_path=organ_data_path,
            regular_data_path=regular_data_path,
            output_dir=output_dir
        )
    except Exception as e:
        print(f"混合数据集时出错: {e}")