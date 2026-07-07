import numpy as np
import pandas as pd
import os

def load_excel_data(file_path):
    """
    加载Excel数据文件
    
    参数:
    file_path: Excel文件路径
    
    返回:
    DataFrame: 包含xyz坐标和80分钟数据的DataFrame
    """
    # 读取Excel文件
    df = pd.read_excel(file_path, header=None)
    return df

def process_single_dataset(T_file, Cp_file, kappa_file, rho_file, output_dir='./processed_data'):
    """
    将四个Excel文件处理成4通道的18*34*35矩阵数据
    
    参数:
    T_file: 温度数据文件路径
    Cp_file: 比热容数据文件路径
    kappa_file: 热导率数据文件路径
    rho_file: 密度数据文件路径
    output_dir: 输出目录路径
    
    返回:
    processed_data: 包含80个时间点的4通道数据数组，形状为(80, 4, 18, 34, 35)
    """
    
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 加载数据
    T_df = load_excel_data(T_file)
    Cp_df = load_excel_data(Cp_file)
    kappa_df = load_excel_data(kappa_file)
    rho_df = load_excel_data(rho_file)
    
    # 检查数据维度，确保有足够的列数
    min_cols = min(T_df.shape[1], Cp_df.shape[1], kappa_df.shape[1], rho_df.shape[1])
    max_available_time_points = min_cols - 4  # 减去前3列xyz坐标和第4列开始的时间数据
    
    if max_available_time_points <= 0:
        raise ValueError(f"数据文件没有足够的时间点列，最少需要4列（xyz坐标+至少1个时间点），但只有{min_cols}列")
    
    print(f"检测到最多可用时间点: {max_available_time_points}")
    
    # 初始化矩阵维度
    x_size, y_size, z_size = 18, 34, 35
    
    # 根据实际可用时间点数调整处理
    actual_time_points = min(max_available_time_points, 90)
    print(f"将处理 {actual_time_points} 个时间点")
    
    # 创建存储所有时间点数据的数组
    # 形状: (时间点, 通道, x, y, z)
    # 通道定义: [温度场, 比热容, 热导率, 密度]
    processed_data = np.zeros((actual_time_points, 4, x_size, y_size, z_size))
    
    # 检查数据总长度是否符合预期的3D矩阵大小
    total_elements = x_size * y_size * z_size
    if T_df.shape[0] != total_elements:
        print(f"警告: 数据行数 ({T_df.shape[0]}) 与预期的3D矩阵大小 ({total_elements}) 不符")
        print(f"实际数据大小: {T_df.shape}")
        # 尝试从文件名或数据中推断正确的维度
        possible_dims = []
        for i in range(1, int(total_elements**0.5)+1):
            if total_elements % i == 0:
                j = total_elements // i
                possible_dims.append((i, j))
        
        print("可能的2D维度组合:", possible_dims[:10])  # 显示前10种可能
        raise ValueError(f"数据维度不匹配，期望 {total_elements} 行，实际 {T_df.shape[0]} 行")
    
    # 处理每个时间点的数据
    for t in range(actual_time_points):
        # 提取当前时间点的数据 (第3列之后是数据列，所以是第 3+t 列)
        T_t = T_df.iloc[:, 3+t].values
        Cp_t = Cp_df.iloc[:, 3+t].values
        kappa_t = kappa_df.iloc[:, 3+t].values
        rho_t = rho_df.iloc[:, 3+t].values
        
        # 重塑为3D矩阵
        T_matrix = T_t.reshape(x_size, y_size, z_size)
        Cp_matrix = Cp_t.reshape(x_size, y_size, z_size)
        kappa_matrix = kappa_t.reshape(x_size, y_size, z_size)
        rho_matrix = rho_t.reshape(x_size, y_size, z_size)
        
        # 存储到结果数组中
        processed_data[t, 0, :, :, :] = T_matrix          # 温度场
        processed_data[t, 1, :, :, :] = Cp_matrix        # 比热容
        processed_data[t, 2, :, :, :] = kappa_matrix     # 热导率
        processed_data[t, 3, :, :, :] = rho_matrix       # 密度
        
        # 可选：保存每个时间点的数据为单独的.npy文件
        np.save(f'{output_dir}/time_{t:03d}.npy', processed_data[t])
        
        print(f"已处理时间点 {t+1}/{actual_time_points}")
    
    # 保存完整数据集
    np.save(f'{output_dir}/full_dataset.npy', processed_data)
    
    print(f"数据处理完成！")
    print(f"数据形状: {processed_data.shape}")
    print(f"已保存到目录: {output_dir}")
    
    return processed_data


def process_all_datasets(root_dir='./predictv3', output_base_dir='./processed_datasets'):
    """
    遍历newdata文件夹下的所有子文件夹，处理所有数据集
    
    参数:
    root_dir: 包含所有数据集的根目录
    output_base_dir: 处理后数据的输出根目录
    """
    # 创建输出根目录
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)
    
    # 遍历所有子目录
    dataset_count = 0
    for root, dirs, files in os.walk(root_dir):
        # 检查当前目录是否包含完整的数据集（Cp, T, kappa, rho文件）
        cp_files = [f for f in files if f.endswith('Cp.xls')]
        t_files = [f for f in files if f.endswith('T.xls')]
        kappa_files = [f for f in files if f.endswith('kappa.xls')]
        rho_files = [f for f in files if f.endswith('rho.xls')]
        
        # 如果当前目录包含完整的数据集
        if cp_files and t_files and kappa_files and rho_files:
            # 获取数据集编号
            dataset_id = os.path.basename(root)
            parent_dir = os.path.basename(os.path.dirname(root))
            unique_id = f"{parent_dir}_{dataset_id}"
            
            print(f"处理数据集: {unique_id}")
            
            # 构建文件路径
            cp_file = os.path.join(root, cp_files[0])
            t_file = os.path.join(root, t_files[0])
            kappa_file = os.path.join(root, kappa_files[0])
            rho_file = os.path.join(root, rho_files[0])
            
            # 创建输出目录
            output_dir = os.path.join(output_base_dir, unique_id)
            
            # 处理数据集
            try:
                process_single_dataset(t_file, cp_file, kappa_file, rho_file, output_dir)
                dataset_count += 1
            except Exception as e:
                print(f"处理数据集 {unique_id} 时出错: {e}")
    
    print(f"总共处理了 {dataset_count} 个数据集")


if __name__ == "__main__":
    # 定义文件路径
    base_path = os.path.dirname(os.path.abspath(__file__))
    
    # 处理所有数据集
    process_all_datasets(os.path.join(base_path, "predictv3"), os.path.join(base_path, "processed_datasets"))