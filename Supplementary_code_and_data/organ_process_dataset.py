import numpy as np
import pandas as pd
import random
import os
import matplotlib.pyplot as plt
import math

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

def process_single_organ_dataset(T_file, Cp_file, kappa_file, rho_file, output_dir='./processed_organ_data'):
    """
    将四个Excel文件处理成4通道的3D矩阵数据，同时处理器官标识列
    
    参数:
    T_file: 温度数据文件路径（包含器官标识列）
    Cp_file: 比热容数据文件路径
    kappa_file: 热导率数据文件路径
    rho_file: 密度数据文件路径
    output_dir: 输出目录路径
    
    返回:
    processed_data: 包含时间点的4通道数据数组
    organ_mask: 器官标识矩阵，1表示器官内，0表示器官外
    """
    
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 加载数据
    T_df = load_excel_data(T_file)
    Cp_df = load_excel_data(Cp_file)
    kappa_df = load_excel_data(kappa_file)
    rho_df = load_excel_data(rho_file)
    
    # 检查数据形状
    print(f"T文件形状: {T_df.shape}")
    
    # 获取实际数据尺寸
    total_points = T_df.shape[0] - 1  # 减去标题行
    time_points = T_df.shape[1] - 4   # 减去xyz坐标和器官标识列
    
    # 获取器官标识 (第4列，索引为3)，跳过标题行
    organ_mask_raw = T_df.iloc[1:, 3].values  # 第4列是器官标识，跳过标题行
    
    # 从第一行获取维度信息
    x_coords = T_df.iloc[1:, 0].astype(int)
    y_coords = T_df.iloc[1:, 1].astype(int)
    z_coords = T_df.iloc[1:, 2].astype(int)
    
    # 计算实际的x, y, z维度
    x_size = x_coords.max() + 1
    y_size = y_coords.max() + 1
    z_size = z_coords.max() + 1
    
    print(f"数据维度: ({x_size}, {y_size}, {z_size}), 时间点: {time_points}, 总点数: {total_points}")
    
    # 创建3D空间的器官标识矩阵
    organ_mask = np.zeros((x_size, y_size, z_size))
    for i in range(total_points):
        x, y, z = int(x_coords.iloc[i]), int(y_coords.iloc[i]), int(z_coords.iloc[i])
        organ_mask[x, y, z] = organ_mask_raw[i]
    
    # 创建存储所有时间点数据的数组
    # 形状: (时间点, 通道, x, y, z)
    # 通道定义: [温度场, 比热容, 热导率, 密度]
    processed_data = np.zeros((time_points, 4, x_size, y_size, z_size))
    
    # 处理每个时间点的数据
    for t in range(time_points):
        # 提取当前时间点的数据 (从第5列开始，索引为4，跳过标题行)
        T_t = T_df.iloc[1:, 4+t].values  # 温度场
        Cp_t = Cp_df.iloc[1:, 4+t].values  # 比热容
        kappa_t = kappa_df.iloc[1:, 4+t].values  # 热导率
        rho_t = rho_df.iloc[1:, 4+t].values  # 密度
        
        # 创建当前时间点的3D数据矩阵
        T_matrix = np.zeros((x_size, y_size, z_size))
        Cp_matrix = np.zeros((x_size, y_size, z_size))
        kappa_matrix = np.zeros((x_size, y_size, z_size))
        rho_matrix = np.zeros((x_size, y_size, z_size))
        
        # 填充3D数据矩阵
        n_filtered_temperature = 0  # 统计被过滤的异常温度点数
        for i in range(total_points):
            x, y, z = int(x_coords.iloc[i]), int(y_coords.iloc[i]), int(z_coords.iloc[i])
            # 添加数据验证，过滤异常值
            t_val = T_t[i]
            cp_val = Cp_t[i]
            kappa_val = kappa_t[i]
            rho_val = rho_t[i]

            # 检查是否为异常值或缺失值
            if not np.isfinite(t_val) or abs(t_val) > 1e6:
                t_val = 0  # 设为0或某个默认值
            if not np.isfinite(cp_val) or abs(cp_val) > 1e6:
                cp_val = 0
            if not np.isfinite(kappa_val) or abs(kappa_val) > 1e6:
                kappa_val = 0
            if not np.isfinite(rho_val) or abs(rho_val) > 1e6:
                rho_val = 0

            # 剔除温度不在有效范围 [-125°C, 30°C] 内的异常值
            if t_val < -125.0 or t_val > 30.0:
                t_val = 0
                n_filtered_temperature += 1

            T_matrix[x, y, z] = t_val
            Cp_matrix[x, y, z] = cp_val
            kappa_matrix[x, y, z] = kappa_val
            rho_matrix[x, y, z] = rho_val

        if n_filtered_temperature > 0:
            print(f"  [过滤] 时间点 {t+1}: 剔除 {n_filtered_temperature} 个异常温度值 "
                  f"(范围外: <-125°C 或 >30°C, 已替换为0)")
        
        # 存储到结果数组中
        processed_data[t, 0, :, :, :] = T_matrix          # 稀疏温度场（重要：不是完整温度场）
        processed_data[t, 1, :, :, :] = Cp_matrix        # 比热容
        processed_data[t, 2, :, :, :] = kappa_matrix     # 热导率
        processed_data[t, 3, :, :, :] = rho_matrix       # 密度
        
        # 可选：保存每个时间点的数据为单独的.npy文件
        np.save(f'{output_dir}/time_{t:03d}.npy', processed_data[t])
        
        print(f"已处理时间点 {t+1}/{time_points}")
    
    # 保存完整数据集
    np.save(f'{output_dir}/full_organ_dataset.npy', processed_data)
    
    # 保存器官标识
    np.save(f'{output_dir}/organ_mask.npy', organ_mask)
    
    print(f"器官数据处理完成！")
    print(f"数据形状: {processed_data.shape}")
    print(f"器官标识形状: {organ_mask.shape}")
    print(f"已保存到目录: {output_dir}")
    
    return processed_data, organ_mask


def process_all_organ_datasets(root_dir='./expriment', output_base_dir='./processed_organ_datasets'):
    """
    遍历器官数据文件夹下的所有子文件夹，处理所有器官数据集
    
    参数:
    root_dir: 包含所有器官数据集的根目录
    output_base_dir: 处理后数据的输出根目录
    """
    # 创建输出根目录
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)
    
    # 遍历所有子目录
    dataset_count = 0
    for root, dirs, files in os.walk(root_dir):
        # 检查当前目录是否包含完整的数据集（cp, t, kappa, rho文件）
        cp_files = [f for f in files if f.lower().startswith('cp') and f.lower().endswith('.xlsx')]
        t_files = [f for f in files if f.lower().startswith('t') and f.lower().endswith('.xlsx')]
        kappa_files = [f for f in files if f.lower().startswith('kappa') and f.lower().endswith('.xlsx')]
        rho_files = [f for f in files if f.lower().startswith('rho') and f.lower().endswith('.xlsx')]
        
        # 如果当前目录包含完整的数据集
        if cp_files and t_files and kappa_files and rho_files:
            # 获取数据集编号
            dataset_id = os.path.basename(root)
            
            # 从目录名提取器官类型
            organ_type = ""
            if dataset_id.lower().startswith('liver'):
                organ_type = 'liver'
            elif dataset_id.lower().startswith('kidney'):
                organ_type = 'kidney'
            elif dataset_id.lower().startswith('heart'):
                organ_type = 'heart'
            else:
                # 如果没有匹配到特定器官类型，使用默认名称
                organ_type = 'other'
            
            print(f"处理器官数据集: {dataset_id}, 器官类型: {organ_type}")
            
            # 构建文件路径
            cp_file = os.path.join(root, cp_files[0])
            t_file = os.path.join(root, t_files[0])
            kappa_file = os.path.join(root, kappa_files[0])
            rho_file = os.path.join(root, rho_files[0])
            
            # 创建按器官类型分类的输出目录
            organ_output_dir = os.path.join(output_base_dir, organ_type)
            if not os.path.exists(organ_output_dir):
                os.makedirs(organ_output_dir)
            
            # 使用原目录名作为子目录名
            output_dir = os.path.join(organ_output_dir, dataset_id)
            
            # 处理数据集
            try:
                process_single_organ_dataset(t_file, cp_file, kappa_file, rho_file, output_dir)
                dataset_count += 1
            except Exception as e:
                print(f"处理器官数据集 {dataset_id} 时出错: {e}")
    
    print(f"总共处理了 {dataset_count} 个器官数据集")


def find_points_with_data_and_labels(temp_field, organ_mask):
    """
    根据温度值是否为0和器官标识来查找有数据的点
    器官内点(值为1)作为标签，器官外点(值为0)作为输入，且只考虑温度非0的点
    
    参数:
    temp_field: 温度场数据 (18, 34, 35)
    organ_mask: 器官标识矩阵 (18, 34, 35)，1表示器官内，0表示器官外
    
    返回:
    data_points: 有数据的点的坐标列表 [(x, y, z), ...]
    label_points: 作为标签的点（器官内且有数据）的坐标列表
    input_points: 作为输入的点（器官外且有数据）的坐标列表
    """
    data_points = []
    label_points = []
    input_points = []
    
    x_size, y_size, z_size = temp_field.shape
    
    for x in range(x_size):
        for y in range(y_size):
            for z in range(z_size):
                # 只考虑温度非0的点（有数据的点）
                if temp_field[x, y, z] != 0:
                    data_points.append((x, y, z))
                    
                    # 根据器官标识判断是输入还是标签
                    if organ_mask[x, y, z] == 1:
                        label_points.append((x, y, z))
                    else:
                        input_points.append((x, y, z))
    
    return data_points, label_points, input_points


def create_organ_labeled_dataset_by_type(organ_type, processed_organ_datasets_dir="./processed_organ_datasets", 
                                       output_dir_suffix="", split_by_time=False):
    """
    处理特定类型的器官数据集，创建用于训练的带标签数据集
    
    参数:
    organ_type: 器官类型 ('liver', 'kidney', 'heart', 'other')
    processed_organ_datasets_dir: 已处理器官数据集的根目录
    output_dir_suffix: 输出目录的后缀
    split_by_time: 是否按时间点分开存储数据集
    
    返回:
    labeled_data: 带标签的数据集
    labels: 对应的标签（仅温度值）
    coordinates: 对应的坐标（用于预测位置）
    """
    organ_dir = os.path.join(processed_organ_datasets_dir, organ_type)
    
    # 检查器官类型目录是否存在
    if not os.path.exists(organ_dir):
        print(f"警告: 器官类型目录不存在: {organ_dir}")
        return None, None, None
    
    # 获取该器官类型的所有数据集
    dataset_folders = [f for f in os.listdir(organ_dir) 
                       if os.path.isdir(os.path.join(organ_dir, f))]
    
    if not dataset_folders:
        print(f"警告: 在 {organ_dir} 中未找到任何数据集文件夹")
        return None, None, None
    
    print(f"找到 {len(dataset_folders)} 个{organ_type}数据集")
    
    if split_by_time:
        print(f"将以时间点分开模式处理{organ_type}数据集")
        return _create_split_dataset_by_time(organ_type, organ_dir, dataset_folders, output_dir_suffix)
    
    # 预估总样本数和确定数据维度
    total_samples = 0
    x_size, y_size, z_size = None, None, None
    
    for folder in dataset_folders:
        full_dataset_path = os.path.join(organ_dir, folder, "full_organ_dataset.npy")
        organ_mask_path = os.path.join(organ_dir, folder, "organ_mask.npy")
        
        if os.path.exists(full_dataset_path) and os.path.exists(organ_mask_path):
            full_data = np.load(full_dataset_path)
            organ_mask = np.load(organ_mask_path)
            
            # 确定数据维度（仅第一次）
            if x_size is None:
                x_size, y_size, z_size = organ_mask.shape
            
            # 估算样本数，基于所有时间点的数据
            for t in range(full_data.shape[0]):
                _, label_points, input_points = find_points_with_data_and_labels(
                    full_data[t, 0, :, :, :], organ_mask
                )
                
                # 每个时间点的样本数是器官内外有数据的点的总数
                total_samples += len(label_points) + len(input_points)
    
    print(f"预计生成 {total_samples} 个{organ_type}样本")
    print(f"数据维度: ({x_size}, {y_size}, {z_size})")
    
    # 创建输出目录
    output_base_dir = f"./organ_labeled_data_{organ_type}{output_dir_suffix}"
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)
    
    # 创建内存映射数组
    labeled_data_temp = np.memmap(os.path.join(output_base_dir, "temp_labeled_data.npy"), 
                                  dtype='float32', mode='w+', 
                                  shape=(total_samples, 4, x_size, y_size, z_size))
    labels_temp = np.memmap(os.path.join(output_base_dir, "temp_labels.npy"), 
                            dtype='float32', mode='w+', 
                            shape=(total_samples, 1))  # [temp] - 只保存温度值
    coordinates_temp = np.memmap(os.path.join(output_base_dir, "temp_coordinates.npy"), 
                                 dtype='float32', mode='w+', 
                                 shape=(total_samples, 3))  # [x, y, z]
    
    # 处理每个数据集
    current_idx = 0
    for folder in dataset_folders:
        full_dataset_path = os.path.join(organ_dir, folder, "full_organ_dataset.npy")
        organ_mask_path = os.path.join(organ_dir, folder, "organ_mask.npy")
        
        # 检查数据集文件是否存在
        if not os.path.exists(full_dataset_path) or not os.path.exists(organ_mask_path):
            print(f"警告: 器官数据集文件不存在 {full_dataset_path} 或 {organ_mask_path}，跳过...")
            continue
        
        # 加载数据集和器官标识
        full_data = np.load(full_dataset_path)  # 形状: (时间点数, 4, x, y, z)
        organ_mask = np.load(organ_mask_path)  # 形状: (x, y, z)
        
        print(f"数据集 {folder}: 开始处理时间点...")
        
        # 对于每个时间点，我们都需要获取有数据的点
        for t in range(full_data.shape[0]):  # 时间点数
            # 获取当前时间点的稀疏温度场数据
            sparse_temp_field = full_data[t, 0, :, :, :]  # 形状: (x, y, z) - 通道0是稀疏温度场
            
            # 根据温度值和器官标识获取输入和标签点
            _, label_points, input_points = find_points_with_data_and_labels(sparse_temp_field, organ_mask)
            
            # 为每个标签点创建样本（完整数据作为输入，该点坐标和温度作为标签）
            for x, y, z in label_points:
                # 获取目标点的温度值
                target_temp = sparse_temp_field[x, y, z]
                
                # 创建样本数据 - 关键步骤：防止数据泄露
                # 1. 复制当前时间步的完整4通道数据
                sample_data = full_data[t, :, :, :, :].copy()
                
                # 2. 在输入数据中遮蔽目标点的温度值（数据防泄漏的关键）
                #    即使是器官内点，在输入字段中也必须被遮蔽
                sample_data[0, x, y, z] = 0  # 将目标位置的温度设为0
                
                # 存储到内存映射文件
                labeled_data_temp[current_idx] = sample_data
                labels_temp[current_idx] = [target_temp]  # 只保存温度值作为标签
                coordinates_temp[current_idx] = [x, y, z]  # 记录该样本对应的标签点坐标
                
                current_idx += 1
            
            # 为每个输入点创建样本（完整数据作为输入，该点坐标和温度作为标签）
            for x, y, z in input_points:
                # 获取目标点的温度值
                target_temp = sparse_temp_field[x, y, z]
                
                # 创建样本数据 - 关键步骤：防止数据泄露
                # 1. 复制当前时间步的完整4通道数据
                sample_data = full_data[t, :, :, :, :].copy()
                
                # 2. 在输入数据中遮蔽目标点的温度值（数据防泄漏的关键）
                #    即使是器官外点，在输入字段中也必须被遮蔽
                sample_data[0, x, y, z] = 0  # 将目标位置的温度设为0
                
                # 存储到内存映射文件
                labeled_data_temp[current_idx] = sample_data
                labels_temp[current_idx] = [target_temp]  # 只保存温度值作为标签
                coordinates_temp[current_idx] = [x, y, z]  # 记录该样本对应的输入点坐标
                
                current_idx += 1
    
    print(f"总共生成 {current_idx} 个{organ_type}样本")
    
    # 对物理属性进行缩放以改善模型收敛性
    # 通道0: 完整温度场 缩小100倍
    labeled_data_temp[:current_idx, 0, :, :, :] /= 100.0
    
    # 通道1: 比热容 Cp 缩小1000倍
    labeled_data_temp[:current_idx, 1, :, :, :] /= 1000.0
    
    # 通道2: 热导率 kappa 缩小100倍
    labeled_data_temp[:current_idx, 2, :, :, :] /= 100.0
    
    # 通道3: 密度 rho 缩小10000倍
    labeled_data_temp[:current_idx, 3, :, :, :] /= 10000.0
    
    # 对标签中的温度值也进行缩放（与通道0相同的缩放比例）
    labels_temp[:current_idx, 0] /= 100.0  # 标签中的温度值缩小100倍
    
    # 直接使用内存映射的数据（截取到实际大小）
    labeled_data_final = labeled_data_temp[:current_idx]
    labels_final = labels_temp[:current_idx]
    coordinates_final = coordinates_temp[:current_idx]
    
    # 验证输出形状
    assert labeled_data_final.shape[0] == labels_final.shape[0], f"{organ_type}数据和标签的样本数量不匹配"
    assert labeled_data_final.shape[0] == coordinates_final.shape[0], f"{organ_type}数据和坐标的样本数量不匹配"
    assert labeled_data_final.shape[1:] == (4, x_size, y_size, z_size), f"{organ_type}数据形状不符合预期"
    assert labels_final.shape[1] == 1, f"{organ_type}标签形状不符合预期"
    assert coordinates_final.shape[1] == 3, f"{organ_type}坐标形状不符合预期"
    
    # 保存数据、标签和坐标 - 现在每个器官类型只保存一个文件
    np.save(os.path.join(output_base_dir, "labeled_data.npy"), labeled_data_final)
    np.save(os.path.join(output_base_dir, "labels.npy"), labels_final)
    np.save(os.path.join(output_base_dir, "coordinates.npy"), coordinates_final)
    
    # 删除临时文件
    os.remove(os.path.join(output_base_dir, "temp_labeled_data.npy"))
    os.remove(os.path.join(output_base_dir, "temp_labels.npy"))
    os.remove(os.path.join(output_base_dir, "temp_coordinates.npy"))
    
    print(f"{organ_type}数据集创建完成！")
    print(f"数据形状: {labeled_data_final.shape}")
    print(f"标签形状: {labels_final.shape}")
    print(f"坐标形状: {coordinates_final.shape}")
    print(f"已保存到目录: {output_base_dir}")
    
    return labeled_data_final, labels_final, coordinates_final


def _create_split_dataset_by_time(organ_type, organ_dir, dataset_folders, output_dir_suffix):
    """
    按时间点分开存储数据集的内部函数
    
    参数:
    organ_type: 器官类型
    organ_dir: 器官数据目录
    dataset_folders: 数据集文件夹列表
    output_dir_suffix: 输出目录后缀
    
    返回:
    None
    """
    output_base_dir = f"./organ_labeled_data_{organ_type}_split{output_dir_suffix}"
    if not os.path.exists(output_base_dir):
        os.makedirs(output_dir)
    
    print(f"按时间点分开存储模式输出目录: {output_base_dir}")
    
    # 遍历每个数据集
    for folder in dataset_folders:
        full_dataset_path = os.path.join(organ_dir, folder, "full_organ_dataset.npy")
        organ_mask_path = os.path.join(organ_dir, folder, "organ_mask.npy")
        
        # 检查数据集文件是否存在
        if not os.path.exists(full_dataset_path) or not os.path.exists(organ_mask_path):
            print(f"警告: 器官数据集文件不存在 {full_dataset_path} 或 {organ_mask_path}，跳过...")
            continue
        
        # 加载数据集和器官标识
        full_data = np.load(full_dataset_path)  # 形状: (时间点数, 4, x, y, z)
        organ_mask = np.load(organ_mask_path)  # 形状: (x, y, z)
        
        print(f"数据集 {folder}: 开始按时间点处理...")
        
        # 为每个时间点创建独立的数据集
        for t in range(full_data.shape[0]):  # 时间点数
            print(f"处理时间点 {t+1}/{full_data.shape[0]} for {folder}")
            
            # 获取当前时间点的稀疏温度场数据
            sparse_temp_field = full_data[t, 0, :, :, :]  # 形状: (x, y, z) - 通道0是稀疏温度场
            
            # 根据温度值和器官标识获取输入和标签点
            _, label_points, input_points = find_points_with_data_and_labels(sparse_temp_field, organ_mask)
            
            # 计算当前时间点的样本数
            total_samples_for_time = len(label_points) + len(input_points)
            x_size, y_size, z_size = organ_mask.shape
            
            # 创建当前时间点的数据数组
            labeled_data_time = np.zeros((total_samples_for_time, 4, x_size, y_size, z_size))
            labels_time = np.zeros((total_samples_for_time, 1))  # [temp] - 只保存温度值
            coordinates_time = np.zeros((total_samples_for_time, 3))  # [x, y, z]
            
            current_idx = 0
            
            # 为每个标签点创建样本
            for x, y, z in label_points:
                # 获取目标点的温度值
                target_temp = sparse_temp_field[x, y, z]
                
                # 创建样本数据 - 关键步骤：防止数据泄露
                # 1. 复制当前时间步的完整4通道数据
                sample_data = full_data[t, :, :, :, :].copy()
                
                # 2. 在输入数据中遮蔽目标点的温度值（数据防泄漏的关键）
                sample_data[0, x, y, z] = 0  # 将目标位置的温度设为0
                
                # 存储到当前时间点的数组
                labeled_data_time[current_idx] = sample_data
                labels_time[current_idx] = [target_temp]  # 只保存温度值作为标签
                coordinates_time[current_idx] = [x, y, z]  # 记录该样本对应的标签点坐标
                
                current_idx += 1
            
            # 为每个输入点创建样本
            for x, y, z in input_points:
                # 获取目标点的温度值
                target_temp = sparse_temp_field[x, y, z]
                
                # 创建样本数据 - 关键步骤：防止数据泄露
                # 1. 复制当前时间步的完整4通道数据
                sample_data = full_data[t, :, :, :, :].copy()
                
                # 2. 在输入数据中遮蔽目标点的温度值（数据防泄漏的关键）
                sample_data[0, x, y, z] = 0  # 将目标位置的温度设为0
                
                # 存储到当前时间点的数组
                labeled_data_time[current_idx] = sample_data
                labels_time[current_idx] = [target_temp]  # 只保存温度值作为标签
                coordinates_time[current_idx] = [x, y, z]  # 记录该样本对应的输入点坐标
                
                current_idx += 1
            
            # 对物理属性进行缩放以改善模型收敛性
            # 通道0: 完整温度场 缩小100倍
            labeled_data_time[:, 0, :, :, :] /= 100.0
            
            # 通道1: 比热容 Cp 缩小1000倍
            labeled_data_time[:, 1, :, :, :] /= 1000.0
            
            # 通道2: 热导率 kappa 缩小100倍
            labeled_data_time[:, 2, :, :, :] /= 100.0
            
            # 通道3: 密度 rho 缩小10000倍
            labeled_data_time[:, 3, :, :, :] /= 10000.0
            
            # 对标签中的温度值也进行缩放（与通道0相同的缩放比例）
            labels_time[:, 0] /= 100.0  # 标签中的温度值缩小100倍
            
            # 创建时间点特定的输出目录
            time_output_dir = os.path.join(output_base_dir, folder, f"time_{t:03d}")
            if not os.path.exists(time_output_dir):
                os.makedirs(time_output_dir)
            
            # 保存当前时间点的数据、标签和坐标
            np.save(os.path.join(time_output_dir, "labeled_data.npy"), labeled_data_time)
            np.save(os.path.join(time_output_dir, "labels.npy"), labels_time)
            np.save(os.path.join(time_output_dir, "coordinates.npy"), coordinates_time)
            
            print(f"时间点 {t} 数据集创建完成! 样本数: {labeled_data_time.shape[0]}")
    
    print(f"{organ_type}按时间点分开的数据集创建完成！")
    return None


def create_organ_labeled_dataset(processed_organ_datasets_dir="./processed_organ_datasets", 
                                output_dir="./organ_labeled_data", split_by_time=False):
    """
    处理所有已处理的器官数据集，创建用于训练的带标签数据集
    全部器官外点作为输入，器官内点作为标签
    
    参数:
    processed_organ_datasets_dir: 已处理器官数据集的根目录
    output_dir: 输出目录
    split_by_time: 是否按时间点分开存储数据集
    
    返回:
    labeled_data: 带标签的数据集
    labels: 对应的标签（仅温度值）
    coordinates: 对应的坐标（用于预测位置）
    """
    
    # 检查输入目录是否存在
    if not os.path.exists(processed_organ_datasets_dir):
        raise FileNotFoundError(f"处理器官数据集目录不存在: {processed_organ_datasets_dir}")
    
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 获取所有已处理的器官数据集
    all_subdirs = []
    for organ_type in ['liver', 'kidney', 'heart', 'other']:
        organ_dir = os.path.join(processed_organ_datasets_dir, organ_type)
        if os.path.exists(organ_dir):
            subdirs = [os.path.join(organ_type, d) for d in os.listdir(organ_dir) 
                      if os.path.isdir(os.path.join(organ_dir, d))]
            all_subdirs.extend(subdirs)
    
    if not all_subdirs:
        # 向后兼容：如果没找到分类目录，则查找直接子目录
        all_subdirs = [f for f in os.listdir(processed_organ_datasets_dir) 
                      if os.path.isdir(os.path.join(processed_organ_datasets_dir, f))]
    
    if not all_subdirs:
        raise FileNotFoundError(f"在 {processed_organ_datasets_dir} 中未找到任何器官数据集文件夹")
    
    print(f"找到 {len(all_subdirs)} 个器官数据集")
    
    if split_by_time:
        print("将以时间点分开模式处理数据集")
        return _create_split_dataset_by_time_all(all_subdirs, processed_organ_datasets_dir, output_dir)
    
    # 预估总样本数和确定数据维度
    total_samples = 0
    x_size, y_size, z_size = None, None, None
    
    for subdir_path in all_subdirs:
        if '/' in subdir_path:  # 是按器官类型分类的路径
            organ_type, folder = subdir_path.split('/', 1)
            full_dataset_path = os.path.join(processed_organ_datasets_dir, organ_type, folder, "full_organ_dataset.npy")
            organ_mask_path = os.path.join(processed_organ_datasets_dir, organ_type, folder, "organ_mask.npy")
        else:  # 是直接子目录（向后兼容）
            folder = subdir_path
            full_dataset_path = os.path.join(processed_organ_datasets_dir, folder, "full_organ_dataset.npy")
            organ_mask_path = os.path.join(processed_organ_datasets_dir, folder, "organ_mask.npy")
        
        if os.path.exists(full_dataset_path) and os.path.exists(organ_mask_path):
            full_data = np.load(full_dataset_path)
            organ_mask = np.load(organ_mask_path)
            
            # 确定数据维度（仅第一次）
            if x_size is None:
                x_size, y_size, z_size = organ_mask.shape
            
            # 估算样本数，基于所有时间点的数据
            for t in range(full_data.shape[0]):
                _, label_points, input_points = find_points_with_data_and_labels(
                    full_data[t, 0, :, :, :], organ_mask
                )
                
                # 每个时间点的样本数是器官内外有数据的点的总数
                total_samples += len(label_points) + len(input_points)
    
    print(f"预计生成 {total_samples} 个样本")
    print(f"数据维度: ({x_size}, {y_size}, {z_size})")
    
    # 创建临时内存映射文件
    temp_labeled_data_path = os.path.join(output_dir, "temp_labeled_data.npy")
    temp_labels_path = os.path.join(output_dir, "temp_labels.npy")
    temp_coordinates_path = os.path.join(output_dir, "temp_coordinates.npy")
    
    # 创建内存映射数组
    labeled_data_temp = np.memmap(temp_labeled_data_path, dtype='float32', mode='w+', 
                                  shape=(total_samples, 4, x_size, y_size, z_size))
    labels_temp = np.memmap(temp_labels_path, dtype='float32', mode='w+', 
                            shape=(total_samples, 1))  # [temp] - 只保存温度值
    coordinates_temp = np.memmap(temp_coordinates_path, dtype='float32', mode='w+', 
                                 shape=(total_samples, 3))  # [x, y, z]
    
    # 处理每个数据集
    current_idx = 0
    for idx, subdir_path in enumerate(all_subdirs):
        if '/' in subdir_path:  # 是按器官类型分类的路径
            organ_type, folder = subdir_path.split('/', 1)
            full_dataset_path = os.path.join(processed_organ_datasets_dir, organ_type, folder, "full_organ_dataset.npy")
            organ_mask_path = os.path.join(processed_organ_datasets_dir, organ_type, folder, "organ_mask.npy")
        else:  # 是直接子目录（向后兼容）
            folder = subdir_path
            full_dataset_path = os.path.join(processed_organ_datasets_dir, folder, "full_organ_dataset.npy")
            organ_mask_path = os.path.join(processed_organ_datasets_dir, folder, "organ_mask.npy")
        
        # 检查数据集文件是否存在
        if not os.path.exists(full_dataset_path) or not os.path.exists(organ_mask_path):
            print(f"警告: 器官数据集文件不存在 {full_dataset_path} 或 {organ_mask_path}，跳过...")
            continue
        
        # 加载数据集和器官标识
        full_data = np.load(full_dataset_path)  # 形状: (时间点数, 4, x, y, z)
        organ_mask = np.load(organ_mask_path)  # 形状: (x, y, z)
        
        print(f"数据集 {folder}: 开始处理时间点...")
        
        # 如果是第一个数据集，则记录多个点的温度随时间变化的数据用于绘图
        if idx == 0:
            # 选择6个不同的点来跟踪温度变化
            x_size, y_size, z_size = organ_mask.shape
            tracking_points = [
                (0, 0, 0),      # 角点 (外)
                (x_size//2, y_size//2, z_size//2),    # 中心点
                (x_size-1, y_size-1, z_size-1),   # 对角角点 (外)
                (x_size//4, y_size//4, z_size//4),    # 内部点1
                (x_size*3//4, y_size*3//4, z_size*3//4),   # 内部点2
                (x_size//8, y_size//8, z_size//8)      # 内部点3
            ]
            
            # 记录每个点的温度随时间变化的数据
            temps_over_time = {f"Point_{i+1}": [] for i in range(len(tracking_points))}
            
            for t in range(full_data.shape[0]):  # 时间点数
                for i, point in enumerate(tracking_points):
                    x, y, z = point
                    # 确保点在数据范围内
                    if x < x_size and y < y_size and z < z_size:
                        temp_at_point = full_data[t, 0, x, y, z]  # 通道0是温度场
                        temps_over_time[f"Point_{i+1}"].append(temp_at_point)
                    else:
                        # 如果点超出了范围，使用(0,0,0)点的值
                        temp_at_point = full_data[t, 0, 0, 0, 0]
                        temps_over_time[f"Point_{i+1}"].append(temp_at_point)
        
        # 对于每个时间点，我们都需要获取有数据的点
        for t in range(full_data.shape[0]):  # 时间点数
            # 获取当前时间点的稀疏温度场数据
            sparse_temp_field = full_data[t, 0, :, :, :]  # 形状: (x, y, z) - 通道0是稀疏温度场
            
            # 根据温度值和器官标识获取输入和标签点
            _, label_points, input_points = find_points_with_data_and_labels(sparse_temp_field, organ_mask)
            
            # 为每个标签点创建样本（完整数据作为输入，该点坐标和温度作为标签）
            for x, y, z in label_points:
                # 获取目标点的温度值
                target_temp = sparse_temp_field[x, y, z]
                
                # 创建样本数据 - 关键步骤：防止数据泄露
                # 1. 复制当前时间步的完整4通道数据
                sample_data = full_data[t, :, :, :, :].copy()
                
                # 2. 在输入数据中遮蔽目标点的温度值（数据防泄漏的关键）
                #    即使是器官内点，在输入字段中也必须被遮蔽
                sample_data[0, x, y, z] = 0  # 将目标位置的温度设为0
                
                # 存储到内存映射文件
                labeled_data_temp[current_idx] = sample_data
                labels_temp[current_idx] = [target_temp]  # 只保存温度值作为标签
                coordinates_temp[current_idx] = [x, y, z]  # 记录该样本对应的标签点坐标
                
                current_idx += 1
            
            # 为每个输入点创建样本（完整数据作为输入，该点坐标和温度作为标签）
            for x, y, z in input_points:
                # 获取目标点的温度值
                target_temp = sparse_temp_field[x, y, z]
                
                # 创建样本数据 - 关键步骤：防止数据泄露
                # 1. 复制当前时间步的完整4通道数据
                sample_data = full_data[t, :, :, :, :].copy()
                
                # 2. 在输入数据中遮蔽目标点的温度值（数据防泄漏的关键）
                #    即使是器官外点，在输入字段中也必须被遮蔽
                sample_data[0, x, y, z] = 0  # 将目标位置的温度设为0
                
                # 存储到内存映射文件
                labeled_data_temp[current_idx] = sample_data
                labels_temp[current_idx] = [target_temp]  # 只保存温度值作为标签
                coordinates_temp[current_idx] = [x, y, z]  # 记录该样本对应的输入点坐标
                
                current_idx += 1
    
    print(f"总共生成 {current_idx} 个样本")
    
    # 对物理属性进行缩放以改善模型收敛性
    # 通道0: 完整温度场 缩小100倍
    labeled_data_temp[:current_idx, 0, :, :, :] /= 100.0
    
    # 通道1: 比热容 Cp 缩小1000倍
    labeled_data_temp[:current_idx, 1, :, :, :] /= 1000.0
    
    # 通道2: 热导率 kappa 缩小100倍
    labeled_data_temp[:current_idx, 2, :, :, :] /= 100.0
    
    # 通道3: 密度 rho 缩小10000倍
    labeled_data_temp[:current_idx, 3, :, :, :] /= 10000.0
    
    # 对标签中的温度值也进行缩放（与通道0相同的缩放比例）
    labels_temp[:current_idx, 0] /= 100.0  # 标签中的温度值缩小100倍
    
    # 直接使用内存映射的数据（截取到实际大小）
    labeled_data_final = labeled_data_temp[:current_idx]
    labels_final = labels_temp[:current_idx]
    coordinates_final = coordinates_temp[:current_idx]
    
    # 如果不打乱数据，绘制第一个仿真数据的温度随时间变化折线图
    if 'temps_over_time' in locals():  # 确保temps_over_time变量存在
        # 设置Times New Roman字体
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman']
        
        # 生成时间轴（假设每时间步30秒）
        time_steps = [i * 30 for i in range(len(list(temps_over_time.values())[0]))]
        
        # 绘制多条折线图
        plt.figure(figsize=(12, 8))
        for i, (label, temps) in enumerate(temps_over_time.items()):
            # 使用不同的颜色和标记
            plt.plot(time_steps, temps, label=label, 
                     marker='o', linestyle='-', linewidth=1.5, markersize=4)
        
        plt.xlabel('Time (s)', fontsize=12)
        plt.ylabel('Temperature', fontsize=12)
        plt.title(f'{organ_type.title()} Temperature vs Time (Multiple Points)', fontsize=14)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        
        # 保存图片到输出目录
        plot_path = os.path.join(output_dir, f"{organ_type}_temperature_vs_time_multi_points.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形以节省内存
        print(f"{organ_type}温度随时间变化多点折线图已保存至: {plot_path}")
    
    # 验证输出形状
    assert labeled_data_final.shape[0] == labels_final.shape[0], "数据和标签的样本数量不匹配"
    assert labeled_data_final.shape[0] == coordinates_final.shape[0], "数据和坐标的样本数量不匹配"
    assert labeled_data_final.shape[1:] == (4, x_size, y_size, z_size), "数据形状不符合预期"
    assert labels_final.shape[1] == 1, "标签形状不符合预期"
    assert coordinates_final.shape[1] == 3, "坐标形状不符合预期"
    
    # 保存数据、标签和坐标
    np.save(os.path.join(output_dir, "labeled_data.npy"), labeled_data_final)
    np.save(os.path.join(output_dir, "labels.npy"), labels_final)
    np.save(os.path.join(output_dir, "coordinates.npy"), coordinates_final)
    
    # 删除临时文件
    os.remove(temp_labeled_data_path)
    os.remove(temp_labels_path)
    os.remove(temp_coordinates_path)
    
    print(f"器官数据集创建完成！")
    print(f"数据形状: {labeled_data_final.shape}")
    print(f"标签形状: {labels_final.shape}")
    print(f"坐标形状: {coordinates_final.shape}")
    print(f"已保存到目录: {output_dir}")
    
    return labeled_data_final, labels_final, coordinates_final


def _create_split_dataset_by_time_all(all_subdirs, processed_organ_datasets_dir, output_dir):
    """
    按时间点分开存储数据集的内部函数（处理所有器官类型）
    
    参数:
    all_subdirs: 所有数据集目录
    processed_organ_datasets_dir: 已处理器官数据集的根目录
    output_dir: 输出目录
    
    返回:
    None
    """
    # 创建输出目录
    output_base_dir = f"{output_dir}_split"
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)
    
    print(f"按时间点分开存储模式输出目录: {output_base_dir}")
    
    # 遍历每个数据集
    for subdir_path in all_subdirs:
        if '/' in subdir_path:  # 是按器官类型分类的路径
            organ_type, folder = subdir_path.split('/', 1)
            full_dataset_path = os.path.join(processed_organ_datasets_dir, organ_type, folder, "full_organ_dataset.npy")
            organ_mask_path = os.path.join(processed_organ_datasets_dir, organ_type, folder, "organ_mask.npy")
        else:  # 是直接子目录（向后兼容）
            folder = subdir_path
            full_dataset_path = os.path.join(processed_organ_datasets_dir, folder, "full_organ_dataset.npy")
            organ_mask_path = os.path.join(processed_organ_datasets_dir, folder, "organ_mask.npy")
        
        # 检查数据集文件是否存在
        if not os.path.exists(full_dataset_path) or not os.path.exists(organ_mask_path):
            print(f"警告: 器官数据集文件不存在 {full_dataset_path} 或 {organ_mask_path}，跳过...")
            continue
        
        # 加载数据集和器官标识
        full_data = np.load(full_dataset_path)  # 形状: (时间点数, 4, x, y, z)
        organ_mask = np.load(organ_mask_path)  # 形状: (x, y, z)
        
        print(f"数据集 {folder}: 开始按时间点处理...")
        
        # 为每个时间点创建独立的数据集
        for t in range(full_data.shape[0]):  # 时间点数
            print(f"处理时间点 {t+1}/{full_data.shape[0]} for {folder}")
            
            # 获取当前时间点的稀疏温度场数据
            sparse_temp_field = full_data[t, 0, :, :, :]  # 形状: (x, y, z) - 通道0是稀疏温度场
            
            # 根据温度值和器官标识获取输入和标签点
            _, label_points, input_points = find_points_with_data_and_labels(sparse_temp_field, organ_mask)
            
            # 计算当前时间点的样本数
            total_samples_for_time = len(label_points) + len(input_points)
            x_size, y_size, z_size = organ_mask.shape
            
            # 创建当前时间点的数据数组
            labeled_data_time = np.zeros((total_samples_for_time, 4, x_size, y_size, z_size))
            labels_time = np.zeros((total_samples_for_time, 1))  # [temp] - 只保存温度值
            coordinates_time = np.zeros((total_samples_for_time, 3))  # [x, y, z]
            
            current_idx = 0
            
            # 为每个标签点创建样本
            for x, y, z in label_points:
                # 获取目标点的温度值
                target_temp = sparse_temp_field[x, y, z]
                
                # 创建样本数据 - 关键步骤：防止数据泄露
                # 1. 复制当前时间步的完整4通道数据
                sample_data = full_data[t, :, :, :, :].copy()
                
                # 2. 在输入数据中遮蔽目标点的温度值（数据防泄漏的关键）
                sample_data[0, x, y, z] = 0  # 将目标位置的温度设为0
                
                # 存储到当前时间点的数组
                labeled_data_time[current_idx] = sample_data
                labels_time[current_idx] = [target_temp]  # 只保存温度值作为标签
                coordinates_time[current_idx] = [x, y, z]  # 记录该样本对应的标签点坐标
                
                current_idx += 1
            
            # 为每个输入点创建样本
            for x, y, z in input_points:
                # 获取目标点的温度值
                target_temp = sparse_temp_field[x, y, z]
                
                # 创建样本数据 - 关键步骤：防止数据泄露
                # 1. 复制当前时间步的完整4通道数据
                sample_data = full_data[t, :, :, :, :].copy()
                
                # 2. 在输入数据中遮蔽目标点的温度值（数据防泄漏的关键）
                sample_data[0, x, y, z] = 0  # 将目标位置的温度设为0
                
                # 存储到当前时间点的数组
                labeled_data_time[current_idx] = sample_data
                labels_time[current_idx] = [target_temp]  # 只保存温度值作为标签
                coordinates_time[current_idx] = [x, y, z]  # 记录该样本对应的输入点坐标
                
                current_idx += 1
            
            # 对物理属性进行缩放以改善模型收敛性
            # 通道0: 完整温度场 缩小100倍
            labeled_data_time[:, 0, :, :, :] /= 100.0
            
            # 通道1: 比热容 Cp 缩小1000倍
            labeled_data_time[:, 1, :, :, :] /= 1000.0
            
            # 通道2: 热导率 kappa 缩小100倍
            labeled_data_time[:, 2, :, :, :] /= 100.0
            
            # 通道3: 密度 rho 缩小10000倍
            labeled_data_time[:, 3, :, :, :] /= 10000.0
            
            # 对标签中的温度值也进行缩放（与通道0相同的缩放比例）
            labels_time[:, 0] /= 100.0  # 标签中的温度值缩小100倍
            
            # 创建时间点特定的输出目录
            time_output_dir = os.path.join(output_base_dir, folder, f"time_{t:03d}")
            if not os.path.exists(time_output_dir):
                os.makedirs(time_output_dir)
            
            # 保存当前时间点的数据、标签和坐标
            np.save(os.path.join(time_output_dir, "labeled_data.npy"), labeled_data_time)
            np.save(os.path.join(time_output_dir, "labels.npy"), labels_time)
            np.save(os.path.join(time_output_dir, "coordinates.npy"), coordinates_time)
            
            print(f"时间点 {t} 数据集创建完成! 样本数: {labeled_data_time.shape[0]}")
    
    print("按时间点分开的数据集创建完成！")
    return None


def create_organ_complete_dataset_split_by_time(processed_organ_datasets_dir="./processed_organ_datasets", 
                                               output_base_dir="./organ_complete_data_split"):
    """
    生成按时间点分开的完整数据集，用于评估目的
    
    参数:
    processed_organ_datasets_dir: 已处理器官数据集的根目录
    output_base_dir: 输出基础目录，按时间点分开存储
    
    返回:
    None (直接保存分离的数据集到指定目录)
    """
    
    # 检查输入目录是否存在
    if not os.path.exists(processed_organ_datasets_dir):
        raise FileNotFoundError(f"处理器官数据集目录不存在: {processed_organ_datasets_dir}")
    
    # 创建输出目录
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)
    
    # 获取所有已处理的器官数据集
    all_subdirs = []
    for organ_type in ['liver', 'kidney', 'heart', 'other']:
        organ_dir = os.path.join(processed_organ_datasets_dir, organ_type)
        if os.path.exists(organ_dir):
            subdirs = [os.path.join(organ_type, d) for d in os.listdir(organ_dir) 
                      if os.path.isdir(os.path.join(organ_dir, d))]
            all_subdirs.extend(subdirs)
    
    if not all_subdirs:
        # 向后兼容：如果没找到分类目录，则查找直接子目录
        all_subdirs = [f for f in os.listdir(processed_organ_datasets_dir) 
                      if os.path.isdir(os.path.join(processed_organ_datasets_dir, f))]
    
    if not all_subdirs:
        raise FileNotFoundError(f"在 {processed_organ_datasets_dir} 中未找到任何器官数据集文件夹")
    
    print(f"找到 {len(all_subdirs)} 个器官数据集")
    
    # 遍历每个器官数据集文件夹
    for idx, subdir_path in enumerate(all_subdirs):
        if '/' in subdir_path:  # 是按器官类型分类的路径
            organ_type, folder = subdir_path.split('/', 1)
            full_dataset_path = os.path.join(processed_organ_datasets_dir, organ_type, folder, "full_organ_dataset.npy")
        else:  # 是直接子目录（向后兼容）
            folder = subdir_path
            full_dataset_path = os.path.join(processed_organ_datasets_dir, folder, "full_organ_dataset.npy")
        
        print(f"正在处理第 {idx+1}/{len(all_subdirs)} 个器官数据集: {folder}")
        
        # 为每个数据集创建子目录
        dataset_output_dir = os.path.join(output_base_dir, folder)
        if not os.path.exists(dataset_output_dir):
            os.makedirs(dataset_output_dir)
        
        # 检查数据集文件是否存在
        if not os.path.exists(full_dataset_path):
            print(f"警告: 器官数据集文件不存在 {full_dataset_path}，跳过...")
            continue
        
        # 加载数据集
        full_data = np.load(full_dataset_path)  # 形状: (时间点数, 4, x, y, z)
        
        print(f"数据集形状: {full_data.shape}, 时间点数量: {full_data.shape[0]}")
        
        # 遍历每个时间点
        for t in range(full_data.shape[0]):
            print(f"  处理时间点 {t+1}/{full_data.shape[0]}")
            
            # 获取当前时间点的完整数据 (4, x, y, z)
            current_time_data = full_data[t, :, :, :, :]  # 形状: (4, x, y, z)
            
            # 创建时间点特定的输出目录
            time_output_dir = os.path.join(dataset_output_dir, f"time_{t:03d}")
            if not os.path.exists(time_output_dir):
                os.makedirs(time_output_dir)
            
            # 保存当前时间点的完整数据
            np.save(os.path.join(time_output_dir, "complete_data.npy"), current_time_data)
            
            print(f"  时间点 {t} 完整数据保存完成!")
    
    print(f"按时间点分开的完整数据集创建完成！")
    print(f"已保存到目录: {output_base_dir}")


if __name__ == "__main__":
    # 设置随机种子以确保结果可复现
    np.random.seed(42)
    random.seed(42)
    
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义路径 - 用户可以根据需要修改以下路径
    organ_data_dir = os.path.join(current_dir, "expriment")                   # 输入：器官数据目录
    processed_organ_datasets_dir = os.path.join(current_dir, "processed_organ_datasets")  # 中间处理数据存放目录
    output_dir = os.path.join(current_dir, "organ_labeled_data")           # 输出：最终标签数据存放目录
    
    # 检查命令行参数
    import sys
    split_complete = "--split-complete" in sys.argv
    
    # 首先处理所有器官数据集
    print("开始处理器官数据集...")
    process_all_organ_datasets(organ_data_dir, processed_organ_datasets_dir)
    
    # 如果指定了 --split-complete 参数，则只生成按时间点分开的完整数据集
    if split_complete:
        print("开始创建按时间点分开的完整数据集...")
        try:
            create_organ_complete_dataset_split_by_time(
                processed_organ_datasets_dir=processed_organ_datasets_dir,
                output_base_dir=os.path.join(current_dir, "organ_complete_data_split")
            )
            print("按时间点分开的完整数据集创建完成！")
        except Exception as e:
            print(f"处理按时间点分开的完整数据集时出错: {e}")
    else:
        # 创建普通的标签数据集（不分时间点）
        print("开始创建合并的器官标签数据集...")
        try:
            data, labels, coordinates = create_organ_labeled_dataset(
                processed_organ_datasets_dir=processed_organ_datasets_dir,
                output_dir=output_dir
            )
            print("合并器官标签数据集创建完成！")
        except Exception as e:
            print(f"处理合并数据时出错: {e}")

# 数据形状说明
# 主数据 (labeled_data.npy): (样本数, 4, 18, 34, 35)
# 第一维: 样本数量
# 第二维 (4): 通道数，每个通道包含不同类型的信息
# 通道0: 完整温度场 (Temperature field)
# 通道1: 比热容 (Specific heat capacity)
# 通道2: 热导率 (Thermal conductivity)
# 通道3: 密度 (Density)
# 第三维 (18): X轴空间维度
# 第四维 (34): Y轴空间维度
# 第五维 (35): Z轴空间维度

# 标签数据 (labels.npy): (样本数, 4)
# 包含目标点的 [x, y, z, temperature]

# 坐标数据 (coordinates.npy): (样本数, 3)
# 包含目标点的坐标 (x, y, z)