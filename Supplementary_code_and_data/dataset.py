import numpy as np
import random
import os
import matplotlib.pyplot as plt

def find_non_standard_cp_points(cp_field, standard_values=[475, 1005], tolerance=50):
    """
    查找比热容场中既不是475也不是接近1005的点
    
    参数:
    cp_field: 比热容场数据 (18, 34, 35)
    standard_values: 标准比热容值列表
    tolerance: 判断是否接近标准值的容忍度
    
    返回:
    non_standard_points: 非标准比热容点的坐标列表
    """
    non_standard_points = []
    x_size, y_size, z_size = cp_field.shape
    
    for x in range(x_size):
        for y in range(y_size):
            for z in range(z_size):
                cp_value = cp_field[x, y, z]
                # 检查该点的比热容是否与标准值相差较大
                is_standard = False
                for std_val in standard_values:
                    if abs(cp_value - std_val) < tolerance:
                        is_standard = True
                        break
                
                # 如果不是标准值，则记录该点坐标
                if not is_standard:
                    non_standard_points.append((x, y, z))
    
    return non_standard_points

def find_standard_cp_points(cp_field, standard_values=[475, 1005], tolerance=50):
    """
    查找比热容场中标准值（475或接近1005）的点
    
    参数:
    cp_field: 比热容场数据 (18, 34, 35)
    standard_values: 标准比热容值列表
    tolerance: 判断是否接近标准值的容忍度
    
    返回:
    standard_points: 标准比热容点的坐标列表
    """
    standard_points = []
    x_size, y_size, z_size = cp_field.shape
    
    for x in range(x_size):
        for y in range(y_size):
            for z in range(z_size):
                cp_value = cp_field[x, y, z]
                # 检查该点的比热容是否为标准值
                is_standard = False
                for std_val in standard_values:
                    if abs(cp_value - std_val) < tolerance:
                        is_standard = True
                        break
                
                # 如果是标准值，则记录该点坐标
                if is_standard:
                    standard_points.append((x, y, z))
    
    return standard_points

def find_nearby_points(reference_points, all_points, num_points=20):
    """
    在所有点中查找靠近参考点的点
    
    参数:
    reference_points: 参考点坐标列表
    all_points: 所有可能的点坐标列表
    num_points: 需要选择的点数量
    
    返回:
    nearby_points: 靠近参考点的点坐标列表
    """
    if not reference_points or not all_points:
        return []
    
    # 计算所有点到参考点的距离
    nearby_points = []
    for point in all_points:
        x, y, z = point
        # 计算到所有参考点的最小距离
        min_distance = float('inf')
        for ref_point in reference_points:
            ref_x, ref_y, ref_z = ref_point
            distance = np.sqrt((x-ref_x)**2 + (y-ref_y)**2 + (z-ref_z)**2)
            if distance < min_distance:
                min_distance = distance
        
        nearby_points.append((point, min_distance))
    
    # 按距离排序并选择最近的点
    nearby_points.sort(key=lambda x: x[1])
    selected_points = [point for point, _ in nearby_points[:num_points]]
    
    return selected_points

def load_experiment_reference_points(experiment_dir="./expriment"):
    """
    加载实验数据中的参考点（输入点）
    
    参数:
    experiment_dir: 实验数据目录
    
    返回:
    reference_points: 实验数据中的输入点坐标列表
    """
    reference_points = []
    
    # 检查实验数据目录是否存在
    if not os.path.exists(experiment_dir):
        print(f"警告: 实验数据目录不存在 {experiment_dir}")
        return reference_points
    
    # 获取实验数据文件
    experiment_files = [f for f in os.listdir(experiment_dir) if f.endswith('.xlsx')]
    
    # 从实验数据中提取输入点坐标
    for exp_file in experiment_files:
        file_path = os.path.join(experiment_dir, exp_file)
        try:
            import pandas as pd
            # 读取Excel文件
            df = pd.read_excel(file_path, header=None)
            
            # 第一行是目标点标记（0表示输入点，1表示目标点）
            target_mask = df.iloc[0, :].values.astype(int)
            
            # 第2,3,4行是坐标点
            x_coords = df.iloc[1, :].values
            y_coords = df.iloc[2, :].values
            z_coords = df.iloc[3, :].values
            
            # 组合坐标并筛选输入点
            for i in range(len(target_mask)):
                if target_mask[i] == 0:  # 输入点
                    x, y, z = int(x_coords[i]), int(y_coords[i]), int(z_coords[i])
                    # 确保坐标在有效范围内
                    if 0 <= x < 18 and 0 <= y < 34 and 0 <= z < 35:
                        reference_points.append((x, y, z))
        except Exception as e:
            print(f"警告: 读取实验数据文件 {exp_file} 时出错: {e}")
    
    # 去重
    reference_points = list(set(reference_points))
    return reference_points

def create_labeled_dataset_from_all_processed_data_new(processed_datasets_dir="./processed_datasets", 
                                                   output_dir="./labeled_data_new",
                                                   num_samples_per_time=60,  # 每个时间点60个样本
                                                   non_standard_samples=30,  # 非标准比热容点数量
                                                   standard_samples=30,      # 标准比热容点数量
                                                   shuffle_data=0,
                                                   batch_size=5000):         # 添加批次大小参数
    """
    处理所有已处理的数据集，创建用于训练的带标签数据集（新版本，不包含位置编码通道）
    
    参数:
    processed_datasets_dir: 已处理数据集的根目录
    output_dir: 输出目录
    num_samples_per_time: 每个时间点生成的样本数（总共60个）
    non_standard_samples: 非标准比热容点数量（30个）
    standard_samples: 标准比热容点数量（30个）
    shuffle_data: 是否打乱数据顺序 (0: 不打乱, 1: 打乱)
    batch_size: 批次大小，用于控制内存使用
    
    返回:
    labeled_data: 带标签的数据集
    labels: 对应的标签
    coordinates: 对应的坐标
    """
    
    # 检查输入目录是否存在
    if not os.path.exists(processed_datasets_dir):
        raise FileNotFoundError(f"处理数据集目录不存在: {processed_datasets_dir}")
    
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 获取所有已处理的数据集
    dataset_folders = [f for f in os.listdir(processed_datasets_dir) 
                       if os.path.isdir(os.path.join(processed_datasets_dir, f))]
    
    if not dataset_folders:
        raise FileNotFoundError(f"在 {processed_datasets_dir} 中未找到任何数据集文件夹")
    
    print(f"找到 {len(dataset_folders)} 个数据集，总共 {80 * len(dataset_folders)} 个时间点")
    
    # 临时存储文件路径
    temp_labeled_data_path = os.path.join(output_dir, "temp_labeled_data.npy")
    temp_labels_path = os.path.join(output_dir, "temp_labels.npy")
    temp_coordinates_path = os.path.join(output_dir, "temp_coordinates.npy")
    
    # 第一步：统计总样本数
    total_samples = 0
    for folder_idx, folder in enumerate(dataset_folders):
        full_dataset_path = os.path.join(processed_datasets_dir, folder, "full_dataset.npy")
        
        # 检查数据集文件是否存在
        if not os.path.exists(full_dataset_path):
            print(f"警告: 数据集文件不存在 {full_dataset_path}，跳过...")
            continue
        
        # 加载数据集
        full_data = np.load(full_dataset_path)  # 形状: (80, 4, 18, 34, 35) - 现在只有4个通道
        
        # 查找非标准比热容点和标准比热容点
        first_cp_field = full_data[0, 1, :, :, :]  # 第一个时间点的比热容数据
        all_non_standard_points = find_non_standard_cp_points(first_cp_field)
        all_standard_points = find_standard_cp_points(first_cp_field)
        
        # 如果点数不足，则使用所有可能的点
        selected_non_standard_count = min(len(all_non_standard_points), non_standard_samples)
        selected_standard_count = min(len(all_standard_points), standard_samples)
        
        # 计算当前数据集的样本数
        total_samples += full_data.shape[0] * (selected_non_standard_count + selected_standard_count)
    
    print(f"预计生成 {total_samples} 个样本")
    
    # 创建临时文件，用于存储累积的数据
    labeled_data_temp = np.memmap(temp_labeled_data_path, dtype='float32', mode='w+', 
                                  shape=(total_samples, 4, 18, 34, 35))
    labels_temp = np.memmap(temp_labels_path, dtype='float32', mode='w+', 
                            shape=(total_samples, 1))
    coordinates_temp = np.memmap(temp_coordinates_path, dtype='float32', mode='w+', 
                                 shape=(total_samples, 3))
    
    # 处理每个数据集
    current_idx = 0
    for folder_idx, folder in enumerate(dataset_folders):
        full_dataset_path = os.path.join(processed_datasets_dir, folder, "full_dataset.npy")
        
        # 检查数据集文件是否存在
        if not os.path.exists(full_dataset_path):
            print(f"警告: 数据集文件不存在 {full_dataset_path}，跳过...")
            continue
        
        # 加载数据集
        full_data = np.load(full_dataset_path)  # 形状: (80, 4, 18, 34, 35) - 现在只有4个通道
        
        # 如果是第一个数据集且不打乱数据，则记录多个点的温度随时间变化的数据用于绘图
        if folder_idx == 0 and shuffle_data == 0:
            # 选择6个不同的点来跟踪温度变化
            # 包括样品内外的多个点
            tracking_points = [
                (0, 0, 0),      # 角点 (外)
                (8, 16, 17),    # 中心点 (内)
                (17, 33, 34),   # 对角角点 (外)
                (5, 10, 15),    # 内部点1
                (12, 20, 25),   # 内部点2
                (2, 5, 10)      # 内部点3
            ]
            
            # 记录每个点的温度随时间变化的数据
            temps_over_time = {f"Point_{i+1}": [] for i in range(len(tracking_points))}
            
            for t in range(full_data.shape[0]):  # 80个时间点
                for i, point in enumerate(tracking_points):
                    x, y, z = point
                    # 确保点在数据范围内
                    if x < 18 and y < 34 and z < 35:
                        temp_at_point = full_data[t, 0, x, y, z]  # 通道0是温度场
                        temps_over_time[f"Point_{i+1}"].append(temp_at_point)
                    else:
                        # 如果点超出了范围，使用(0,0,0)点的值
                        temp_at_point = full_data[t, 0, 0, 0, 0]
                        temps_over_time[f"Point_{i+1}"].append(temp_at_point)
        
        # 查找非标准比热容点和标准比热容点
        first_cp_field = full_data[0, 1, :, :, :]  # 第一个时间点的比热容数据
        all_non_standard_points = find_non_standard_cp_points(first_cp_field)
        all_standard_points = find_standard_cp_points(first_cp_field)
        
        # 如果没有找到足够的点，则使用所有可能的点
        if len(all_non_standard_points) < non_standard_samples:
            print(f"数据集 {folder}: 非标准点数量不足，使用全部 {len(all_non_standard_points)} 个点")
            # 如果非标准点不足，则从所有点中随机选择补充
            remaining_points = []
            for x in range(18):
                for y in range(34):
                    for z in range(35):
                        if (x, y, z) not in all_non_standard_points and (x, y, z) not in all_standard_points:
                            remaining_points.append((x, y, z))
            # 随机补充到所需的数量
            if len(remaining_points) > 0:
                additional_points = random.sample(remaining_points, 
                                                min(len(remaining_points), 
                                                    non_standard_samples - len(all_non_standard_points)))
                all_non_standard_points.extend(additional_points)
        
        if len(all_standard_points) < standard_samples:
            print(f"数据集 {folder}: 标准点数量不足，使用全部 {len(all_standard_points)} 个点")
            # 如果标准点不足，则从所有点中随机选择补充
            remaining_points = []
            for x in range(18):
                for y in range(34):
                    for z in range(35):
                        if (x, y, z) not in all_non_standard_points and (x, y, z) not in all_standard_points:
                            remaining_points.append((x, y, z))
            # 随机补充到所需的数量
            if len(remaining_points) > 0:
                additional_points = random.sample(remaining_points, 
                                                min(len(remaining_points), 
                                                    standard_samples - len(all_standard_points)))
                all_standard_points.extend(additional_points)
        
        print(f"数据集 {folder}: 选择 {min(len(all_non_standard_points), non_standard_samples)} 个非标准点和 {min(len(all_standard_points), standard_samples)} 个标准点")
        
        # 对每个时间点进行处理
        for t in range(full_data.shape[0]):  # 通常是80个时间点
            # 获取当前时间点的温度场数据
            temp_field = full_data[t, 0, :, :, :]  # 形状: (18, 34, 35)
            
            # 选择非标准点
            selected_non_standard_points = random.sample(
                all_non_standard_points, 
                min(len(all_non_standard_points), non_standard_samples)
            ) if all_non_standard_points else []
            
            # 选择标准点
            selected_standard_points = random.sample(
                all_standard_points, 
                min(len(all_standard_points), standard_samples)
            ) if all_standard_points else []
            
            # 为每个选定的非标准点创建样本
            for x, y, z in selected_non_standard_points:
                # 获取目标点的温度值
                target_temp = temp_field[x, y, z]
                
                # 构建完整的4通道数据
                sample_data = full_data[t, :, :, :, :].copy()  # 复制完整数据以避免修改原数据
                
                # 重要：创建稀疏温度场，将目标点的温度值设为0（即隐藏该点的值）
                sparse_temp_field = sample_data[0, :, :, :].copy()  # 获取温度场副本
                sparse_temp_field[x, y, z] = 0  # 隐藏目标点的温度值
                sample_data[0, :, :, :] = sparse_temp_field  # 将处理后的稀疏温度场放回
                
                # 存储到内存映射文件
                labeled_data_temp[current_idx] = sample_data
                labels_temp[current_idx] = [target_temp]
                coordinates_temp[current_idx] = [x, y, z]
                
                current_idx += 1
            
            # 为每个选定的标准点创建样本
            for x, y, z in selected_standard_points:
                # 获取目标点的温度值
                target_temp = temp_field[x, y, z]
                
                # 构建完整的4通道数据
                sample_data = full_data[t, :, :, :, :].copy()  # 复制完整数据以避免修改原数据
                
                # 重要：创建稀疏温度场，将目标点的温度值设为0（即隐藏该点的值）
                sparse_temp_field = sample_data[0, :, :, :].copy()  # 获取温度场副本
                sparse_temp_field[x, y, z] = 0  # 隐藏目标点的温度值
                sample_data[0, :, :, :] = sparse_temp_field  # 将处理后的稀疏温度场放回
                
                # 存储到内存映射文件
                labeled_data_temp[current_idx] = sample_data
                labels_temp[current_idx] = [target_temp]
                coordinates_temp[current_idx] = [x, y, z]
                
                current_idx += 1
    
    print(f"总共生成 {current_idx} 个样本")
    
    # 对物理属性进行缩放以改善模型收敛性
    # 通道0: 完整温度场 缩小100倍
    labeled_data_temp[:, 0, :, :, :] /= 100.0
    
    # 通道1: 比热容 Cp 缩小1000倍
    labeled_data_temp[:, 1, :, :, :] /= 1000.0
    
    # 通道2: 热导率 kappa 缩小100倍
    labeled_data_temp[:, 2, :, :, :] /= 100.0
    
    # 通道3: 密度 rho 缩小10000倍
    labeled_data_temp[:, 3, :, :, :] /= 10000.0
    
    # 对标签中的温度值也进行缩放
    labels_temp[:, 0] /= 100.0  # 标签中的温度值缩小100倍
    
    # 根据参数决定是否打乱数据顺序
    if shuffle_data:
        # 创建随机索引以打乱数据顺序
        shuffle_indices = np.random.permutation(current_idx)
        
        # 创建完整的数组用于打乱
        shuffled_labeled_data = np.zeros((current_idx, 4, 18, 34, 35), dtype=np.float32)
        shuffled_labels = np.zeros((current_idx, 1), dtype=np.float32)
        shuffled_coordinates = np.zeros((current_idx, 3), dtype=np.float32)
        
        # 复制数据并打乱
        shuffled_labeled_data[:] = labeled_data_temp[:current_idx][shuffle_indices]
        shuffled_labels[:] = labels_temp[:current_idx][shuffle_indices]
        shuffled_coordinates[:] = coordinates_temp[:current_idx][shuffle_indices]
        
        labeled_data_final = shuffled_labeled_data
        labels_final = shuffled_labels
        coordinates_final = shuffled_coordinates
        print("数据已打乱")
    else:
        print("数据保持原始顺序")
        
        # 如果不打乱数据，绘制第一个仿真数据的温度随时间变化折线图
        if 'temps_over_time' in locals():  # 确保temps_over_time变量存在
            # 设置Times New Roman字体
            plt.rcParams['font.family'] = 'serif'
            plt.rcParams['font.serif'] = ['Times New Roman']
            
            # 生成时间轴（每时间步30秒）
            time_steps = [i * 30 for i in range(len(list(temps_over_time.values())[0]))]
            
            # 绘制多条折线图
            plt.figure(figsize=(12, 8))
            for i, (label, temps) in enumerate(temps_over_time.items()):
                # 使用不同的颜色和标记
                plt.plot(time_steps, temps, label=f'{label} {tracking_points[i]}', 
                         marker='o', linestyle='-', linewidth=1.5, markersize=4)
            
            plt.xlabel('Time (s)', fontsize=12)
            plt.ylabel('Temperature', fontsize=12)
            plt.title('Temperature vs Time for First Simulation Data (Multiple Points)', fontsize=14)
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.6)
            
            # 保存图片到输出目录
            plot_path = os.path.join(output_dir, "temperature_vs_time_multi_points.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.show()
            print(f"温度随时间变化多点折线图已保存至: {plot_path}")
        
        # 直接使用内存映射的数据（截取到实际大小）
        labeled_data_final = labeled_data_temp[:current_idx]
        labels_final = labels_temp[:current_idx]
        coordinates_final = coordinates_temp[:current_idx]
    
    # 验证输出形状
    assert labeled_data_final.shape[0] == labels_final.shape[0], "数据和标签的样本数量不匹配"
    assert labeled_data_final.shape[0] == coordinates_final.shape[0], "数据和坐标的样本数量不匹配"
    assert labeled_data_final.shape[1:] == (4, 18, 34, 35), "数据形状不符合预期"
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
    
    print(f"新数据集创建完成！")
    print(f"数据形状: {labeled_data_final.shape}")
    print(f"标签形状: {labels_final.shape}")
    print(f"坐标形状: {coordinates_final.shape}")
    print(f"已保存到目录: {output_dir}")
    
    return labeled_data_final, labels_final, coordinates_final

def create_separated_dataset_by_folder_and_time(processed_datasets_dir="./processed_datasets", 
                                              output_base_dir="./separated_data_by_time"):
    """
    按照每个文件夹和时间点分别创建数据集，保留时间信息
    
    参数:
    processed_datasets_dir: 已处理数据集的根目录
    output_base_dir: 输出基础目录
    
    返回:
    None (直接保存分离的数据集到指定目录)
    """
    
    # 检查输入目录是否存在
    if not os.path.exists(processed_datasets_dir):
        raise FileNotFoundError(f"处理数据集目录不存在: {processed_datasets_dir}")
    
    # 创建输出目录
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)
    
    # 获取所有已处理的数据集
    dataset_folders = [f for f in os.listdir(processed_datasets_dir) 
                       if os.path.isdir(os.path.join(processed_datasets_dir, f))]
    
    if not dataset_folders:
        raise FileNotFoundError(f"在 {processed_datasets_dir} 中未找到任何数据集文件夹")
    
    print(f"找到 {len(dataset_folders)} 个数据集文件夹")
    
    # 遍历每个数据集文件夹
    for folder_idx, folder in enumerate(dataset_folders):
        print(f"正在处理第 {folder_idx+1}/{len(dataset_folders)} 个数据集: {folder}")
        
        # 为每个数据集创建子目录
        dataset_output_dir = os.path.join(output_base_dir, folder)
        if not os.path.exists(dataset_output_dir):
            os.makedirs(dataset_output_dir)
        
        full_dataset_path = os.path.join(processed_datasets_dir, folder, "full_dataset.npy")
        
        # 检查数据集文件是否存在
        if not os.path.exists(full_dataset_path):
            print(f"警告: 数据集文件不存在 {full_dataset_path}，跳过...")
            continue
        
        # 加载数据集
        full_data = np.load(full_dataset_path)  # 形状: (80, 4, 18, 34, 35)
        
        print(f"数据集形状: {full_data.shape}, 时间点数量: {full_data.shape[0]}")
        
        # 遍历每个时间点
        for t in range(full_data.shape[0]):
            print(f"  处理时间点 {t+1}/{full_data.shape[0]}")
            
            # 获取当前时间点的完整数据 (4, 18, 34, 35)
            time_point_data = full_data[t, :, :, :, :]
            
            # 获取当前时间点的温度场数据
            temp_field = time_point_data[0, :, :, :]  # 形状: (18, 34, 35)
            
            # 创建用于存储输入点和标签点的列表
            input_points_list = []
            label_points_list = []
            input_coords_list = []
            label_coords_list = []
            
            # 遍历温度场中的每个点
            for x in range(temp_field.shape[0]):
                for y in range(temp_field.shape[1]):
                    for z in range(temp_field.shape[2]):
                        # 根据项目规范，我们需要区分输入点和标签点
                        # 输入点：温度值不为0（有数据）且标记为器官外(假设为某种条件)
                        # 标签点：温度值不为0（有数据）且标记为器官内(假设为某种条件)
                        
                        # 注意：由于当前数据中没有明确的标记列（第4列），我们根据项目规范，
                        # 现在应该根据器官内外的位置来区分，但原始数据中没有此信息
                        # 所以这里暂时使用旧逻辑：只要有温度值就作为一个样本
                        
                        temp_value = temp_field[x, y, z]
                        
                        # 如果温度值有效（不为0），则添加到数据中
                        if temp_value != 0:
                            # 创建包含物理属性的输入样本
                            sample_input = time_point_data.copy()  # (4, 18, 34, 35)
                            
                            # 创建稀疏温度场，将当前点的温度值设为0（即隐藏该点的值）
                            sparse_temp_field = sample_input[0, :, :, :].copy()
                            sparse_temp_field[x, y, z] = 0
                            sample_input[0, :, :, :] = sparse_temp_field
                            
                            # 创建标签（目标点的温度值）
                            label_value = np.array([temp_value])
                            
                            # 添加到列表
                            input_points_list.append(sample_input)
                            label_points_list.append(label_value)
                            input_coords_list.append(np.array([x, y, z]))
            
            # 如果当前时间点有有效数据
            if input_points_list:
                # 转换为numpy数组
                inputs_array = np.stack(input_points_list)
                labels_array = np.stack(label_points_list)
                coords_array = np.stack(input_coords_list)
                
                # 对物理属性进行缩放以改善模型收敛性
                # 通道0: 完整温度场 缩小100倍
                inputs_array[:, 0, :, :, :] /= 100.0
                
                # 通道1: 比热容 Cp 缩小1000倍
                inputs_array[:, 1, :, :, :] /= 1000.0
                
                # 通道2: 热导率 kappa 缩小100倍
                inputs_array[:, 2, :, :, :] /= 100.0
                
                # 通道3: 密度 rho 缩小10000倍
                inputs_array[:, 3, :, :, :] /= 10000.0
                
                # 对标签中的温度值也进行缩放
                labels_array[:, 0] /= 100.0  # 标签中的温度值缩小100倍
                
                # 为当前时间点创建输出子目录
                timepoint_output_dir = os.path.join(dataset_output_dir, f"timepoint_{t:03d}")
                if not os.path.exists(timepoint_output_dir):
                    os.makedirs(timepoint_output_dir)
                
                # 保存当前时间点的数据
                np.save(os.path.join(timepoint_output_dir, "labeled_data.npy"), inputs_array)
                np.save(os.path.join(timepoint_output_dir, "labels.npy"), labels_array)
                np.save(os.path.join(timepoint_output_dir, "coordinates.npy"), coords_array)
                
                print(f"    时间点 {t} 数据保存完成，样本数量: {inputs_array.shape[0]}")
            else:
                print(f"    时间点 {t} 没有有效数据")
    
    print(f"所有数据集按时间和文件夹分离保存完成！保存到: {output_base_dir}")

def create_inference_dataset_with_full_field(processed_datasets_dir="./processed_datasets", 
                                           output_base_dir="./inference_data_with_full_field"):
    """
    生成用于推理的数据集，同时包含稀疏温度场和完整温度场，用于推理和对比
    
    参数:
    processed_datasets_dir: 已处理数据集的根目录
    output_base_dir: 输出基础目录
    
    返回:
    None (直接保存分离的数据集到指定目录)
    """
    
    # 检查输入目录是否存在
    if not os.path.exists(processed_datasets_dir):
        raise FileNotFoundError(f"处理数据集目录不存在: {processed_datasets_dir}")
    
    # 创建输出目录
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)
    
    # 获取所有已处理的数据集
    dataset_folders = [f for f in os.listdir(processed_datasets_dir) 
                       if os.path.isdir(os.path.join(processed_datasets_dir, f))]
    
    if not dataset_folders:
        raise FileNotFoundError(f"在 {processed_datasets_dir} 中未找到任何数据集文件夹")
    
    print(f"找到 {len(dataset_folders)} 个数据集文件夹")
    
    # 遍历每个数据集文件夹
    for folder_idx, folder in enumerate(dataset_folders):
        print(f"正在处理第 {folder_idx+1}/{len(dataset_folders)} 个数据集: {folder}")
        
        # 为每个数据集创建子目录
        dataset_output_dir = os.path.join(output_base_dir, folder)
        if not os.path.exists(dataset_output_dir):
            os.makedirs(dataset_output_dir)
        
        full_dataset_path = os.path.join(processed_datasets_dir, folder, "full_dataset.npy")
        
        # 检查数据集文件是否存在
        if not os.path.exists(full_dataset_path):
            print(f"警告: 数据集文件不存在 {full_dataset_path}，跳过...")
            continue
        
        # 加载数据集
        full_data = np.load(full_dataset_path)  # 形状: (80, 4, 18, 34, 35)
        
        print(f"数据集形状: {full_data.shape}, 时间点数量: {full_data.shape[0]}")
        
        # 遍历每个时间点
        for t in range(full_data.shape[0]):
            print(f"  处理时间点 {t+1}/{full_data.shape[0]}")
            
            # 获取当前时间点的完整数据 (4, 18, 34, 35)
            time_point_data = full_data[t, :, :, :, :].copy()
            
            # 获取当前时间点的完整温度场数据 (18, 34, 35)
            full_temp_field = time_point_data[0, :, :, :].copy()
            
            # 对物理属性进行缩放
            scaled_data = time_point_data.copy()
            
            # 温度场缩小100倍
            scaled_data[0] /= 100.0
            
            # 比热容 Cp 缩小1000倍
            scaled_data[1] /= 1000.0
            
            # 热导率 kappa 缩小100倍
            scaled_data[2] /= 100.0
            
            # 密度 rho 缩小10000倍
            scaled_data[3] /= 10000.0
            
            # 构造网络输入需要的4通道数据 [温度场, 比热容, 热导率, 密度]
            field_data = np.zeros((4, 18, 34, 35))
            
            # 按照训练时的顺序排列通道
            field_data[0] = scaled_data[0]  # 温度场
            field_data[1] = scaled_data[1]  # 比热容
            field_data[2] = scaled_data[2]  # 热导率
            field_data[3] = scaled_data[3]  # 密度
            
            # 为当前时间点创建输出子目录
            timepoint_output_dir = os.path.join(dataset_output_dir, f"timepoint_{t:03d}")
            if not os.path.exists(timepoint_output_dir):
                os.makedirs(timepoint_output_dir)
            
            # 保存完整场数据（用于推理）
            np.save(os.path.join(timepoint_output_dir, "field_data.npy"), field_data)
            
            # 保存缩放后的完整温度场（用于对比）- 注意这里是缩放后的
            scaled_full_temp_field = full_temp_field / 100.0  # 同样缩小100倍
            np.save(os.path.join(timepoint_output_dir, "full_temp_field.npy"), scaled_full_temp_field)
            
            print(f"    时间点 {t} 数据保存完成")
    
    print(f"所有推理数据集（含完整温度场）保存完成！保存到: {output_base_dir}")


if __name__ == "__main__":
    # 设置随机种子以确保结果可复现
    np.random.seed(42)
    random.seed(42)
    
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    processed_datasets_dir = os.path.join(current_dir, "processed_datasets")
    output_dir = os.path.join(current_dir, "labeled_data_new")
    inference_output_dir = os.path.join(current_dir, "inference_data_with_full_field")
    
    # 从命令行参数决定运行哪个功能
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == "separate":
            # 按文件夹和时间点分离数据
            separate_output_dir = os.path.join(current_dir, "separated_data_by_time")
            create_separated_dataset_by_folder_and_time(
                processed_datasets_dir=processed_datasets_dir,
                output_base_dir=separate_output_dir
            )
        elif sys.argv[1] == "inference":
            # 生成用于推理的数据集（包含完整温度场）
            create_inference_dataset_with_full_field(
                processed_datasets_dir=processed_datasets_dir,
                output_base_dir=inference_output_dir
            )
        else:
            # 默认行为：创建混合数据集
            data, labels, coordinates = create_labeled_dataset_from_all_processed_data_new(
                processed_datasets_dir=processed_datasets_dir,
                output_dir=output_dir
            )
    else:
        # 默认行为：创建混合数据集
        data, labels, coordinates = create_labeled_dataset_from_all_processed_data_new(
            processed_datasets_dir=processed_datasets_dir,
            output_dir=output_dir
        )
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

# 标签数据 (labels.npy): (样本数, 1)
# 包含目标点的温度值

# 坐标数据 (coordinates.npy): (样本数, 3)
# 包含目标点的坐标 (x, y, z)