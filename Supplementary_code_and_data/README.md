# TTQN: Transient Temperature Query Network — 补充材料代码

> **温度场重构算法** — 基于3D CNN + 注意力机制 + 隐式神经表示的瞬态温度场重构网络

---

## 依赖包 / Dependencies

| Package | Version (建议) | 用途 / Purpose |
|---------|---------------|----------------|
| Python | ≥ 3.8 | 运行环境 |
| PyTorch (`torch`) | ≥ 1.12 | 深度学习框架（3D CNN, 训练, 推理） |
| NumPy | ≥ 1.21 | 数值计算、数据存储 |
| Pandas | ≥ 1.3 | Excel 数据读取与处理 |
| Matplotlib | ≥ 3.5 | 可视化（论文级别图表） |
| SciPy | ≥ 1.7 | 统计检验（Spearman, Pearson, 正态拟合） |
| scikit-learn | ≥ 1.0 | 数据分割、保序回归 |
| openpyxl | ≥ 3.0 | 读取 `.xlsx` 文件（pandas 后端） |

### 安装命令 / Installation

```bash
pip install torch numpy pandas matplotlib scipy scikit-learn openpyxl
```

或使用 GPU 版 PyTorch / Or for GPU-enabled PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install numpy pandas matplotlib scipy scikit-learn openpyxl
```

### 额外依赖 / Additional Dependency

本代码库引用主项目中的模型定义文件 `net/network.py`（包含 `create_model()` 工厂函数），该文件不在本补充材料目录中。请确保主项目根目录在 Python 路径中，或将 `net/network.py` 复制到本目录下。

This supplementary code imports `create_model` from `net.network` in the main project. Ensure the main project's `net/network.py` is accessible in the Python path.

---

## 文件功能说明 / File Descriptions

---

### 1. 数据处理流水线 / Data Processing Pipeline

#### [dataprocess.py](dataprocess.py) — 仿真数据预处理 / Simulation Data Preprocessing

**功能**: 将原始 Excel 仿真数据（温度 T、比热容 Cp、热导率 κ、密度 ρ）转换为标准化的 4 通道 3D 矩阵格式。

**核心函数**:
| 函数 | 说明 |
|------|------|
| `load_excel_data()` | 加载 Excel 数据文件 |
| `process_single_dataset()` | 将 4 个 Excel 文件处理为 `(80, 4, 18, 34, 35)` 的 4 通道数据（温度场、比热容、热导率、密度） |
| `process_all_datasets()` | 批量处理 `predictv3/` 下所有仿真数据集 |

**输入**: `predictv3/` 目录下的 `.xls` 文件（T.xls, Cp.xls, kappa.xls, rho.xls）
**输出**: `processed_datasets/` 目录下的 `full_dataset.npy`，形状 `(80, 4, 18, 34, 35)`

---

#### [organ_process_dataset.py](organ_process_dataset.py) — 器官数据集处理 / Organ Dataset Processing

**功能**: 处理带有器官标识（organ mask）的实验数据，区分器官内/外点，创建带标签的训练数据集。这是整个数据流水线的核心文件。

**核心函数**:
| 函数 | 说明 |
|------|------|
| `process_single_organ_dataset()` | 处理单个器官数据集，生成 `full_organ_dataset.npy` 和 `organ_mask.npy` |
| `process_all_organ_datasets()` | 批量处理肝/肾/心脏三种器官的原始 Excel 数据 |
| `find_points_with_data_and_labels()` | 根据温度值和器官 mask 区分输入点（器官外）和标签点（器官内） |
| `create_organ_labeled_dataset()` | 创建带标签的器官数据集（全部器官类型混合） |
| `create_organ_labeled_dataset_by_type()` | 按器官类型（liver/kidney/heart）分别创建标签数据集 |
| `create_organ_complete_dataset_split_by_time()` | 按时间点分开存储完整数据集（用于评估） |

**关键设计 — 数据防泄漏**: 每个样本在创建时，目标位置的温度值被设为 0（遮蔽），确保模型无法直接读取标签值。物理属性缩放因子：温度 ÷100，比热容 ÷1000，热导率 ÷100，密度 ÷10000。

**输入**: `expriment/` 目录下的 `.xlsx` 文件（含器官标识列）
**输出**: `processed_organ_datasets/{organ_type}/{id}/` 下的 `full_organ_dataset.npy` 和 `organ_mask.npy`；`organ_labeled_data/` 下的 `labeled_data.npy`, `labels.npy`, `coordinates.npy`

---

#### [dataset.py](dataset.py) — 仿真数据集构建 / Simulation Dataset Construction

**功能**: 从预处理后的仿真数据中采样，创建用于训练的带标签数据集。支持基于比热容值（标准/非标准点）的分层采样策略。

**核心函数**:
| 函数 | 说明 |
|------|------|
| `find_non_standard_cp_points()` | 查找比热容非标准值的点（材料边界/异质点） |
| `find_standard_cp_points()` | 查找比热容为标准值的点 |
| `create_labeled_dataset_from_all_processed_data_new()` | 主函数：从 `processed_datasets/` 创建标签数据集，每个时间点采样 60 个点（30 标准 + 30 非标准） |
| `create_inference_dataset_with_full_field()` | 创建推理用数据集（保留完整温度场用于对比评估） |

**输入**: `processed_datasets/` 下的 `full_dataset.npy`
**输出**: `labeled_data_new/` 下的 `labeled_data.npy` `(N, 4, 18, 34, 35)`, `labels.npy` `(N, 1)`, `coordinates.npy` `(N, 3)`

---

#### [mix_datasets.py](mix_datasets.py) — 数据集混合与分割 / Dataset Mixing & Splitting

**功能**: 将器官数据集和常规仿真数据集按比例混合，分割为训练集和验证集。训练集 = 全部常规数据 + 2.5% 器官数据，验证集 = 剩余 97.5% 器官数据（仅器官数据用于验证）。

**核心函数**:
| 函数 | 说明 |
|------|------|
| `mix_organ_and_regular_datasets()` | 加载并混合两类数据集，按比例分割为 train/val |

**输入**: `organ_labeled_data/` + `labeled_data_new/`
**输出**: `mixed_data_new/train_data/` 和 `mixed_data_new/val_data/` 下的 `labeled_data.npy`, `labels.npy`, `coordinates.npy`

---

### 2. 模型与训练 / Model & Training

#### [ablation_models.py](ablation_models.py) — 消融实验模型定义 / Ablation Model Definitions

**功能**: 定义两种消融实验模型架构：
1. **AblationChannelModel** — 通道消融：仅使用稀疏温度场（1 个通道）作为输入，验证多物理场通道的贡献
2. **AblationScaleModel** — 多尺度消融：仅使用单一尺度特征提取，验证多尺度特征融合的贡献

**核心组件**:
| 类 | 说明 |
|------|------|
| `ResidualBlock3D` | 3D 残差块（GroupNorm + GELU） |
| `AttentionBlock3D` | 3D 通道注意力块（SE-like） |
| `AblationChannelModel` | 通道消融模型（输入 1 通道 → 输出温度） |
| `AblationScaleModel` | 多尺度消融模型（输入 4 通道，单一尺度） |

---

#### [train_pde_ablation.py](train_pde_ablation.py) — PDE 残差正则化消融实验 / PDE Residual Loss Ablation

**功能**: 比较多种 PDE 正则化策略对模型性能的影响，证明传统的 PDE 残差损失不适用于本任务的瞬态温度场重构。

**支持的 PDE 损失类型**:
| 类型 | 公式 | 说明 |
|------|------|------|
| `none` | 纯监督学习 | 仅使用 MSE 损失 |
| `smoothness` | `∥T_center − T_neighbor∥²` | 空间平滑性约束（基线） |
| `steady_heat` | `∇·(k∇T) = 0` | 稳态热传导方程 |
| `laplacian` | `∇²T = 0` | 忽略 k 空间变化的简化扩散 |
| `flux_gradient` | `|∇(k∇T)|²` | 热通量梯度约束 |
| `weak_form` | 3×3×3 模板平均残差 | 弱形式 PDE 约束 |

**核心函数**:
| 函数 | 说明 |
|------|------|
| `_predict_7point()` | 7 点模板温度预测 |
| `compute_steady_heat_residual()` | 稳态热方程残差（谐波平均 k） |
| `compute_laplacian_residual()` | 拉普拉斯残差 |
| `train_pde_ablation()` | 完整训练循环（含 NaN 检测与跳过） |

---

### 3. 评估与分析 / Evaluation & Analysis

#### [test.py](test.py) — 模型测试与评估 / Model Testing & Evaluation

**功能**: 在测试/验证集上评估训练好的模型，计算 MSE/MAE/RMSE/R²，输出论文级别的可视化图表。

**输出图表**:
- `fig_predictions_vs_targets.png` — 预测 vs 真实温度 hexbin 密度散点图
- `fig_error_distribution.png` — 误差分布直方图（含正态拟合）
- `fig_error_spatial_map.png` — 3 个 Z 平面的空间误差分布图

**额外功能**: 全温度场推理耗时基准测试（21,420 网格点的吞吐量测试）

---

#### [cross_validation.py](cross_validation.py) — 交叉验证（泛化性评估） / Cross-Validation (Generalization)

**功能**: 在器官数据上运行 4 种交叉验证策略，评估模型在未见过数据上的泛化能力。

**4 种策略**:
| 策略 | 说明 | Fold 数 |
|------|------|---------|
| S1: Leave-One-Organ-Type-Out | 留一种器官类型作为测试集 | 3 |
| S2: Leave-One-Organ-Sample-Out | 留一个器官样本作为测试集 | 9 |
| S3: Leave-One-Timepoint-Out | 留一个时间点作为测试集 | ~10-30 per organ |
| S4: Time-Segmented | 早期时间点训练，晚期时间点测试 | per sample |

**用法**: `python cross_validation.py --strategies 1,2,3,4 --gpu 0 --epochs 10`

---

#### [physics_consistency.py](physics_consistency.py) — 物理一致性诊断 / Physical Consistency Diagnostics

**功能**: 对模型的全场预测进行 4 项物理一致性检查，验证模型是否隐式学习到物理规律。

**4 项诊断**:
| 诊断项 | 核心检查 | 物理原理 |
|--------|---------|---------|
| 1. 能量守恒 | ∇·(k∇T) 的 RMS 和净通量 | 稳态能量守恒 |
| 2. 热流方向 | q·∇T ≤ 0 违反率，∇×q | 傅里叶定律 |
| 3. 边界自洽 | 边界面温度一致性，材料界面温度跳跃 | 连续性条件 |
| 4. PDE 残差 | 预测场 vs 输入场的 PDE 残差对比 | 相对改善率 |

**输出**: 3 张综合诊断图 + `physics_consistency_results.npz`

---

#### [predict_z13_plane.py](predict_z13_plane.py) — Z 平面温度场预测与可视化 / Z-Plane Prediction & Visualization

**功能**: 在指定的 Z 平面上预测全温度场，与真实值对比，生成可视化结果。

**数据源支持**:
- 推理数据集 (`inference_data_with_full_field`) — 预缩放格式
- 器官数据集 (`processed_organ_datasets`) — 自动缩放

**两种可视化风格**:
- `new` — 对称 ±5°C 误差色阶 + MAE/RMSE 标注
- `classic` — 自动适配误差范围的传统风格

**用法**: `python predict_z13_plane.py --organ heart/heart1 -t 100 -z 17`

---

#### [uncertainty_analysis.py](uncertainty_analysis.py) — MC Dropout 不确定性分析 / Uncertainty Analysis

**功能**: 基于 MC Dropout（Gal & Ghahramani, 2016）的贝叶斯近似，量化模型预测的认知不确定性。对每个查询点执行 N 次随机前向传播，以标准差 σ 作为不确定度估计。

**输出指标**:
| 指标 | 说明 |
|------|------|
| Mean/Median σ | 平均/中位预测不确定度 |
| ECE | 期望校准误差（Expected Calibration Error） |
| 95% CI Coverage | 95% 置信区间覆盖概率 |
| Spearman ρ | 不确定度与误差的相关性 |

**后校准**: 使用温度缩放（scaling）校准原始 MC Dropout σ，使其更准确反映实际误差。

**输出图表**:
- `fig_predictions_vs_targets.png` — 预测 vs 真实（hexbin 密度图）
- `fig_uncertainty_vs_error.png` — 不确定度 vs 绝对误差（Spearman 相关）
- `fig_uncertainty_histogram.png` — 不确定度分布直方图
- `fig_calibration_curve.png` — 校准曲线（可靠性图）
- `fig_spatial_interpolation.png` — 空间插值分布图（预测/真实/误差/不确定度）

---

## 数据流图 / Data Flow

```
原始数据 (Excel .xlsx/.xls)
    │
    ├──> [dataprocess.py] ──> processed_datasets/
    │                              │
    │                              └──> [dataset.py] ──> labeled_data_new/
    │                                                          │
    │                                                          └──> [mix_datasets.py] ──> mixed_data_new/
    │                                                                                        │
    │                                                                           train_data/  val_data/
    │                                                                                │           │
    ├──> [organ_process_dataset.py] ──> processed_organ_datasets/                    │           │
    │         │                                │                                     │           │
    │         └──> organ_labeled_data/ ────────┘                                     │           │
    │                                                                                │           │
    └────────────────────────────────────────────────────────────────────────────────┘           │
                                                                                      │           │
                                                                                      ▼           ▼
                                                                            [train_pde_ablation.py]
                                                                                                │
                                                                                                ▼
                                                                                     model/*.pth
                                                                                        │
                                    ┌───────────────────────────────────────────────────┤
                                    │                       │                           │
                                    ▼                       ▼                           ▼
                            [test.py]              [cross_validation.py]        [physics_consistency.py]
                            [predict_z13_plane.py]                                [uncertainty_analysis.py]
```

---

## 项目结构概览 / Project Structure Overview

```
Supplementary_code_and_data/
├── dataprocess.py              # 仿真数据预处理
├── dataset.py                  # 仿真数据集构建（采样 + 标签创建）
├── organ_process_dataset.py    # 器官数据集处理（核心数据流水线）
├── mix_datasets.py             # 数据集混合与 train/val 分割
├── ablation_models.py          # 消融实验模型定义（通道消融 + 多尺度消融）
├── train_pde_ablation.py       # PDE 残差正则化消融实验（训练 + 评估）
├── test.py                     # 模型测试与评估（指标 + 可视化）
├── cross_validation.py         # 4 策略交叉验证（泛化性评估）
├── physics_consistency.py      # 物理一致性诊断（能量守恒/热流/边界/PDE）
├── predict_z13_plane.py        # Z 平面温度场预测与可视化
├── uncertainty_analysis.py     # MC Dropout 不确定性分析
└── README.md                   # 本文件
```

---

## 使用顺序 / Usage Order

1. **数据准备**:
   ```bash
   python dataprocess.py        # 处理仿真数据 → processed_datasets/
   python organ_process_dataset.py  # 处理器官数据 → processed_organ_datasets/ + organ_labeled_data/
   python dataset.py            # 构建仿真训练数据 → labeled_data_new/
   python mix_datasets.py       # 混合数据 → mixed_data_new/
   ```

2. **训练** (需要主项目的 `net/network.py`):
   ```bash
   python train_pde_ablation.py --pde_type smoothness --epochs 50
   ```

3. **评估**:
   ```bash
   python test.py --model_path model/best_model.pth --test_data_path data/mixed_data_new/val_data
   python cross_validation.py --strategies 1,2,3,4 --epochs 10
   python physics_consistency.py --model_path model/best_model.pth --num_samples 30
   python predict_z13_plane.py --organ liver/liver1 -t 50 -z 17
   python uncertainty_analysis.py -m model/best_model.pth --mc_samples 50
   ```

---

## 参考文献 / References

- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. *ICML 2016*.
- 温度场重构补充材料，2026.
