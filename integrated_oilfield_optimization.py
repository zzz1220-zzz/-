import pandas as pd
import numpy as np
import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from itertools import combinations
import json
from scipy.optimize import differential_evolution

# ==============================================================================
# I. 离散值配置与查找函数 (来自test3)
# ==============================================================================

# 定义 AHP 17 个离散值：{1/9, 1/8, ..., 1/2, 1, 2, ..., 8, 9}
DISCRETE_AHP_VALUES = np.array([
    1/9, 1/8, 1/7, 1/6, 1/5, 1/4, 1/3, 1/2, 1, 
    2, 3, 4, 5, 6, 7, 8, 9
])

def round_to_nearest_discrete(x_continuous, discrete_values):
    """将一个连续值四舍五入到离散值列表中最近的一个。"""
    diff = np.abs(discrete_values - x_continuous)
    nearest_index = np.argmin(diff)
    return discrete_values[nearest_index]

def discretize_x(x_vector, discrete_values):
    """将整个连续解向量 x_vector (12个元素) 离散化。"""
    x_discrete = np.array([
        round_to_nearest_discrete(val, discrete_values) for val in x_vector
    ])
    return x_discrete

# ==============================================================================
# II. 核心数据类与参数配置 (整合自test2和test3)
# ==============================================================================

class OilfieldParams:
    def __init__(self,
                 min_interlayer_thickness=None,
                 min_packer_spacing=None,
                 max_segments=None,
                 min_segment_thickness=None,
                 invalid_efficiency_limit=None,
                 well_radius=None,
                 oil_viscosity=None,
                 water_viscosity=None,
                 kr_params=None):
        # 工艺约束参数（由用户输入）
        self.min_interlayer_thickness = float(min_interlayer_thickness)
        self.min_packer_spacing = float(min_packer_spacing) if min_packer_spacing is not None else 0.0
        self.max_segments = int(max_segments)
        self.min_segment_thickness = float(min_segment_thickness)
        self.invalid_efficiency_limit = float(invalid_efficiency_limit)
        self.well_radius = float(well_radius)
        
        # 流体物性参数（由用户输入）
        self.oil_viscosity = float(oil_viscosity)
        self.water_viscosity = float(water_viscosity)
        
        # 相渗曲线拟合参数（由用户输入）
        if kr_params is None:
            raise ValueError("相渗曲线参数未提供：请填写高/中/低渗的 kro_a, kro_b, krw_a, krw_b")
        self.kr_params = kr_params

class OptimizationData:
    def __init__(self, coeffs, total_well_water, params, target_water_volumes):
        self.coeffs = coeffs
        self.total_well_water = total_well_water
        self.params = params
        self.target_water_volumes = np.array(target_water_volumes)

# ==============================================================================
# III. 数据加载与预处理函数 (整合自test2和test3)
# ==============================================================================

def load_data_from_path(file_path):
    """根据文件扩展名加载数据，支持CSV和Excel。"""
    if file_path.lower().endswith(('.xlsx', '.xls')):
        return pd.read_excel(file_path)
    elif file_path.lower().endswith('.csv'):
        try:
            return pd.read_csv(file_path, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                return pd.read_csv(file_path, encoding='gbk')
            except Exception as e:
                raise Exception(f"无法读取CSV文件: {file_path}。原始错误: {e}")
    else:
        raise ValueError("不支持的文件格式。请使用.xlsx, .xls 或 .csv文件。")

def load_and_preprocess_data(file_path="oilfield_data.xlsx"):
    """数据加载与预处理（来自test2）"""
    df = load_data_from_path(file_path)
    
    # 数据清洗：剔除异常值
    df = df[
        (df["渗透率(mD)"] > 0) & 
        (df["有效厚度(m)"] > 0) & 
        (df["含水饱和度(%)"] >= 0) & (df["含水饱和度(%)"] <= 100) & 
        (df["注采比"] > 0)
    ].reset_index(drop=True)
    
    # 单位转换：含水饱和度转为小数
    df["含水饱和度"] = df["含水饱和度(%)"] / 100.0
    
    # 检查相邻隔层厚度列是否存在
    if "相邻隔层厚度(m)" not in df.columns:
        raise ValueError("数据缺少列：相邻隔层厚度(m)。请在数据中提供相邻小层之间的隔层厚度。")
    
    return df

def extract_plan_and_targets(details_file_path, raw_df_length):
    """从调整详情文件中读取层段划分和目标配注量（来自test3）"""
    details_df = load_data_from_path(details_file_path)
    
    if "配注量(m³/d)" in details_df.columns:
        target_col = "配注量(m³/d)"
    elif "调整配注量(m³/d)" in details_df.columns:
        target_col = "调整配注量(m³/d)"
    else:
        raise ValueError("调整详情文件缺少必需的配注量列，请确保包含'配注量(m³/d)'或'调整配注量(m³/d)'。")

    required_cols = ["包含小层号", target_col]
    if not all(col in details_df.columns for col in required_cols):
        raise ValueError(f"调整详情文件缺少必需的列：{required_cols}。")

    optimal_plan = []
    target_volumes = details_df[target_col].astype(float).tolist()
    total_water = sum(target_volumes)
    
    all_layer_indices = set(range(raw_df_length))
    used_indices = set()
    
    for index, row in details_df.iterrows():
        layers_str = str(row["包含小层号"]).strip().strip('\"')
        current_segment_indices = []
        
        parts = layers_str.split(',')
        for part in parts:
            part = part.strip()
            if not part: continue
            
            if '-' in part:
                try:
                    start, end = map(int, part.split('-'))
                    indices = list(range(start - 1, end))
                except ValueError:
                    raise ValueError(f"层段 {row.get('层段编号', index+1)} 编号格式错误: '{part}'。")
            else:
                try:
                    indices = [int(part) - 1] 
                except ValueError:
                    raise ValueError(f"层段 {row.get('层段编号', index+1)} 编号格式错误: '{part}'.")

            for idx in indices:
                if idx < 0 or idx >= raw_df_length:
                    raise ValueError(f"层号 '{idx + 1}' 超出原始数据范围 (1 到 {raw_df_length})。")
                if idx in used_indices:
                    raise ValueError(f"层号 '{idx + 1}' 在多个层段中重复使用。")
                
                current_segment_indices.append(idx)
                used_indices.add(idx)

        if not current_segment_indices:
             raise ValueError(f"层段 {row.get('层段编号', index+1)} 的'包含小层号'为空。")
             
        optimal_plan.append(sorted(current_segment_indices))

    if used_indices != all_layer_indices:
        missing_layers = sorted(list(all_layer_indices - used_indices))
        raise ValueError(f"未将所有小层分配到层段中！缺失层号: {', '.join([str(i+1) for i in missing_layers])}")
        
    return optimal_plan, target_volumes, total_water

# ==============================================================================
# IV. 渗流阻力计算函数 (来自test2)
# ==============================================================================

def get_relative_permeability(k, sw, kr_params):
    if k >= 500:
        kro = kr_params["high_k"]["kro_a"] * (1 - sw) ** kr_params["high_k"]["kro_b"]
        krw = kr_params["high_k"]["krw_a"] * sw ** kr_params["high_k"]["krw_b"]
    elif k < 50:
        kro = kr_params["low_k"]["kro_a"] * (1 - sw) ** kr_params["low_k"]["kro_b"]
        krw = kr_params["low_k"]["krw_a"] * sw ** kr_params["low_k"]["krw_b"]
    else:
        kro = kr_params["mid_k"]["kro_a"] * (1 - sw) ** kr_params["mid_k"]["kro_b"]
        krw = kr_params["mid_k"]["krw_a"] * sw ** kr_params["mid_k"]["krw_b"]
    return max(kro, 1e-6), max(krw, 1e-6)  # 避免为0

def calc_single_direction_resistance(k, h, sw, muo, muw, rw, d, kr_params, n_step=100):
    resistance = 0.0
    step_length = (d - rw) / n_step  # 积分步长
    
    for i in range(n_step):
        current_k = k
        current_h = h
        kro, krw = get_relative_permeability(current_k, sw, kr_params)
        r_x = 1 / (current_k * current_h * (kro / muo + krw / muw))
        resistance += r_x * step_length
    
    return resistance

def calc_layer_plane_resistance(df, params):
    layer_resistance = []
    
    for idx, row in df.iterrows():
        k = row["渗透率(mD)"]
        h = row["有效厚度(m)"]
        # 检查是否有含水饱和度列，如果没有则使用含水饱和度(%)
        if "含水饱和度" in df.columns:
            sw = row["含水饱和度"]
        else:
            sw = row["含水饱和度(%)"] / 100.0
        n_directions = int(row["连通采油井数"])
        well_distances = [float(x) for x in str(row["各方向注采井距(m)"]).split(",")]
        
        # 计算各方向的渗流阻力
        direction_resistances = []
        for d in well_distances[:n_directions]:
            r_dir = calc_single_direction_resistance(
                k=k, h=h, sw=sw,
                muo=params.oil_viscosity,
                muw=params.water_viscosity,
                rw=params.well_radius,
                d=d,
                kr_params=params.kr_params
            )
            direction_resistances.append(r_dir)
        
        # 多方向并联阻力计算
        if n_directions == 0:
            layer_resistance.append(float("inf"))
        else:
            parallel_resistance = 1 / sum(1 / r for r in direction_resistances if r != 0)
            layer_resistance.append(parallel_resistance)
    
    df["小层渗流阻力"] = layer_resistance
    return df

# ==============================================================================
# V. 层段优化组合函数 (来自test2)
# ==============================================================================

def divide_min_combinations(df, min_interlayer):
    min_units = []
    current_unit = [0]  # 初始单元包含第0个小层
    
    if "相邻隔层厚度(m)" not in df.columns:
        raise ValueError("数据缺少列：相邻隔层厚度(m)")
    interlayer_series = df["相邻隔层厚度(m)"].iloc[:-1]
    if interlayer_series.isnull().any():
        raise ValueError("相邻隔层厚度(m) 存在缺失值，请补全除最后一行外的所有值。")
    try:
        interlayer_thickness = interlayer_series.astype(float).to_numpy()
    except Exception:
        raise ValueError("相邻隔层厚度(m) 应为数值类型。")
    
    for i in range(len(interlayer_thickness)):
        if interlayer_thickness[i] >= min_interlayer:
            min_units.append(current_unit)
            current_unit = [i+1]
        else:
            current_unit.append(i+1)
    min_units.append(current_unit)
    
    return min_units

def parse_isolated_layers(isolated_layers_str):
    if not isolated_layers_str or isolated_layers_str.strip() == "":
        return []
    
    try:
        layer_groups = isolated_layers_str.split("|")
        result_groups = []
        
        for group_str in layer_groups:
            group_str = group_str.strip()
            if not group_str:
                continue
                
            layer_numbers = [int(x.strip()) for x in group_str.split(",") if x.strip()]
            group_indices = []
            for x in layer_numbers:
                if x <= 0:
                    raise ValueError(f"层号必须大于0，发现无效层号：{x}")
                group_indices.append(x - 1)
            
            if group_indices:
                result_groups.append(group_indices)
        
        return result_groups
    except ValueError:
        raise ValueError("必须单独成段的层号格式错误，请使用格式：1,2|3,4,5|6,7（用|分隔不同组合，用逗号分隔同组合内的层）")

def generate_valid_plans(min_units, df, max_segments, min_thickness, min_packer_spacing, isolated_layers=None, progress_callback=None):
    valid_plans = []
    unit_count = len(min_units)
    
    # 计算总组合数量用于进度显示
    total_combinations = 0
    for seg_count in range(1, max_segments + 1):
        if seg_count == 1:
            total_combinations += 1
        else:
            from math import comb
            total_combinations += comb(unit_count - 1, seg_count - 1)
    
    if progress_callback:
        progress_callback(f"开始生成层段组合方案，预计检查{total_combinations}种组合...")
    else:
        print(f"开始生成层段组合方案，预计检查{total_combinations}种组合...")
    checked_count = 0
    
    # 枚举所有可能的段数（1到最大段数）
    for seg_count in range(1, max_segments + 1):
        if seg_count == 1:
            splits = [[]]
        else:
            splits = combinations(range(1, unit_count), seg_count - 1)
        
        for split in splits:
            checked_count += 1
            if checked_count % 1000 == 0:
                progress = (checked_count / total_combinations) * 100
                if progress_callback:
                    progress_callback(f"进度: {checked_count}/{total_combinations} ({progress:.1f}%)")
                else:
                    print(f"进度: {checked_count}/{total_combinations} ({progress:.1f}%)")
            
            plan = []
            start_idx = 0
            valid = True
            
            # 按分割点划分层段
            for split_idx in list(split) + [unit_count]:
                unit_group = min_units[start_idx:split_idx]
                layer_ids = [layer for unit in unit_group for layer in unit]
                total_thickness = df.iloc[layer_ids]["有效厚度(m)"].sum()
                
                # 检查厚度约束
                if total_thickness < min_thickness:
                    valid = False
                    break
                
                # 检查必须单独成段层的约束
                if isolated_layers:
                    for layer_group in isolated_layers:
                        group_in_segment = [layer for layer in layer_ids if layer in layer_group]
                        if group_in_segment:
                            if set(group_in_segment) != set(layer_group) or len(layer_ids) != len(layer_group):
                                valid = False
                                break
                    if not valid:
                        break

                # 计算垂向段厚
                if len(layer_ids) > 0:
                    start_layer = min(layer_ids)
                    end_layer = max(layer_ids)
                    if end_layer > start_layer:
                        interlayer_sum = df["相邻隔层厚度(m)"].iloc[start_layer:end_layer].astype(float).sum()
                    else:
                        interlayer_sum = 0.0
                else:
                    interlayer_sum = 0.0

                segment_vertical_thickness = float(total_thickness) + float(interlayer_sum)
                if segment_vertical_thickness < float(min_packer_spacing):
                    valid = False
                    break
                
                plan.append(layer_ids)
                start_idx = split_idx
            
            if valid and len(plan) == seg_count:
                valid_plans.append(plan)
    
    if progress_callback:
        progress_callback(f"层段组合方案生成完成，共检查{checked_count}种组合，找到{len(valid_plans)}个可行方案")
    else:
        print(f"层段组合方案生成完成，共检查{checked_count}种组合，找到{len(valid_plans)}个可行方案")
    return valid_plans

def select_optimal_plan(valid_plans, df, target_segments=None):
    min_cd = float("inf")
    optimal_plan = None
    plan_cd_list = []
    matched_exact = False

    candidate_plans = valid_plans
    if target_segments is not None:
        try:
            ts = int(target_segments)
            filtered = [p for p in valid_plans if len(p) == ts]
            if filtered:
                candidate_plans = filtered
                matched_exact = True
        except Exception:
            pass
    
    for plan in candidate_plans:
        seg_resistances = []
        for seg_layers in plan:
            avg_resistance = df.iloc[seg_layers]["小层渗流阻力"].mean()
            seg_resistances.append(avg_resistance)
        
        avg_r = np.mean(seg_resistances)
        std_r = np.std(seg_resistances, ddof=1)
        cd = std_r / avg_r if avg_r != 0 else float("inf")
        
        plan_cd_list.append(cd)
        if cd < min_cd:
            min_cd = cd
            optimal_plan = plan
    
    return optimal_plan, min_cd, matched_exact

# ==============================================================================
# VI. AHP权重计算函数 (整合自test2和test3)
# ==============================================================================

def calc_judgment_matrix(upper_tri_values):
    """根据6个上三角元素值计算AHP判断矩阵 (4x4)。"""
    M = np.eye(4)
    # 权重顺序：剩余储量(0), 相对效率(1), 上升速度(2), 注采比(3)
    indices = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    
    for val, (r, c) in zip(upper_tri_values, indices):
        M[r, c] = val
        if val != 0: M[c, r] = 1.0 / val
        else: M[c, r] = 0
    return M

def calc_ahp_weights(upper_tri_values):
    """根据6个上三角元素值计算AHP权重 (特征向量法)。"""
    M = calc_judgment_matrix(upper_tri_values)
    
    # 检查矩阵是否包含 NaN 或 Inf，这在处理 1/0 时可能发生
    if np.any(~np.isfinite(M)):
        # 这种情况下，矩阵特征值计算不稳定，返回平均权重
        return np.ones(4) / 4

    eigenvalues, eigenvectors = np.linalg.eig(M)
    max_eigenvalue_index = np.argmax(eigenvalues.real)
    weight_vector = eigenvectors[:, max_eigenvalue_index].real
    weight_vector = np.abs(weight_vector)
    
    sum_w = np.sum(weight_vector)
    return weight_vector / sum_w if sum_w != 0 else np.ones(4) / 4

def calc_ahp_weights_from_matrix(matrix_list):
    """
    通过计算判断矩阵的最大特征值对应的特征向量来确定权重。
    matrix_list: 包含16个元素的列表，按行优先顺序排列的判断矩阵元素（只使用上三角部分）
    返回：归一化的权重向量（列表）。
    """
    matrix = np.eye(4)
    # 填充矩阵（利用互反关系）
    # 矩阵输入顺序：a11 a12 a13 a14 a21 a22 a23 a24 ... a44 (共16个)
    # 我们只取用户输入的上三角部分（除了主对角线）
    try:
        # matrix_list 的原始顺序是 a11, a12, ..., a14, a21, ...
        
        # 将列表转为4x4矩阵
        M = np.array([float(x) for x in matrix_list]).reshape((4, 4))
        
        # 强制主对角线为1，并检查互反性（以防用户输入不一致，强制使用上三角决定下三角）
        for i in range(4):
            M[i, i] = 1.0
            for j in range(i + 1, 4):
                if M[i, j] != 0:
                    M[j, i] = 1.0 / M[i, j]
                else: # M[i, j] == 0，即用户输入上三角是0
                    raise ValueError("判断矩阵不允许出现0值！")
            
        for i in range(4):
            for j in range(i):
                 if M[i, j] == 0:
                    raise ValueError("判断矩阵不允许出现0值！")
                
    except Exception as e:
        raise ValueError(f"判断矩阵格式错误或出现非数字值: {e}")

    # 计算最大特征值对应的特征向量
    try:
        eigenvalues, eigenvectors = np.linalg.eig(M)
        # 找到最大特征值（实部最大）
        max_eigenvalue_index = np.argmax(eigenvalues.real)
        # 取对应的特征向量
        weight_vector = eigenvectors[:, max_eigenvalue_index].real
        # 确保所有权重都是正数（AHP要求）
        weight_vector = np.abs(weight_vector)
        # 归一化特征向量
        weight_vector = weight_vector / np.sum(weight_vector)
    except np.linalg.LinAlgError:
        raise ValueError("判断矩阵计算特征值失败，请检查输入是否合理。")
        
    return weight_vector.tolist()

# ==============================================================================
# VII. 注水量计算函数 (来自test2)
# ==============================================================================

def calc_adjustment_coefficients(df, optimal_plan):
    coeffs = []
    
    for seg_layers in optimal_plan:
        seg_data = df.iloc[seg_layers]
        
        # 1. 剩余储量系数a1
        total_reserve = df["剩余地质储量(10^4t)"].sum()
        seg_reserve = seg_data["剩余地质储量(10^4t)"].sum()
        a1 = seg_reserve / total_reserve if total_reserve != 0 else 0
        
        # 2. 相对注水效率系数a2
        well_avg_efficiency = df["注水效率(%)"].mean()
        seg_avg_efficiency = seg_data["注水效率(%)"].mean()
        a2 = seg_avg_efficiency / well_avg_efficiency if well_avg_efficiency != 0 else 0
        
        # 3. 含水率上升速度系数a3
        well_avg_df = df["含水率上升速度(%)"].mean()
        seg_avg_df = seg_data["含水率上升速度(%)"].mean()
        df_diff = seg_avg_df - well_avg_df
        if df_diff <= 0:
            a3 = 1.0
        elif 0 < df_diff <= 5:
            a3 = 0.8
        else:
            a3 = 0.5
        
        # 4. 合理注采比系数a4
        seg_avg_rip = seg_data["注采比"].mean()
        if seg_avg_rip > 1.25:
            a4 = 0.8
        elif 1.0 <= seg_avg_rip <= 1.25:
            a4 = 1.0
        else:
            a4 = 1.25
        
        coeffs.append({"a1": a1, "a2": a2, "a3": a3, "a4": a4, "seg_avg_efficiency": seg_avg_efficiency})
    
    return coeffs

def calc_segment_water_volume(df, optimal_plan, coeffs, total_well_water, params, weights_valid, weights_invalid):
    segment_water = []
    numerators = []
    
    # weights_valid 和 weights_invalid 现在是AHP计算出的权重向量 [w1, w2, w3, w4]
    w_valid = weights_valid
    w_invalid = weights_invalid
    
    # 计算各层段分子项
    for i, (seg_layers, coeff) in enumerate(zip(optimal_plan, coeffs)):
        seg_avg_efficiency = df.iloc[seg_layers]["注水效率(%)"].mean()
        
        # 确定系数权重
        if seg_avg_efficiency < params.invalid_efficiency_limit/100:
            w = w_invalid
        else:
            w = w_valid
        
        # 计算分子： (w1 * a1) * (w2 * a2) * (w3 * a3) * (w4 * a4)
        num = (w[0] * coeff["a1"]) * (w[1] * coeff["a2"]) * (w[2] * coeff["a3"]) * (w[3] * coeff["a4"])
        numerators.append(num)
    
    # 计算各层段配注量
    total_numerator = sum(numerators)
    if total_numerator == 0:
        return [total_well_water / len(optimal_plan)] * len(optimal_plan)
    
    for num in numerators:
        water = (num / total_numerator) * total_well_water
        segment_water.append(water)
    
    return segment_water

# ==============================================================================
# VIII. 优化目标函数 (来自test3)
# ==============================================================================

def ahp_mse_objective_discrete(x, data_container, discrete_values=DISCRETE_AHP_VALUES):
    """
    全局优化的目标函数：最小化 MSE。
    关键：在计算前强制将 x 向量离散化到 17 个 AHP 标准值中。
    """
    try:
        # 1. 强制离散化 x 向量
        x_discrete = discretize_x(x, discrete_values)
        
        x_valid, x_invalid = x_discrete[:6], x_discrete[6:]
        weights_valid = calc_ahp_weights(x_valid)
        weights_invalid = calc_ahp_weights(x_invalid)
        
        # 检查权重是否有效，避免除以零
        if np.sum(weights_valid) == 0 or np.sum(weights_invalid) == 0: return 1e10 

        calculated_water = calc_segment_water_volume_optimization(
            coeffs=data_container.coeffs,
            total_well_water=data_container.total_well_water,
            params=data_container.params,
            weights_valid=weights_valid,
            weights_invalid=weights_invalid
        )

        error = np.array(calculated_water) - data_container.target_water_volumes
        mse = np.mean(error**2)
        
        return mse
    except Exception:
        # 捕获可能由 np.linalg.eig 引起的警告或异常
        return 1e10

def calc_segment_water_volume_optimization(coeffs, total_well_water, params, weights_valid, weights_invalid):
    """根据AHP权重计算配注量（用于优化）。"""
    numerators = []
    threshold = params.invalid_efficiency_limit/100
    
    for coeff in coeffs:
        is_invalid = coeff["seg_avg_efficiency"] < threshold
        w = weights_invalid if is_invalid else weights_valid
        
        # 配注量计算公式: Q_seg ∝ (W1*a1) * (W2*a2) * (W3*a3) * (W4*a4)
        num = (w[0] * coeff["a1"]) * (w[1] * coeff["a2"]) * (w[2] * coeff["a3"]) * (w[3] * coeff["a4"])
        numerators.append(num)
    
    total_numerator = sum(numerators)
    if total_numerator == 0:
        return [total_well_water / len(coeffs)] * len(coeffs) if coeffs else []
    
    return [(num / total_numerator) * total_well_water for num in numerators]

# ==============================================================================
# IX. 结果输出函数 (整合自test2和test3)
# ==============================================================================

def output_results(df, optimal_plan, coeffs, segment_water, min_cd, total_well_water, data_path):
    # 1. 整理结果数据框
    result_data = []
    for seg_idx, (seg_layers, coeff, water) in enumerate(zip(optimal_plan, coeffs, segment_water)):
        seg_data = df.iloc[seg_layers]
        result_data.append({
            "层段编号": seg_idx + 1,
            "包含小层号": ",".join([str(x+1) for x in seg_layers]),  # 小层号从1开始
            "层段有效厚度(m)": seg_data["有效厚度(m)"].sum(),
            "平均渗流阻力": seg_data["小层渗流阻力"].mean(),
            "剩余储量系数(a1)": round(coeff["a1"], 4),
            "相对注水效率系数(a2)": round(coeff["a2"], 4),
            "含水率上升速度系数(a3)": coeff["a3"],
            "合理注采比系数(a4)": coeff["a4"],
            "配注量(m³/d)": round(water, 2)
        })
    
    result_df = pd.DataFrame(result_data)
    # 添加汇总信息
    summary_df = pd.DataFrame({
        "项目": ["单井总配注量(m³/d)", "最优方案渗流阻力变异系数(Cd)", "层段总数"],
        "数值": [total_well_water, round(min_cd, 4), len(optimal_plan)]
    })
    
    # 输出到Excel，保存到原数据文件目录下的"调整结果"子文件夹
    base_name = os.path.splitext(os.path.basename(data_path))[0]
    src_dir = os.path.dirname(data_path)
    out_dir = os.path.join(src_dir, "调整结果")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    out_path = os.path.join(out_dir, f"{base_name}调整结果.xlsx")
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        result_df.to_excel(writer, sheet_name="层段调整详情", index=False)
        summary_df.to_excel(writer, sheet_name="汇总信息", index=False)
        df.to_excel(writer, sheet_name="原始数据", index=False)
    
    print(f"最优方案：{len(optimal_plan)}个层段，渗流阻力变异系数Cd={min_cd:.4f}")
    return out_path

def output_results_fit_matrix(df, optimal_plan, coeffs, segment_water, total_well_water, data_path, fit_result):
    """将拟合结果写入Excel文件，主要输出AHP判断矩阵。"""
    
    summary_data = [
        ("单井总配注量(m³/d)", total_well_water), 
        ("拟合最小均方误差(MSE)", round(fit_result['min_mse'], 6)), 
        ("拟合层段总数", len(optimal_plan))
    ]
    summary_df = pd.DataFrame(summary_data, columns=["项目", "数值"])
    
    criteria_headers = ["剩余储量", "相对效率", "上升速度", "注采比"]
    
    # ------------------ 1. 最佳AHP权重向量 (W1-W4) ------------------
    w_headers = [h + "(W)" for h in criteria_headers]
    weights_data = [
        ["最佳有效层权重", *[round(w, 4) for w in fit_result['best_w_valid']]],
        ["最佳无效层权重", *[round(w, 4) for w in fit_result['best_w_invalid']]]
    ]
    weights_df = pd.DataFrame(weights_data, columns=["类型", *w_headers])
    
    # ------------------ 2. 有效层段判断矩阵 (M_valid) ------------------
    matrix_valid = calc_judgment_matrix(np.array(fit_result['best_x_valid']))
    matrix_valid_df = pd.DataFrame(np.round(matrix_valid, 4), columns=criteria_headers)
    matrix_valid_df.insert(0, "与有效层段的比较", criteria_headers)
    
    # ------------------ 3. 无效层段判断矩阵 (M_invalid) ------------------
    matrix_invalid = calc_judgment_matrix(np.array(fit_result['best_x_invalid']))
    matrix_invalid_df = pd.DataFrame(np.round(matrix_invalid, 4), columns=criteria_headers)
    matrix_invalid_df.insert(0, "与无效层段的比较", criteria_headers)

    # ------------------ 4. 拟合配注量对比表 ------------------
    target_volumes = fit_result['target_volumes']
    
    fit_contrast_data = []
    invalid_limit = fit_result['invalid_efficiency_limit'] / 100.0 # 从 fit_result 中获取界限并转为小数

    for seg_idx, (target_q, fit_q) in enumerate(zip(target_volumes, segment_water)):
        coeff = coeffs[seg_idx]
        avg_efficiency = coeff["seg_avg_efficiency"]
        status = "无效" if avg_efficiency < invalid_limit else "有效"
        
        fit_contrast_data.append({
            "层段编号": seg_idx + 1,
            "层段类型": status,
            "平均注水效率(%)": round(avg_efficiency, 2),
            "目标配注量(m³/d)": round(target_q, 2),
            "拟合配注量(m³/d)": round(fit_q, 2),
            "相对误差(%)": round((fit_q - target_q) / target_q * 100, 2) if target_q != 0 else np.nan
        })
    fit_contrast_df = pd.DataFrame(fit_contrast_data)
    
    # 文件路径和保存
    base_name = os.path.splitext(os.path.basename(data_path))[0]
    out_dir = os.path.join(os.path.dirname(data_path), f"{base_name}_AHP权重反推结果")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{base_name}_AHP权重反推结果_离散矩阵版.xlsx")
    
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="拟合汇总信息", index=False)
        weights_df.to_excel(writer, sheet_name="最佳AHP权重向量", index=False)
        matrix_valid_df.to_excel(writer, sheet_name="有效层段判断矩阵", index=False)
        matrix_invalid_df.to_excel(writer, sheet_name="无效层段判断矩阵", index=False)
        fit_contrast_df.to_excel(writer, sheet_name="配注量对比与效率", index=False)
        
    return out_path

# ==============================================================================
# X. 主程序执行函数 (来自test2)
# ==============================================================================

# 全局取消标志位（控制所有任务中断）
cancel_flag = False

def run_pipeline(data_path,
                 total_well_water,
                 params,
                 weights_valid, 
                 weights_invalid, 
                 target_segments=None,
                 isolated_layers_str=None,
                 progress_callback=None):
    global cancel_flag
    try:
        # 1. 数据加载与预处理
        if cancel_flag:
            raise Exception("任务已取消")
        df = load_and_preprocess_data(data_path)
        
        # 2. 计算小层渗流阻力
        if cancel_flag:
            raise Exception("任务已取消")
        df = calc_layer_plane_resistance(df, params)
        
        # 3. 层段优化组合
        if cancel_flag:
            raise Exception("任务已取消")
        min_units = divide_min_combinations(df, params.min_interlayer_thickness)
        isolated_layers = parse_isolated_layers(isolated_layers_str) if isolated_layers_str else []
        
        if cancel_flag:
            raise Exception("任务已取消")
        valid_plans = generate_valid_plans(
            min_units=min_units,
            df=df,
            max_segments=params.max_segments,
            min_thickness=params.min_segment_thickness,
            min_packer_spacing=params.min_packer_spacing,
            isolated_layers=isolated_layers,
            progress_callback=progress_callback
        )
        
        if cancel_flag:
            raise Exception("任务已取消")
        if not valid_plans:
            raise ValueError("未找到符合工艺约束的层段组合方案，请调整工艺参数！")
        
        if cancel_flag:
            raise Exception("任务已取消")
        optimal_plan, min_cd, matched_exact = select_optimal_plan(valid_plans, df, target_segments=target_segments)
        
        # 4. 注水量计算
        if cancel_flag:
            raise Exception("任务已取消")
        coeffs = calc_adjustment_coefficients(df, optimal_plan)
        
        if cancel_flag:
            raise Exception("任务已取消")
        segment_water = calc_segment_water_volume(
            df=df,
            optimal_plan=optimal_plan,
            coeffs=coeffs,
            total_well_water=total_well_water,
            params=params,
            weights_valid=weights_valid,
            weights_invalid=weights_invalid
        )
        
        # 5. 输出
        if cancel_flag:
            raise Exception("任务已取消")
        out_path = output_results(df, optimal_plan, coeffs, segment_water, min_cd, total_well_water, data_path)
        
        return {
            "df": df,
            "optimal_plan": optimal_plan,
            "coeffs": coeffs,
            "segment_water": segment_water,
            "min_cd": min_cd,
            "matched_exact": matched_exact,
            "output_path": out_path
        }
    except Exception as e:
        # 捕获取消异常，避免显示错误弹窗
        if str(e) == "任务已取消":
            raise  # 重新抛出，让上层处理取消状态
        else:
            raise

# ==============================================================================
# XI. 统一GUI界面
# ==============================================================================

class IntegratedOilfieldOptimizationGUI:
    def __init__(self, master):
        self.master = master
        master.title("油田注水优化系统 - 集成版")
        master.geometry("1200x800")
        
        # 创建主框架
        self.main_frame = ttk.Frame(master)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # 创建标签页
        self.notebook = ttk.Notebook(self.main_frame)
        self.notebook.pack(fill="both", expand=True)
        
        # 创建两个标签页
        self.optimization_frame = ttk.Frame(self.notebook)
        self.ahp_fitting_frame = ttk.Frame(self.notebook)
        
        self.notebook.add(self.optimization_frame, text="注水层段优化")
        self.notebook.add(self.ahp_fitting_frame, text="AHP权重反推")
        
        # 初始化两个模块
        self._setup_optimization_tab()
        self._setup_ahp_fitting_tab()
        
        # 全局变量
        self.cancel_flag = False
        
    def _setup_optimization_tab(self):
        """设置注水层段优化标签页"""
        # 创建滚动区域
        canvas = tk.Canvas(self.optimization_frame, highlightthickness=0)
        vscroll = tk.Scrollbar(self.optimization_frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)
        vscroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        
        self.opt_frame = tk.Frame(canvas)
        canvas.create_window((0, 0), window=self.opt_frame, anchor="nw")
        
        def _on_frame_configure(event=None):
            try:
                canvas.configure(scrollregion=canvas.bbox("all"))
            except Exception:
                pass
        self.opt_frame.bind("<Configure>", _on_frame_configure)
        
        # 鼠标滚轮绑定
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # 数据文件选择
        tk.Label(self.opt_frame, text="数据文件(Excel)").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        self.data_path_var = tk.StringVar(value="")
        tk.Entry(self.opt_frame, textvariable=self.data_path_var, width=40).grid(row=0, column=1, sticky="w", padx=6, pady=4)
        
        def pick_file():
            path = filedialog.askopenfilename(title="选择数据文件", filetypes=[("Excel", "*.xlsx;*.xls")])
            if path:
                self.data_path_var.set(path)
        tk.Button(self.opt_frame, text="选择...", command=pick_file).grid(row=0, column=2, padx=6)
        
        # 参数输入
        row_count = 1
        self.opt_params_vars = {}
        
        params_config = [
            ("单井总配注量(m³/d)", "total_well_water", ""),
            ("最小隔层厚度(m)", "min_interlayer_thickness", ""),
            ("封隔器最小间隔(m)", "min_packer_spacing", ""),
            ("最大分注段数", "max_segments", ""),
            ("期望分段数(可选)", "target_segments", ""),
            ("必须单独成段的层号", "isolated_layers", ""),
            ("层段最小有效厚度(m)", "min_segment_thickness", ""),
            ("无效循环效率界限(%)", "invalid_efficiency_limit", ""),
            ("水井半径(m)", "well_radius", ""),
            ("原油黏度(mPa·s)", "oil_viscosity", ""),
            ("地层水黏度(mPa·s)", "water_viscosity", ""),
        ]
        
        for label, key, default in params_config:
            tk.Label(self.opt_frame, text=label).grid(row=row_count, column=0, sticky="w", padx=6, pady=4)
            var = tk.StringVar(value=default)
            entry = tk.Entry(self.opt_frame, textvariable=var, width=18)
            entry.grid(row=row_count, column=1, sticky="w", padx=6, pady=4)
            self.opt_params_vars[key] = var
            row_count += 1
        
        # 相渗曲线参数
        tk.Label(self.opt_frame, text="相渗曲线参数").grid(row=row_count, column=0, columnspan=3, sticky="w", padx=6, pady=(10,4))
        row_count += 1
        
        kr_frame = tk.Frame(self.opt_frame)
        kr_frame.grid(row=row_count, column=0, columnspan=3, sticky="w")
        row_count += 1
        
        # 相渗参数表格
        tk.Label(kr_frame, text="区间").grid(row=0, column=0, padx=6, sticky="w")
        tk.Label(kr_frame, text="kro_a").grid(row=0, column=1, padx=6)
        tk.Label(kr_frame, text="kro_b").grid(row=0, column=2, padx=6)
        tk.Label(kr_frame, text="krw_a").grid(row=0, column=3, padx=6)
        tk.Label(kr_frame, text="krw_b").grid(row=0, column=4, padx=6)
        
        kr_params = ["high_k", "mid_k", "low_k"]
        kr_labels = ["高渗(≥500mD)", "中渗(50-500mD)", "低渗(<50mD)"]
        
        for i, (param, label) in enumerate(zip(kr_params, kr_labels)):
            tk.Label(kr_frame, text=label).grid(row=i+1, column=0, padx=6, sticky="w")
            for j, suffix in enumerate(["kro_a", "kro_b", "krw_a", "krw_b"]):
                key = f"kr_{param}_{suffix}"
                var = tk.StringVar(value="")
                entry = tk.Entry(kr_frame, textvariable=var, width=8)
                entry.grid(row=i+1, column=j+1)
                self.opt_params_vars[key] = var
        
        # AHP权重判断矩阵
        tk.Label(self.opt_frame, text="AHP权重判断矩阵").grid(row=row_count, column=0, columnspan=3, sticky="w", padx=6, pady=(10,4))
        row_count += 1
        
        # 有效层判断矩阵
        self._setup_ahp_matrix(self.opt_frame, row_count, "有效层权重判断矩阵", "weights_valid")
        row_count += 6
        
        # 无效层判断矩阵
        self._setup_ahp_matrix(self.opt_frame, row_count, "无效层权重判断矩阵", "weights_invalid")
        row_count += 6
        
        # 运行按钮
        self.opt_run_btn = tk.Button(self.opt_frame, text="开始优化", command=self._run_optimization, width=15)
        self.opt_run_btn.grid(row=row_count, column=0, columnspan=2, pady=20, padx=6)
        
        self.opt_cancel_btn = tk.Button(self.opt_frame, text="取消", command=self._cancel_optimization, width=15, state=tk.DISABLED)
        self.opt_cancel_btn.grid(row=row_count, column=2, pady=20, padx=6)
        
        # 进度显示
        self.opt_progress_var = tk.StringVar(value="准备就绪")
        tk.Label(self.opt_frame, textvariable=self.opt_progress_var, fg="blue", wraplength=600).grid(row=row_count+1, column=0, columnspan=3, sticky="w", padx=6, pady=4)
    
    def _setup_ahp_fitting_tab(self):
        """设置AHP权重反推标签页"""
        # 创建滚动区域
        canvas = tk.Canvas(self.ahp_fitting_frame, highlightthickness=0)
        vscroll = tk.Scrollbar(self.ahp_fitting_frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)
        vscroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        
        self.ahp_frame = tk.Frame(canvas)
        canvas.create_window((0, 0), window=self.ahp_frame, anchor="nw")
        
        def _on_frame_configure(event=None):
            try:
                canvas.configure(scrollregion=canvas.bbox("all"))
            except Exception:
                pass
        self.ahp_frame.bind("<Configure>", _on_frame_configure)
        
        # 鼠标滚轮绑定
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # 文件选择
        tk.Label(self.ahp_frame, text="原始数据文件").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        self.ahp_raw_data_var = tk.StringVar(value="")
        tk.Entry(self.ahp_frame, textvariable=self.ahp_raw_data_var, width=40).grid(row=0, column=1, columnspan=2, sticky="w", padx=6, pady=4)
        
        def pick_raw_file():
            path = filedialog.askopenfilename(title="选择原始数据文件", filetypes=[("数据文件", "*.xlsx;*.xls;*.csv")])
            if path:
                self.ahp_raw_data_var.set(path)
        tk.Button(self.ahp_frame, text="选择...", command=pick_raw_file).grid(row=0, column=3, padx=6)
        
        tk.Label(self.ahp_frame, text="层段调整详情文件").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        self.ahp_details_var = tk.StringVar(value="")
        tk.Entry(self.ahp_frame, textvariable=self.ahp_details_var, width=40).grid(row=1, column=1, columnspan=2, sticky="w", padx=6, pady=4)
        
        def pick_details_file():
            path = filedialog.askopenfilename(title="选择层段调整详情文件", filetypes=[("数据文件", "*.xlsx;*.xls;*.csv")])
            if path:
                self.ahp_details_var.set(path)
        tk.Button(self.ahp_frame, text="选择...", command=pick_details_file).grid(row=1, column=3, padx=6)
        
        # 参数输入
        tk.Label(self.ahp_frame, text="无效效率界限(%)").grid(row=2, column=0, sticky="w", padx=6, pady=4)
        self.ahp_invalid_limit_var = tk.StringVar(value="0")
        tk.Entry(self.ahp_frame, textvariable=self.ahp_invalid_limit_var, width=18).grid(row=2, column=1, sticky="w", padx=6, pady=4)
        
        # 加载按钮
        self.ahp_load_btn = tk.Button(self.ahp_frame, text="加载文件并计算系数", command=self._load_ahp_data, width=20)
        self.ahp_load_btn.grid(row=3, column=0, columnspan=2, pady=10, padx=6)
        
        # 状态显示
        self.ahp_status_var = tk.StringVar(value="等待选择文件...")
        tk.Label(self.ahp_frame, textvariable=self.ahp_status_var, fg="blue", wraplength=600).grid(row=4, column=0, columnspan=4, sticky="w", padx=6, pady=4)
        
        # 目标配注量显示区域
        self.ahp_target_frame = tk.Frame(self.ahp_frame)
        self.ahp_target_frame.grid(row=5, column=0, columnspan=4, sticky="ew", padx=6, pady=10)
        
        # 拟合按钮
        self.ahp_fit_btn = tk.Button(self.ahp_frame, text="开始AHP权重反推", command=self._run_ahp_fitting, width=20, state=tk.DISABLED)
        self.ahp_fit_btn.grid(row=6, column=0, columnspan=2, pady=10, padx=6)
        
        self.ahp_cancel_btn = tk.Button(self.ahp_frame, text="取消拟合", command=self._cancel_ahp_fitting, width=15, state=tk.DISABLED)
        self.ahp_cancel_btn.grid(row=6, column=2, pady=10, padx=6)
        
        # 拟合进度显示
        self.ahp_progress_var = tk.StringVar(value="等待文件加载完成...")
        tk.Label(self.ahp_frame, textvariable=self.ahp_progress_var, fg="darkgreen", wraplength=600).grid(row=7, column=0, columnspan=4, sticky="w", padx=6, pady=4)
        
        # 结果显示区域
        self.ahp_result_frame = tk.Frame(self.ahp_frame, relief=tk.GROOVE, borderwidth=2, padx=10, pady=5)
        self.ahp_result_frame.grid(row=8, column=0, columnspan=4, sticky="ew", padx=6, pady=10)
        
        tk.Label(self.ahp_result_frame, text="最小误差 (MSE):").grid(row=0, column=0, sticky="w")
        self.ahp_mse_var = tk.StringVar(value="---")
        tk.Label(self.ahp_result_frame, textvariable=self.ahp_mse_var, fg="red").grid(row=0, column=1, sticky="w")
        
        # 判断矩阵显示区域
        self._setup_ahp_result_display()
        
        # 存储AHP拟合相关数据
        self.ahp_df = None
        self.ahp_optimal_plan = None
        self.ahp_coeffs = None
        self.ahp_target_volumes = []
        self.ahp_total_water = 0.0
        self.ahp_cancel_event = threading.Event()
    
    def _setup_ahp_matrix(self, parent, row_start, title, prefix):
        """设置AHP判断矩阵输入"""
        tk.Label(parent, text=title).grid(row=row_start, column=0, columnspan=3, sticky="w", padx=6, pady=(10,4))
        
        matrix_frame = tk.Frame(parent)
        matrix_frame.grid(row=row_start + 1, column=0, columnspan=4, sticky="w", padx=6)
        
        # 列头
        headers = ["剩余储量", "相对效率", "上升速度", "注采比"]
        for c, h in enumerate(headers):
            tk.Label(matrix_frame, text=h).grid(row=0, column=c+1, padx=4, pady=2, sticky="e")
        
        # 行头和输入框
        matrix_vars = []
        for r in range(4):
            tk.Label(matrix_frame, text=headers[r]).grid(row=r+1, column=0, padx=4, pady=2, sticky="w")
            row_vars = []
            for c in range(4):
                var = tk.StringVar(value="1.0")
                entry = tk.Entry(matrix_frame, textvariable=var, width=6)
                entry.grid(row=r+1, column=c+1, padx=2, pady=2)
                
                # 主对角线设为只读
                if r == c:
                    var.set("1.0")
                    entry.config(state='readonly', disabledforeground='black')
                
                row_vars.append(var)
            matrix_vars.append(row_vars)
        
        # 存储矩阵变量
        setattr(self, f"{prefix}_matrix_vars", matrix_vars)
    
    def _setup_ahp_result_display(self):
        """设置AHP结果显示区域"""
        criteria_headers = ["指标", "剩余储量", "相对注水效率", "含水率上升速度", "合理注采比"]
        
        # 有效层段判断矩阵
        tk.Label(self.ahp_result_frame, text="最佳有效层判断矩阵:", font=('Arial', 10, 'bold')).grid(row=1, column=0, sticky="w", pady=(10, 5), columnspan=5)
        
        for c, header in enumerate(criteria_headers):
            tk.Label(self.ahp_result_frame, text=header).grid(row=2, column=c, padx=2, pady=2, sticky="nsew")
        
        self.ahp_m_valid_vars = [[tk.StringVar(value="---") for _ in range(4)] for _ in range(4)]
        row_labels = ["剩余储量", "相对注水效率", "含水率上升速度", "合理注采比"]
        
        for r in range(4):
            tk.Label(self.ahp_result_frame, text=row_labels[r]).grid(row=r+3, column=0, padx=2, pady=2, sticky="nsew")
            for c in range(4):
                tk.Label(self.ahp_result_frame, textvariable=self.ahp_m_valid_vars[r][c], relief=tk.RIDGE, width=12).grid(row=r+3, column=c+1, padx=2, pady=2)
        
        # 无效层段判断矩阵
        row_offset = 7
        tk.Label(self.ahp_result_frame, text="最佳无效层判断矩阵:", font=('Arial', 10, 'bold')).grid(row=row_offset, column=0, sticky="w", pady=(10, 5), columnspan=5)
        
        for c, header in enumerate(criteria_headers):
            tk.Label(self.ahp_result_frame, text=header).grid(row=row_offset+1, column=c, padx=2, pady=2, sticky="nsew")
        
        self.ahp_m_invalid_vars = [[tk.StringVar(value="---") for _ in range(4)] for _ in range(4)]
        
        for r in range(4):
            tk.Label(self.ahp_result_frame, text=row_labels[r]).grid(row=r+row_offset+2, column=0, padx=2, pady=2, sticky="nsew")
            for c in range(4):
                tk.Label(self.ahp_result_frame, textvariable=self.ahp_m_invalid_vars[r][c], relief=tk.RIDGE, width=12).grid(row=r+row_offset+2, column=c+1, padx=2, pady=2)
    
    def _run_optimization(self):
        """运行注水层段优化"""
        self.opt_run_btn.config(state=tk.DISABLED)
        self.opt_cancel_btn.config(state=tk.NORMAL)
        self.cancel_flag = False
        
        threading.Thread(target=self._run_optimization_thread, daemon=True).start()
    
    def _run_optimization_thread(self):
        """注水层段优化线程"""
        try:
            # 验证参数
            required_params = ["total_well_water", "min_interlayer_thickness", "min_packer_spacing", 
                             "max_segments", "min_segment_thickness", "invalid_efficiency_limit",
                             "well_radius", "oil_viscosity", "water_viscosity"]
            
            for param in required_params:
                if not self.opt_params_vars[param].get().strip():
                    raise ValueError(f"请填写{param}")
            
            # 组装相渗参数
            kr_params = {}
            for param_type in ["high_k", "mid_k", "low_k"]:
                kr_params[param_type] = {}
                for suffix in ["kro_a", "kro_b", "krw_a", "krw_b"]:
                    key = f"kr_{param_type}_{suffix}"
                    kr_params[param_type][suffix] = float(self.opt_params_vars[key].get())
            
            # 创建参数对象
            params = OilfieldParams(
                min_interlayer_thickness=self.opt_params_vars["min_interlayer_thickness"].get(),
                min_packer_spacing=self.opt_params_vars["min_packer_spacing"].get(),
                max_segments=self.opt_params_vars["max_segments"].get(),
                min_segment_thickness=self.opt_params_vars["min_segment_thickness"].get(),
                invalid_efficiency_limit=self.opt_params_vars["invalid_efficiency_limit"].get(),
                well_radius=self.opt_params_vars["well_radius"].get(),
                oil_viscosity=self.opt_params_vars["oil_viscosity"].get(),
                water_viscosity=self.opt_params_vars["water_viscosity"].get(),
                kr_params=kr_params
            )
            
            # 计算AHP权重
            weights_valid_list = []
            weights_invalid_list = []
            
            for r in range(4):
                for c in range(4):
                    weights_valid_list.append(self.weights_valid_matrix_vars[r][c].get())
                    weights_invalid_list.append(self.weights_invalid_matrix_vars[r][c].get())
            
            weights_valid = calc_ahp_weights_from_matrix(weights_valid_list)
            weights_invalid = calc_ahp_weights_from_matrix(weights_invalid_list)
            
            # 定义进度回调
            def update_progress(message):
                if self.cancel_flag:
                    raise Exception("任务已取消")
                self.opt_progress_var.set(message)
                self.master.update()
            
            # 运行优化
            result = run_pipeline(
                data_path=self.data_path_var.get(),
                total_well_water=float(self.opt_params_vars["total_well_water"].get()),
                params=params,
                weights_valid=weights_valid,
                weights_invalid=weights_invalid,
                target_segments=int(self.opt_params_vars["target_segments"].get()) if self.opt_params_vars["target_segments"].get().strip() else None,
                isolated_layers_str=self.opt_params_vars["isolated_layers"].get(),
                progress_callback=update_progress
            )
            
            self.opt_progress_var.set(f"优化完成！结果已保存到: {result['output_path']}")
            messagebox.showinfo("优化完成", f"优化完成！\nCd={result['min_cd']:.4f}\n结果已保存到: {result['output_path']}")
            
        except Exception as e:
            if str(e) != "任务已取消":
                self.opt_progress_var.set(f"错误：{str(e)}")
                messagebox.showerror("优化错误", str(e))
            else:
                self.opt_progress_var.set("任务已取消")
        finally:
            self.opt_run_btn.config(state=tk.NORMAL)
            self.opt_cancel_btn.config(state=tk.DISABLED)
    
    def _cancel_optimization(self):
        """取消优化"""
        self.cancel_flag = True
        self.opt_progress_var.set("正在取消任务...")
    
    def _load_ahp_data(self):
        """加载AHP拟合数据"""
        self.ahp_load_btn.config(state=tk.DISABLED)
        threading.Thread(target=self._load_ahp_data_thread, daemon=True).start()
    
    def _load_ahp_data_thread(self):
        """加载AHP拟合数据线程"""
        try:
            raw_data_path = self.ahp_raw_data_var.get()
            details_path = self.ahp_details_var.get()
            
            if not os.path.exists(raw_data_path) or not os.path.exists(details_path):
                raise FileNotFoundError("原始数据文件或层段调整详情文件不存在。")
            
            self.ahp_status_var.set("正在加载原始数据...")
            raw_df = load_data_from_path(raw_data_path)
            self.ahp_df = load_and_preprocess_data(raw_data_path)
            
            self.ahp_status_var.set("正在解析层段划分...")
            self.ahp_optimal_plan, self.ahp_target_volumes, self.ahp_total_water = \
                extract_plan_and_targets(details_path, len(self.ahp_df))
            
            self.ahp_status_var.set("正在计算系数...")
            self.ahp_coeffs = calc_adjustment_coefficients(self.ahp_df, self.ahp_optimal_plan)
            
            # 更新目标配注量显示
            self._update_ahp_target_display()
            
            self.ahp_status_var.set(f"数据加载完成！共 {len(self.ahp_optimal_plan)} 段")
            self.ahp_fit_btn.config(state=tk.NORMAL)
            
        except Exception as e:
            self.ahp_status_var.set(f"错误：{str(e)}")
            messagebox.showerror("数据加载错误", str(e))
        finally:
            self.ahp_load_btn.config(state=tk.NORMAL)
    
    def _update_ahp_target_display(self):
        """更新AHP目标配注量显示"""
        for widget in self.ahp_target_frame.winfo_children():
            widget.destroy()
        
        tk.Label(self.ahp_target_frame, text=f"目标配注量（共 {len(self.ahp_optimal_plan)} 段）：").pack(anchor="w")
        
        for i, volume in enumerate(self.ahp_target_volumes):
            frame = tk.Frame(self.ahp_target_frame)
            frame.pack(fill="x", pady=2)
            tk.Label(frame, text=f"层段 {i+1}:").pack(side="left")
            tk.Label(frame, text=f"{volume:.2f} m³/d", relief=tk.RIDGE, width=15).pack(side="left", padx=5)
    
    def _run_ahp_fitting(self):
        """运行AHP权重反推"""
        if not self.ahp_optimal_plan:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
        
        self.ahp_fit_btn.config(state=tk.DISABLED)
        self.ahp_cancel_btn.config(state=tk.NORMAL)
        self.ahp_cancel_event.clear()
        
        threading.Thread(target=self._run_ahp_fitting_thread, daemon=True).start()
    
    def _run_ahp_fitting_thread(self):
        """AHP权重反推线程"""
        try:
            # 创建参数对象
            params = OilfieldParams(
                min_interlayer_thickness=0,  # 这些参数在反推中不需要
                min_packer_spacing=0,
                max_segments=10,
                min_segment_thickness=0,
                invalid_efficiency_limit=float(self.ahp_invalid_limit_var.get()),
                well_radius=0.05,
                oil_viscosity=10.0,
                water_viscosity=1.0,
                kr_params={"high_k": {"kro_a": 1.0, "kro_b": 2.0, "krw_a": 1.0, "krw_b": 2.0},
                          "mid_k": {"kro_a": 1.0, "kro_b": 2.0, "krw_a": 1.0, "krw_b": 2.0},
                          "low_k": {"kro_a": 1.0, "kro_b": 2.0, "krw_a": 1.0, "krw_b": 2.0}}
            )
            
            # 创建优化数据容器
            data_container = OptimizationData(
                coeffs=self.ahp_coeffs,
                total_well_water=self.ahp_total_water,
                params=params,
                target_water_volumes=self.ahp_target_volumes
            )
            
            # 设置优化参数
            bounds = [(1/9, 9)] * 12
            max_iter = 2000
            
            self.ahp_progress_var.set(f"开始AHP权重反推优化...")
            
            # 运行优化
            result = differential_evolution(
                func=ahp_mse_objective_discrete,
                bounds=bounds,
                args=(data_container, DISCRETE_AHP_VALUES),
                maxiter=max_iter,
                popsize=30,
                disp=False,
                polish=False,
                workers=-1
            )
            
            if self.ahp_cancel_event.is_set():
                raise Exception("任务已取消")
            
            # 处理结果
            best_x_discrete = discretize_x(result.x, DISCRETE_AHP_VALUES)
            weights_valid = calc_ahp_weights(best_x_discrete[:6])
            weights_invalid = calc_ahp_weights(best_x_discrete[6:])
            
            final_mse = ahp_mse_objective_discrete(best_x_discrete, data_container, DISCRETE_AHP_VALUES)
            
            fit_result = {
                "min_mse": final_mse,
                "best_w_valid": weights_valid.tolist(),
                "best_w_invalid": weights_invalid.tolist(),
                "target_volumes": self.ahp_target_volumes,
                "best_x_valid": best_x_discrete[:6].tolist(),
                "best_x_invalid": best_x_discrete[6:].tolist(),
                "invalid_efficiency_limit": params.invalid_efficiency_limit
            }
            
            # 更新结果显示
            self._update_ahp_result_display(fit_result)
            
            # 计算拟合配注量
            best_water = calc_segment_water_volume_optimization(
                self.ahp_coeffs, self.ahp_total_water, params,
                fit_result['best_w_valid'], fit_result['best_w_invalid']
            )
            
            # 输出结果文件
            out_path = output_results_fit_matrix(
                df=self.ahp_df, optimal_plan=self.ahp_optimal_plan, coeffs=self.ahp_coeffs,
                segment_water=best_water, total_well_water=self.ahp_total_water,
                data_path=self.ahp_details_var.get(), fit_result=fit_result
            )
            
            self.ahp_progress_var.set(f"AHP权重反推完成！MSE: {final_mse:.6f}")
            messagebox.showinfo("反推完成", f"AHP权重反推完成！\n最小MSE: {final_mse:.6f}\n结果已保存到: {out_path}")
            
        except Exception as e:
            if str(e) != "任务已取消":
                self.ahp_progress_var.set(f"错误：{str(e)}")
                messagebox.showerror("反推错误", str(e))
            else:
                self.ahp_progress_var.set("任务已取消")
        finally:
            self.ahp_fit_btn.config(state=tk.NORMAL)
            self.ahp_cancel_btn.config(state=tk.DISABLED)
    
    def _update_ahp_result_display(self, fit_result):
        """更新AHP结果显示"""
        self.ahp_mse_var.set(f"{fit_result['min_mse']:.6f}")
        
        # 更新有效层段判断矩阵
        matrix_valid = calc_judgment_matrix(np.array(fit_result['best_x_valid']))
        for r in range(4):
            for c in range(4):
                self.ahp_m_valid_vars[r][c].set(f"{matrix_valid[r, c]:.4f}")
        
        # 更新无效层段判断矩阵
        matrix_invalid = calc_judgment_matrix(np.array(fit_result['best_x_invalid']))
        for r in range(4):
            for c in range(4):
                self.ahp_m_invalid_vars[r][c].set(f"{matrix_invalid[r, c]:.4f}")
    
    def _cancel_ahp_fitting(self):
        """取消AHP拟合"""
        self.ahp_cancel_event.set()
        self.ahp_progress_var.set("正在取消，请等待...")

# ==============================================================================
# XII. 主程序入口
# ==============================================================================

def main():
    root = tk.Tk()
    app = IntegratedOilfieldOptimizationGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()