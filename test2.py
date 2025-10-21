import pandas as pd
import numpy as np
from itertools import combinations
import json
import os
import sys
import threading
from tkinter import filedialog, messagebox

# -------------------------- 1. 基础参数配置（根据实际油田数据修改） --------------------------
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

# -------------------------- 2. 数据输入与预处理 --------------------------
def load_and_preprocess_data(file_path="oilfield_data.xlsx"):
    df = pd.read_excel(file_path)
    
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

# -------------------------- 3. 小层渗流阻力计算 --------------------------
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
        # 新增：检测取消标志位，中断渗流阻力计算
        if cancel_flag:
            raise Exception("任务已取消")
        
        current_k = k
        current_h = h
        kro, krw = get_relative_permeability(current_k, sw, kr_params)
        r_x = 1 / (current_k * current_h * (kro / muo + krw / muw))
        resistance += r_x * step_length
    
    return resistance

def calc_layer_plane_resistance(df, params):
    layer_resistance = []
    
    for idx, row in df.iterrows():
        # 新增：检测取消标志位，中断层段阻力计算
        if cancel_flag:
            raise Exception("任务已取消")
        
        k = row["渗透率(mD)"]
        h = row["有效厚度(m)"]
        sw = row["含水饱和度"]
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

# -------------------------- 4. 注水层段优化组合 --------------------------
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
        # 新增：检测取消标志位，中断最小组合划分
        if cancel_flag:
            raise Exception("任务已取消")
        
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
        # 新增：检测取消标志位，中断组合生成
        if cancel_flag:
            raise Exception("任务已取消")
        
        if seg_count == 1:
            splits = [[]]
        else:
            splits = combinations(range(1, unit_count), seg_count - 1)
        
        for split in splits:
            # 新增：检测取消标志位，中断组合检查
            if cancel_flag:
                raise Exception("任务已取消")
            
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
        # 新增：检测取消标志位，中断最优方案选择
        if cancel_flag:
            raise Exception("任务已取消")
        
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

# -------------------------- 5. 层段注水量定量计算 --------------------------
def calc_ahp_weights(matrix_list):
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


def calc_adjustment_coefficients(df, optimal_plan):
    coeffs = []
    
    for seg_layers in optimal_plan:
        # 新增：检测取消标志位，中断系数计算
        if cancel_flag:
            raise Exception("任务已取消")
        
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
        
        coeffs.append({"a1": a1, "a2": a2, "a3": a3, "a4": a4})
    
    return coeffs

def calc_segment_water_volume(df, optimal_plan, coeffs, total_well_water, params, weights_valid, weights_invalid):
    segment_water = []
    numerators = []
    
    # weights_valid 和 weights_invalid 现在是AHP计算出的权重向量 [w1, w2, w3, w4]
    w_valid = weights_valid
    w_invalid = weights_invalid
    
    # 计算各层段分子项
    for i, (seg_layers, coeff) in enumerate(zip(optimal_plan, coeffs)):
        # 新增：检测取消标志位，中断注水量计算
        if cancel_flag:
            raise Exception("任务已取消")
        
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

# -------------------------- 6. 结果输出 --------------------------
def output_results(df, optimal_plan, coeffs, segment_water, min_cd, total_well_water, data_path):
    # 新增：检测取消标志位，中断结果输出
    if cancel_flag:
        raise Exception("任务已取消")
    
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
    
    # 输出到Excel，保存到原数据文件目录下的“调整结果”子文件夹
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


# -------------------------- 7. GUI 与主程序执行 --------------------------
# 新增：全局取消标志位（控制所有任务中断）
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
        output_results(df, optimal_plan, coeffs, segment_water, min_cd, total_well_water, data_path)
        
        return {
            "df": df,
            "optimal_plan": optimal_plan,
            "coeffs": coeffs,
            "segment_water": segment_water,
            "min_cd": min_cd,
            "matched_exact": matched_exact
        }
    except Exception as e:
        # 捕获取消异常，避免显示错误弹窗
        if str(e) == "任务已取消":
            raise  # 重新抛出，让上层处理取消状态
        else:
            raise


def launch_gui():
    global cancel_flag
    import tkinter as tk
    from tkinter import filedialog, messagebox
    import sys

    root = tk.Tk()
    root.title("注水调整")
    try:
        root.geometry("980x720")
    except Exception:
        pass

    # 持久化：读取/保存用户参数
    def _program_dir():
        try:
            base = os.path.dirname(sys.executable)
            if base and os.path.isdir(base):
                return base
        except Exception:
            pass
        if '__file__' in globals():
            return os.path.dirname(__file__)
        return os.getcwd()

    CONFIG_PATH = os.path.join(_program_dir(), "user_params.json")

    def load_config():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def save_config(data):
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    cfg = load_config()

    # 变量变更时自动保存
    def bind_autosave(var, key):
        def _cb(*_):
            cfg[key] = var.get()
            save_config(cfg)
        var.trace_add("write", _cb)


    # 工具函数
    def add_labeled_entry(parent, label_text, row, default_value=""):
        tk.Label(parent, text=label_text).grid(row=row, column=0, sticky="w", padx=6, pady=4)
        var = tk.StringVar(value=str(default_value))
        entry = tk.Entry(parent, textvariable=var, width=18)
        entry.grid(row=row, column=1, sticky="w", padx=6, pady=4)
        return var

    # 可滚动区域
    container = tk.Frame(root)
    container.pack(fill="both", expand=True)
    canvas = tk.Canvas(container, highlightthickness=0)
    vscroll = tk.Scrollbar(container, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vscroll.set)
    vscroll.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    frm = tk.Frame(canvas)
    canvas.create_window((0, 0), window=frm, anchor="nw")

    def _on_frame_configure(event=None):
        try:
            canvas.configure(scrollregion=canvas.bbox("all"))
        except Exception:
            pass
    frm.bind("<Configure>", _on_frame_configure)

    # 鼠标滚轮绑定（Windows）
    def _on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
    canvas.bind_all("<MouseWheel>", _on_mousewheel)

    # 数据文件 (行 0)
    tk.Label(frm, text="数据文件(Excel)").grid(row=0, column=0, sticky="w", padx=6, pady=4)
    data_path_var = tk.StringVar(value=cfg.get("data_path", ""))
    tk.Entry(frm, textvariable=data_path_var, width=28).grid(row=0, column=1, sticky="w", padx=6, pady=4)
    bind_autosave(data_path_var, "data_path")

    def pick_file():
        path = filedialog.askopenfilename(title="选择数据文件", filetypes=[("Excel", "*.xlsx;*.xls")])
        if path:
            data_path_var.set(path)
    tk.Button(frm, text="选择...", command=pick_file).grid(row=0, column=2, padx=6)

    # 参数输入 (行 1-11)
    row_count = 1
    # 注意：这里的 key 必须是唯一的，我使用变量名作为 cfg key
    total_water_var = add_labeled_entry(frm, "单井总配注量(m³/d)", row_count, cfg.get("total_well_water", "")); row_count += 1
    min_interlayer_var = add_labeled_entry(frm, "最小隔层厚度(m)", row_count, cfg.get("min_interlayer_thickness", "")); row_count += 1
    min_packer_spacing_var = add_labeled_entry(frm, "封隔器最小间隔(m)", row_count, cfg.get("min_packer_spacing", "")); row_count += 1
    max_segments_var = add_labeled_entry(frm, "最大分注段数", row_count, cfg.get("max_segments", "")); row_count += 1
    target_segments_var = add_labeled_entry(frm, "期望分段数(可选，默认全局最优)", row_count, cfg.get("target_segments", "")); row_count += 1
    isolated_layers_var = add_labeled_entry(frm, "必须单独成段的层号(可选，格式：1,2|3,4,5|10,11)", row_count, cfg.get("isolated_layers", "")); row_count += 1
    min_seg_thk_var = add_labeled_entry(frm, "层段最小有效厚度(m)", row_count, cfg.get("min_segment_thickness", "")); row_count += 1
    invalid_limit_var = add_labeled_entry(frm, "无效循环效率界限(%)", row_count, cfg.get("invalid_efficiency_limit", "")); row_count += 1
    well_radius_var = add_labeled_entry(frm, "水井半径(m)", row_count, cfg.get("well_radius", "")); row_count += 1
    oil_mu_var = add_labeled_entry(frm, "原油黏度(mPa·s)", row_count, cfg.get("oil_viscosity", "")); row_count += 1
    water_mu_var = add_labeled_entry(frm, "地层水黏度(mPa·s)", row_count, cfg.get("water_viscosity", "")); row_count += 1
    
    bind_autosave(total_water_var, "total_well_water")
    bind_autosave(target_segments_var, "target_segments")
    bind_autosave(isolated_layers_var, "isolated_layers")
    bind_autosave(min_interlayer_var, "min_interlayer_thickness")
    bind_autosave(min_packer_spacing_var, "min_packer_spacing")
    bind_autosave(max_segments_var, "max_segments")
    bind_autosave(min_seg_thk_var, "min_segment_thickness")
    bind_autosave(invalid_limit_var, "invalid_efficiency_limit")
    bind_autosave(well_radius_var, "well_radius")
    bind_autosave(oil_mu_var, "oil_viscosity")
    bind_autosave(water_mu_var, "water_viscosity")

   
    # 相渗曲线参数输入
    tk.Label(frm, text="相渗曲线参数(油相相对渗透率kro=kro_a*(1-含水饱和度)^kro_b || 水相相对渗透率krw=krw_a*含水饱和度^krw_b)").grid(row=row_count, column=0, columnspan=3, sticky="w", padx=6, pady=(10,4)); row_count += 1
    kr_frame = tk.Frame(frm)
    kr_frame.grid(row=row_count, column=0, columnspan=3, sticky="w"); row_count += 1

    # 表头
    tk.Label(kr_frame, text="区间").grid(row=0, column=0, padx=6, sticky="w")
    tk.Label(kr_frame, text="kro_a").grid(row=0, column=1, padx=6)
    tk.Label(kr_frame, text="kro_b").grid(row=0, column=2, padx=6)
    tk.Label(kr_frame, text="krw_a").grid(row=0, column=3, padx=6)
    tk.Label(kr_frame, text="krw_b").grid(row=0, column=4, padx=6)

    # high_k ≥500mD
    tk.Label(kr_frame, text="高渗(≥500mD)").grid(row=1, column=0, padx=6, sticky="w")
    hk_kro_a = tk.StringVar(value=cfg.get("kr_high_kro_a", "")); hk_kro_b = tk.StringVar(value=cfg.get("kr_high_kro_b", "")); hk_krw_a = tk.StringVar(value=cfg.get("kr_high_krw_a", "")); hk_krw_b = tk.StringVar(value=cfg.get("kr_high_krw_b", ""))
    tk.Entry(kr_frame, textvariable=hk_kro_a, width=8).grid(row=1, column=1)
    tk.Entry(kr_frame, textvariable=hk_kro_b, width=8).grid(row=1, column=2)
    tk.Entry(kr_frame, textvariable=hk_krw_a, width=8).grid(row=1, column=3)
    tk.Entry(kr_frame, textvariable=hk_krw_b, width=8).grid(row=1, column=4)

    # mid_k 50-500mD
    tk.Label(kr_frame, text="中渗(50-500mD)").grid(row=2, column=0, padx=6, sticky="w")
    mk_kro_a = tk.StringVar(value=cfg.get("kr_mid_kro_a", "")); mk_kro_b = tk.StringVar(value=cfg.get("kr_mid_kro_b", "")); mk_krw_a = tk.StringVar(value=cfg.get("kr_mid_krw_a", "")); mk_krw_b = tk.StringVar(value=cfg.get("kr_mid_krw_b", ""))
    tk.Entry(kr_frame, textvariable=mk_kro_a, width=8).grid(row=2, column=1)
    tk.Entry(kr_frame, textvariable=mk_kro_b, width=8).grid(row=2, column=2)
    tk.Entry(kr_frame, textvariable=mk_krw_a, width=8).grid(row=2, column=3)
    tk.Entry(kr_frame, textvariable=mk_krw_b, width=8).grid(row=2, column=4)

    # low_k <50mD
    tk.Label(kr_frame, text="低渗(<50mD)").grid(row=3, column=0, padx=6, sticky="w")
    lk_kro_a = tk.StringVar(value=cfg.get("kr_low_kro_a", "")); lk_kro_b = tk.StringVar(value=cfg.get("kr_low_kro_b", "")); lk_krw_a = tk.StringVar(value=cfg.get("kr_low_krw_a", "")); lk_krw_b = tk.StringVar(value=cfg.get("kr_low_krw_b", ""))
    tk.Entry(kr_frame, textvariable=lk_kro_a, width=8).grid(row=3, column=1)
    tk.Entry(kr_frame, textvariable=lk_kro_b, width=8).grid(row=3, column=2)
    tk.Entry(kr_frame, textvariable=lk_krw_a, width=8).grid(row=3, column=3)
    tk.Entry(kr_frame, textvariable=lk_krw_b, width=8).grid(row=3, column=4)
    
    bind_autosave(hk_kro_a, "kr_high_kro_a"); bind_autosave(hk_kro_b, "kr_high_kro_b"); bind_autosave(hk_krw_a, "kr_high_krw_a"); bind_autosave(hk_krw_b, "kr_high_krw_b")
    bind_autosave(mk_kro_a, "kr_mid_kro_a"); bind_autosave(mk_kro_b, "kr_mid_kro_b"); bind_autosave(mk_krw_a, "kr_mid_krw_a"); bind_autosave(mk_krw_b, "kr_mid_krw_b")
    bind_autosave(lk_kro_a, "kr_low_kro_a"); bind_autosave(lk_kro_b, "kr_low_kro_b"); bind_autosave(lk_krw_a, "kr_low_krw_a"); bind_autosave(lk_krw_b, "kr_low_krw_b")


    # 权重判断矩阵输入 (新部分)
    # 系数顺序：a1: 剩余储量, a2: 相对注水效率, a3: 含水率上升速度, a4: 合理注采比
    headers_ahp = ["剩余储量", "相对注水效率", "含水率上升速度", "合理注采比"]
    
    matrix_vars_valid = [] # 4x4 = 16个变量
    matrix_vars_invalid = [] # 4x4 = 16个变量
    
    def setup_matrix_ui(parent_frm, row_start, title, matrix_vars, prefix):
        tk.Label(parent_frm, text=title).grid(row=row_start, column=0, sticky="w", padx=6, pady=(10,4))
        matrix_frm = tk.Frame(parent_frm)
        matrix_frm.grid(row=row_start + 1, column=0, columnspan=4, sticky="w", padx=6)
        
        # 列头
        for c, h in enumerate(headers_ahp):
            tk.Label(matrix_frm, text=h).grid(row=0, column=c+1, padx=4, pady=2, sticky="e")
        # 行头
        for r, h in enumerate(headers_ahp):
            tk.Label(matrix_frm, text=h).grid(row=r+1, column=0, padx=4, pady=2, sticky="w")
            
        for r in range(4):
            for c in range(4):
                default_val = cfg.get(f"{prefix}_matrix_{r}_{c}", "1.0")
                var = tk.StringVar(value=default_val)
                entry = tk.Entry(matrix_frm, textvariable=var, width=6)
                entry.grid(row=r+1, column=c+1, padx=2, pady=2)
                
                # 强制主对角线为1
                if r == c:
                    var.set("1.0")
                    entry.config(state='readonly', disabledforeground='black') # 禁用但保持黑色文字
                
                # 绑定互反关系 (只绑定上三角，当上三角变化时更新下三角)
                if r < c:
                    def update_reciprocal(r_idx, c_idx, val_var, matrix_vars_list):
                        def _cb(*_):
                            try:
                                val = float(val_var.get())
                                # 找到互反元素 (c_idx, r_idx)
                                reciprocal_var_idx = c_idx * 4 + r_idx
                                reciprocal_var = matrix_vars_list[reciprocal_var_idx]
                                
                                # 临时解禁 (下三角的 Entry)
                                entry_r_c = matrix_frm.grid_slaves(row=c_idx + 1, column=r_idx + 1)[0]
                                entry_r_c.config(state=tk.NORMAL)
                                
                                if val == 0:
                                    # 如果上三角为0，理论上是错误输入，但防止崩溃先设为0
                                    reciprocal_var.set("0.0") 
                                    entry_r_c.config(state='readonly')
                                else:
                                    reciprocal_var.set(f"{1.0 / val:.4f}")
                                    entry_r_c.config(state='readonly') # 下三角强制只读
                                
                                # 存储配置 (只存储上三角和对角线的值，下三角的值通过计算得出)
                                cfg[f"{prefix}_matrix_{r_idx}_{c_idx}"] = val_var.get()
                                save_config(cfg)
                            except ValueError:
                                # 忽略非数字输入
                                pass 
                            except Exception:
                                pass
                        return _cb
                    var.trace_add("write", update_reciprocal(r, c, var, matrix_vars))

                # 绑定自动保存 (主对角线和上三角的元素)
                def bind_matrix_autosave(r_idx, c_idx, var):
                    def _cb(*_):
                        # 只有上三角元素（包括对角线）需要直接存储
                        if r_idx <= c_idx:
                            cfg[f"{prefix}_matrix_{r_idx}_{c_idx}"] = var.get()
                        save_config(cfg)
                    var.trace_add("write", _cb)
                bind_matrix_autosave(r, c, var)
                
                matrix_vars.append(var)
        
        # 强制设置下三角元素为互反值并设为只读
        for r in range(4):
            for c in range(r):
                upper_tri_var = matrix_vars[c * 4 + r] # 上三角元素 (c, r)
                lower_tri_var = matrix_vars[r * 4 + c] # 下三角元素 (r, c)
                
                entry_r_c = matrix_frm.grid_slaves(row=r + 1, column=c + 1)[0]
                
                try:
                    val = float(upper_tri_var.get())
                    if val != 0:
                        lower_tri_var.set(f"{1.0 / val:.4f}")
                        entry_r_c.config(state='readonly', disabledforeground='gray')
                    else:
                         lower_tri_var.set("0.0")
                         entry_r_c.config(state='readonly', disabledforeground='gray')
                except ValueError:
                    entry_r_c.config(state='readonly', disabledforeground='gray')

    # 有效层判断矩阵 
    row_count += 1
    setup_matrix_ui(frm, row_count, "有效层权重判断矩阵 (AHP:1/9-9)", matrix_vars_valid, "weights_valid"); row_count += 2
    
    # 无效层判断矩阵
    setup_matrix_ui(frm, row_count, "无效层权重判断矩阵 (AHP:1/9-9)", matrix_vars_invalid, "weights_invalid"); row_count += 2

    # 进度显示区域
    tk.Label(frm, text="运行状态").grid(row=997, column=0, sticky="w", padx=6, pady=4)
    progress_var = tk.StringVar(value="准备就绪")
    progress_label = tk.Label(frm, textvariable=progress_var, fg="blue", wraplength=400)
    progress_label.grid(row=997, column=1, columnspan=2, sticky="w", padx=6, pady=4)

    # 运行按钮回调（启动子线程）
    def on_run():
        run_btn.config(state=tk.DISABLED)
        cancel_btn.config(state=tk.NORMAL)
        threading.Thread(target=run_task, daemon=True).start()
    
    # 新增：取消按钮回调函数
    def on_cancel():
        global cancel_flag
        cancel_flag = True
        progress_var.set("正在取消任务...")
        root.update()

    # 运行和取消按钮
    run_btn = tk.Button(frm, text="运行", command=on_run, width=12)
    run_btn.grid(row=999, column=2, pady=12, sticky="e")

    cancel_btn = tk.Button(frm, text="取消", command=on_cancel, width=12, state=tk.DISABLED)  # 初始禁用
    cancel_btn.grid(row=999, column=3, pady=12, sticky="e")
    
    # 新增：任务执行函数（移到子线程中运行）
    def run_task():
        global cancel_flag
        try:
            # 更新进度显示
            progress_var.set("正在验证参数...")
            root.update()  # 强制更新GUI
            
            # 基本校验
            required = {
                "data_path": data_path_var.get(),
                "total_well_water": total_water_var.get(),
                "min_interlayer_thickness": min_interlayer_var.get(),
                "min_packer_spacing": min_packer_spacing_var.get(),
                "max_segments": max_segments_var.get(),
                "min_segment_thickness": min_seg_thk_var.get(),
                "invalid_efficiency_limit": invalid_limit_var.get(),
                "well_radius": well_radius_var.get(),
                "oil_viscosity": oil_mu_var.get(),
                "water_viscosity": water_mu_var.get(),
                "kr_high_kro_a": hk_kro_a.get(), "kr_high_kro_b": hk_kro_b.get(), "kr_high_krw_a": hk_krw_a.get(), "kr_high_krw_b": hk_krw_b.get(),
                "kr_mid_kro_a": mk_kro_a.get(), "kr_mid_kro_b": mk_kro_b.get(), "kr_mid_krw_a": mk_krw_a.get(), "kr_mid_krw_b": mk_krw_b.get(),
                "kr_low_kro_a": lk_kro_a.get(), "kr_low_kro_b": lk_kro_b.get(), "kr_low_krw_a": lk_krw_a.get(), "kr_low_krw_b": lk_krw_b.get(),
            }
            empty_fields = [k for k, v in required.items() if str(v).strip() == ""]
            if empty_fields:
                # 重新映射用户友好的字段名
                name_map = {
                    "data_path": "数据文件路径",
                    "total_well_water": "单井总配注量",
                    "min_interlayer_thickness": "最小隔层厚度",
                    "min_packer_spacing": "封隔器最小间隔",
                    "max_segments": "最大分注段数",
                    "min_segment_thickness": "层段最小有效厚度",
                    "invalid_efficiency_limit": "无效循环效率界限",
                    "well_radius": "水井半径",
                    "oil_viscosity": "原油黏度",
                    "water_viscosity": "地层水黏度",
                    "kr_high_kro_a": "高渗kro_a", "kr_high_kro_b": "高渗kro_b", "kr_high_krw_a": "高渗krw_a", "kr_high_krw_b": "高渗krw_b",
                    "kr_mid_kro_a": "中渗kro_a", "kr_mid_kro_b": "中渗kro_b", "kr_mid_krw_a": "中渗krw_a", "kr_mid_krw_b": "中渗krw_b",
                    "kr_low_kro_a": "低渗kro_a", "kr_low_kro_b": "低渗kro_b", "kr_low_krw_a": "低渗krw_a", "kr_low_krw_b": "低渗krw_b",
                }
                user_friendly_names = [name_map.get(k, k) for k in empty_fields]
                raise ValueError("以下参数未填写：" + ", ".join(user_friendly_names))

            # 组装相渗参数
            def f4(a, b, c, d):
                return {"kro_a": float(a.get()), "kro_b": float(b.get()), "krw_a": float(c.get()), "krw_b": float(d.get())}
            kr_params = {
                "high_k": f4(hk_kro_a, hk_kro_b, hk_krw_a, hk_krw_b),
                "mid_k": f4(mk_kro_a, mk_kro_b, mk_krw_a, mk_krw_b),
                "low_k": f4(lk_kro_a, lk_kro_b, lk_krw_a, lk_krw_b),
            }

            params = OilfieldParams(
                min_interlayer_thickness=min_interlayer_var.get(),
                min_packer_spacing=min_packer_spacing_var.get(),
                max_segments=max_segments_var.get(),
                min_segment_thickness=min_seg_thk_var.get(),
                invalid_efficiency_limit=invalid_limit_var.get(),
                well_radius=well_radius_var.get(),
                oil_viscosity=oil_mu_var.get(),
                water_viscosity=water_mu_var.get(),
                kr_params=kr_params,
            )
            total_w = float(total_water_var.get())
            
            # --- 解析判断矩阵并计算权重向量 (AHP) ---
            weights_valid_list = [v.get() for v in matrix_vars_valid]
            weights_invalid_list = [v.get() for v in matrix_vars_invalid]

            weights_valid = calc_ahp_weights(weights_valid_list)
            weights_invalid = calc_ahp_weights(weights_invalid_list)
            # ----------------------------------------
            
            # 定义进度回调函数（含取消检测）
            def update_progress(message):
                if cancel_flag:
                    raise Exception("任务已取消")
                progress_var.set(message)
                root.update()
            
            progress_var.set("开始运行计算...")
            root.update()
            
            result = run_pipeline(
                data_path=data_path_var.get(),
                total_well_water=total_w,
                params=params,
                weights_valid=weights_valid,
                weights_invalid=weights_invalid,
                target_segments=int(target_segments_var.get()) if str(target_segments_var.get()).strip() != "" else None,
                isolated_layers_str=isolated_layers_var.get(),
                progress_callback=update_progress
            )
            progress_var.set("计算完成！结果保存在文件同目录。")
            root.update()
            
            if str(target_segments_var.get()).strip() != "" and not result.get("matched_exact", False):
                messagebox.showwarning(
                    "提示",
                    f"未找到恰好为 {target_segments_var.get()} 段的可行方案，已为你选择全局最优方案（段数={len(result['optimal_plan'])}，Cd={result['min_cd']:.4f}）。\n\n建议：增加分界点或放宽厚度/间距/最大段数约束。"
                )
            else:
                messagebox.showinfo("完成", f"运行完成！Cd={result['min_cd']:.4f}，结果已写入Excel。")
        except Exception as e:
            # 捕获取消导致的异常
            if str(e) == "任务已取消":
                progress_var.set("任务已取消")
            else:
                progress_var.set(f"错误：{str(e)}")
                messagebox.showerror("错误", str(e))
        finally:
            # 无论成功/失败/取消，重置按钮状态和取消标志
            global cancel_flag
            cancel_flag = False  # 重置标志位
            root.update()
            run_btn.config(state=tk.NORMAL)
            cancel_btn.config(state=tk.DISABLED)

    root.mainloop()


# -------------------------- 7. 主程序执行 --------------------------
def main():
    # 默认启动图形界面
    launch_gui()

if __name__ == "__main__":
    main()