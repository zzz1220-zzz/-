import pandas as pd
import numpy as np
import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from scipy.optimize import differential_evolution

# ==============================================================================
# I. 离散值配置与查找函数 (NEW)
# ==============================================================================

# 定义 AHP 17 个离散值：{1/9, 1/8, ..., 1/2, 1, 2, ..., 8, 9}
DISCRETE_AHP_VALUES = np.array([
    1/9, 1/8, 1/7, 1/6, 1/5, 1/4, 1/3, 1/2, 1, 
    2, 3, 4, 5, 6, 7, 8, 9
])

def round_to_nearest_discrete(x_continuous, discrete_values):
    """将一个连续值四舍五入到离散值列表中最近的一个。"""
    # 计算 x 与离散值列表中所有值的绝对差
    diff = np.abs(discrete_values - x_continuous)
    # 找到最小差值对应的索引
    nearest_index = np.argmin(diff)
    # 返回对应的离散值
    return discrete_values[nearest_index]

def discretize_x(x_vector, discrete_values):
    """将整个连续解向量 x_vector (12个元素) 离散化。"""
    # 确保返回一个 numpy 数组
    x_discrete = np.array([
        round_to_nearest_discrete(val, discrete_values) for val in x_vector
    ])
    return x_discrete

# ==============================================================================
# II. 核心数据加载与解析函数 (不变)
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

def extract_plan_and_targets(details_file_path, raw_df_length):
    """从调整详情文件中读取层段划分和目标配注量。"""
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

class OilfieldParams:
    def __init__(self, invalid_efficiency_limit):
        self.invalid_efficiency_limit = float(invalid_efficiency_limit)
        self.oil_viscosity = 10.0
        self.water_viscosity = 1.0
        self.well_radius = 0.05
        default_kr = {"kro_a": 1.0, "kro_b": 2.0, "krw_a": 1.0, "krw_b": 2.0}
        self.kr_params = {"high_k": default_kr, "mid_k": default_kr, "low_k": default_kr}

def load_and_preprocess_data(df):
    """数据预处理：检查必需列和过滤无效行。"""
    df = df[
        (df["渗透率(mD)"] > 0) & (df["有效厚度(m)"] > 0) & 
        (df["含水饱和度(%)"] >= 0) & (df["含水饱和度(%)"] <= 100) & 
        (df["注采比"] > 0)
    ].reset_index(drop=True)
    df["含水饱和度"] = df["含水饱和度(%)"] / 100.0
    
    required_for_ai = ["剩余地质储量(10^4t)", "注水效率(%)", "含水率上升速度(%)", "注采比"]
    for col in required_for_ai:
        if col not in df.columns:
            raise ValueError(f"原始数据文件缺少计算系数所需的列：{col}")
            
    return df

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

def calc_adjustment_coefficients(df, optimal_plan):
    """计算每个层段的 a1, a2, a3, a4 固定系数。"""
    coeffs = []
    for seg_layers in optimal_plan:
        seg_data = df.iloc[seg_layers]
        
        # 1. 剩余储量系数a1: 相对值
        total_reserve = df["剩余地质储量(10^4t)"].sum()
        a1 = seg_data["剩余地质储量(10^4t)"].sum() / total_reserve if total_reserve != 0 else 0
        
        # 2. 相对注水效率系数a2: 相对值
        well_avg_efficiency = df["注水效率(%)"].mean()
        seg_avg_efficiency = seg_data["注水效率(%)"].mean()
        a2 = seg_avg_efficiency / well_avg_efficiency if well_avg_efficiency != 0 else 0
        
        # 3. 含水率上升速度系数a3: 分级固定
        well_avg_df = df["含水率上升速度(%)"].mean()
        seg_avg_df = seg_data["含水率上升速度(%)"].mean()
        df_diff = seg_avg_df - well_avg_df
        a3 = 1.0 if df_diff <= 0 else (0.8 if 0 < df_diff <= 5 else 0.5)
        
        # 4. 合理注采比系数a4: 分级固定
        seg_avg_rip = seg_data["注采比"].mean()
        a4 = 0.8 if seg_avg_rip > 1.25 else (1.0 if 1.0 <= seg_avg_rip <= 1.25 else 1.25)
        
        # !! 关键：将 seg_avg_efficiency 存储下来用于 GUI 展示和判断无效层段
        coeffs.append({"a1": a1, "a2": a2, "a3": a3, "a4": a4, "seg_avg_efficiency": seg_avg_efficiency})
    
    return coeffs

def calc_segment_water_volume(coeffs, total_well_water, params, weights_valid, weights_invalid):
    """根据AHP权重计算配注量。"""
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
# III. 全局优化目标函数 (MODIFIED)
# ==============================================================================

class OptimizationData:
    def __init__(self, coeffs, total_well_water, params, target_water_volumes):
        self.coeffs = coeffs
        self.total_well_water = total_well_water
        self.params = params
        self.target_water_volumes = np.array(target_water_volumes)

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

        calculated_water = calc_segment_water_volume(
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

# ==============================================================================
# IV. 结果输出 (矩阵版) (不变)
# ==============================================================================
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
        fit_contrast_df.to_excel(writer, sheet_name="配注量对比与效率", index=False) # 表名修改
        
    return out_path

# ==============================================================================
# V. GUI 界面 (修改了 _setup_loader_and_target_display 和 _update_ui_for_fitting)
# ==============================================================================

class AHPFileLoaderFitterGUI:
    
    def __init__(self, master):
        self.master = master
        master.title("AHP 权重文件加载拟合工具（离散矩阵输出版）") # 标题修改
        # 增大窗口高度以容纳新的展示区
        master.geometry("1100x750") 

        self.df = None
        self.optimal_plan = None
        self.coeffs = None
        self.params_instance = None
        self.target_water_volumes = []
        self.total_well_water = 0.0
        self.raw_data_path = ""
        self.details_path = ""
        self.N_segments = 0
        self.cancel_event = threading.Event()
        
        # --- 新增的属性用于进度条/迭代次数跟踪 ---
        self.de_iter_count = 0
        self.max_iter_de = 2000 # 默认最大迭代次数
        # ----------------------------------------

        self._setup_ui()
    
    # ------------------ UI Setup (修改 _setup_loader_and_target_display) ------------------
    def _setup_ui(self):
        container = tk.Frame(self.master); container.pack(fill="both", expand=True)
        canvas = tk.Canvas(container, highlightthickness=0)
        vscroll = tk.Scrollbar(container, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)
        vscroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        self.frm = tk.Frame(canvas); canvas.create_window((0, 0), window=self.frm, anchor="nw")
        self.frm.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"))
        
        self.row_count = 0
        self._add_section_title("1. 数据文件与固定参数输入", 0)
        self._setup_file_inputs(1)
        self._setup_fixed_params(5)
        
        self.row_count = 7
        self._add_section_title("2. 文件加载、系数计算与目标确认", 0)
        self._setup_loader_and_target_display(8) # 修改
        
        self.row_count = 12
        self._add_section_title("3. 离散空间全局优化拟合", 0) 
        self._setup_fit_buttons(13)
        self._setup_fit_result_display(16)

    def _add_section_title(self, title, col):
        tk.Label(self.frm, text=title, font=('Arial', 10, 'bold')).grid(row=self.row_count, column=col, columnspan=4, sticky="w", padx=6, pady=(10, 4)); self.row_count += 1
    
    def _add_labeled_entry(self, label_text, row, col=0, default_value="", width=18):
        tk.Label(self.frm, text=label_text).grid(row=row, column=col, sticky="w", padx=6, pady=4)
        var = tk.StringVar(value=str(default_value))
        entry = tk.Entry(self.frm, textvariable=var, width=width)
        entry.grid(row=row, column=col+1, sticky="w", padx=6, pady=4)
        return var
    
    def _pick_file(self, var):
        path = filedialog.askopenfilename(title="选择数据文件", filetypes=[("数据文件", "*.xlsx;*.xls;*.csv")])
        if path: var.set(path)

    def _setup_file_inputs(self, row_start):
        tk.Label(self.frm, text="1. 原始数据文件").grid(row=row_start, column=0, sticky="w", padx=6, pady=4)
        self.raw_data_path_var = tk.StringVar(value="")
        tk.Entry(self.frm, textvariable=self.raw_data_path_var, width=40).grid(row=row_start, column=1, columnspan=2, sticky="w", padx=6, pady=4)
        tk.Button(self.frm, text="选择...", command=lambda: self._pick_file(self.raw_data_path_var)).grid(row=row_start, column=3, padx=6)
        
        tk.Label(self.frm, text="2. 层段调整详情文件").grid(row=row_start + 1, column=0, sticky="w", padx=6, pady=4)
        self.details_path_var = tk.StringVar(value="")
        tk.Entry(self.frm, textvariable=self.details_path_var, width=40).grid(row=row_start + 1, column=1, columnspan=2, sticky="w", padx=6, pady=4)
        tk.Button(self.frm, text="选择...", command=lambda: self._pick_file(self.details_path_var)).grid(row=row_start + 1, column=3, padx=6)
        
    def _setup_fixed_params(self, row_start):
        self.params_vars = {}
        self.params_vars["invalid_efficiency_limit"] = self._add_labeled_entry("无效效率界限(%)", row_start, 0, "0", width=18)
        
    def _setup_loader_and_target_display(self, row_start):
        self.load_btn = tk.Button(self.frm, text="A. 读取文件并计算系数", command=self._on_calc_coefficients, width=20)
        self.load_btn.grid(row=row_start, column=0, columnspan=2, pady=10, padx=6)
        
        self.status_var = tk.StringVar(value="等待选择文件...")
        tk.Label(self.frm, textvariable=self.status_var, fg="blue", wraplength=450, justify=tk.LEFT).grid(row=row_start + 1, column=0, columnspan=4, sticky="w", padx=6)
        
        self.seg_count_var = tk.StringVar(value="层段数: ---")
        self.total_water_var = tk.StringVar(value="总注水量: ---")
        tk.Label(self.frm, textvariable=self.seg_count_var).grid(row=row_start, column=2, sticky="w")
        tk.Label(self.frm, textvariable=self.total_water_var).grid(row=row_start, column=3, sticky="w")
        
        # 新增一个 Frame 用于包含所有动态展示部分（目标配注量 和 平均效率）
        self.dynamic_display_frame = tk.Frame(self.frm)
        # 扩大 columnspan 到 6，假设一个更大的布局空间
        self.dynamic_display_frame.grid(row=row_start + 2, column=0, columnspan=6, sticky="ew", padx=6)
        
        # 目标配注量 Frame (左侧)
        self.target_frame = tk.Frame(self.dynamic_display_frame)
        self.target_frame.pack(side=tk.LEFT, padx=10, pady=5, fill='y')
        self.target_label = tk.Label(self.target_frame, text="**目标配注量列表（加载后显示）**")
        self.target_label.pack(side=tk.TOP, fill='x', pady=5)
        
        # 新增：层段效率 Frame (右侧)
        self.coeffs_frame = tk.Frame(self.dynamic_display_frame, padx=10)
        self.coeffs_frame.pack(side=tk.LEFT, padx=10, pady=5, fill='y')
        self.coeffs_label = tk.Label(self.coeffs_frame, text="**层段平均注水效率（加载后显示）**")
        self.coeffs_label.pack(side=tk.TOP, fill='x', pady=5)
        
    def _setup_fit_buttons(self, row_start):
        self.fit_btn = tk.Button(self.frm, text="B. 开始离散AHP拟合", command=self._on_run_fit, width=20, state=tk.DISABLED)
        self.fit_btn.grid(row=row_start, column=0, columnspan=2, pady=10, padx=6)
        
        self.cancel_btn = tk.Button(self.frm, text="取消拟合", command=self._on_cancel, width=12, state=tk.DISABLED)
        self.cancel_btn.grid(row=row_start, column=2, pady=10, padx=6, sticky="w") # 调整位置
        
        self.fit_progress_var = tk.StringVar(value="等待文件加载完成...")
        # 进度文本作为主要的进度显示
        tk.Label(self.frm, textvariable=self.fit_progress_var, fg="darkgreen", wraplength=450, justify=tk.LEFT).grid(row=row_start + 1, column=0, columnspan=4, sticky="w", padx=6)
        
    def _setup_fit_result_display(self, row_start):
        self.fit_result_frame = tk.Frame(self.frm, relief=tk.GROOVE, borderwidth=2, padx=10, pady=5)
        self.fit_result_frame.grid(row=row_start, column=0, columnspan=4, sticky="ew", padx=6, pady=10)
        
        tk.Label(self.fit_result_frame, text="最小误差 (MSE):").grid(row=0, column=0, sticky="w")
        self.min_mse_var = tk.StringVar(value="---")
        tk.Label(self.fit_result_frame, textvariable=self.min_mse_var, fg="red").grid(row=0, column=1, sticky="w")
        
        criteria_headers = ["指标", "剩余储量", "相对注水效率", "含水率上升速度", "合理注采比"]
        
        # --- 有效层段判断矩阵 M_valid (4x4 完整显示) ---
        tk.Label(self.fit_result_frame, text="最佳有效层判断矩阵 M_valid (离散):", font=('Arial', 10, 'bold')).grid(row=1, column=0, sticky="w", pady=(10, 5), columnspan=5)
        
        for c, header in enumerate(criteria_headers):
            tk.Label(self.fit_result_frame, text=header).grid(row=2, column=c, padx=2, pady=2, sticky="nsew")
        
        self.m_valid_vars = [[tk.StringVar(value="---") for _ in range(4)] for _ in range(4)]
        row_labels = ["剩余储量", "相对注水效率", "含水率上升速度", "合理注采比"]
        
        for r in range(4):
            tk.Label(self.fit_result_frame, text=row_labels[r]).grid(row=r+3, column=0, padx=2, pady=2, sticky="nsew")
            for c in range(4):
                tk.Label(self.fit_result_frame, textvariable=self.m_valid_vars[r][c], relief=tk.RIDGE, width=12).grid(row=r+3, column=c+1, padx=2, pady=2)
            
        # --- 无效层段判断矩阵 M_invalid (4x4 完整显示) ---
        row_offset = 7 
        tk.Label(self.fit_result_frame, text="最佳无效层判断矩阵 M_invalid (离散):", font=('Arial', 10, 'bold')).grid(row=row_offset, column=0, sticky="w", pady=(10, 5), columnspan=5)

        for c, header in enumerate(criteria_headers):
            tk.Label(self.fit_result_frame, text=header).grid(row=row_offset+1, column=c, padx=2, pady=2, sticky="nsew")

        self.m_invalid_vars = [[tk.StringVar(value="---") for _ in range(4)] for _ in range(4)]
        
        for r in range(4):
            tk.Label(self.fit_result_frame, text=row_labels[r]).grid(row=r+row_offset+2, column=0, padx=2, pady=2, sticky="nsew")
            for c in range(4):
                tk.Label(self.fit_result_frame, textvariable=self.m_invalid_vars[r][c], relief=tk.RIDGE, width=12).grid(row=r+row_offset+2, column=c+1, padx=2, pady=2)

    # ------------------ 逻辑/回调函数 (修改 _update_ui_for_fitting) ------------------
    
    def _get_params(self):
        try:
            p = {k: self.params_vars[k].get() for k in self.params_vars}
            
            self.params_instance = OilfieldParams(
                invalid_efficiency_limit=p["invalid_efficiency_limit"]
            )
            self.raw_data_path = self.raw_data_path_var.get()
            self.details_path = self.details_path_var.get()

        except Exception as e:
            raise ValueError(f"参数输入错误：{e}")

    def _on_calc_coefficients(self):
        self.load_btn.config(state=tk.DISABLED)
        self.fit_btn.config(state=tk.DISABLED)
        threading.Thread(target=self._run_coefficient_thread, daemon=True).start()

    def _run_coefficient_thread(self):
        try:
            self._get_params()
            
            if not os.path.exists(self.raw_data_path) or not os.path.exists(self.details_path):
                raise FileNotFoundError("原始数据文件或层段调整详情文件不存在。")
            
            self.master.after(0, lambda: self.status_var.set("1/4: 正在加载与预处理原始数据..."))
            raw_df = load_data_from_path(self.raw_data_path)
            self.df = load_and_preprocess_data(raw_df)
            
            self.master.after(0, lambda: self.status_var.set("2/4: 正在加载调整详情并解析层段划分与目标配注量..."))
            
            self.optimal_plan, self.target_water_volumes, self.total_well_water = \
                extract_plan_and_targets(self.details_path, len(self.df))
            
            self.N_segments = len(self.optimal_plan)

            self.master.after(0, lambda: self.status_var.set("3/4: 正在计算层段固定系数 (a1-a4)..."))
            self.coeffs = calc_adjustment_coefficients(self.df, self.optimal_plan)

            self.master.after(0, lambda: self._update_ui_for_fitting())
            self.master.after(0, lambda: self.status_var.set(f"文件加载与系数计算完成！共 {self.N_segments} 段。"))

        except Exception as e:
            self.master.after(0, lambda: messagebox.showerror("文件加载或计算错误", str(e)))
            self.master.after(0, lambda: self.status_var.set(f"错误：{e}"))
        finally:
            self.master.after(0, lambda: self.load_btn.config(state=tk.NORMAL))
            
    def _update_ui_for_fitting(self):
        self.seg_count_var.set(f"层段数: {self.N_segments}")
        self.total_water_var.set(f"总注水量: {self.total_well_water:.2f}")
        
        # 1. 更新目标配注量 Frame
        for widget in self.target_frame.winfo_children(): widget.destroy()
        
        self.target_label = tk.Label(self.target_frame, text=f"目标配注量（共 {self.N_segments} 段，总计 {self.total_well_water:.2f} m³/d）：", justify=tk.LEFT)
        self.target_label.pack(side=tk.TOP, fill='x', pady=5)

        for i in range(self.N_segments):
            frm_row = tk.Frame(self.target_frame)
            frm_row.pack(fill='x')
            tk.Label(frm_row, text=f"层段 {i+1} 配注量 (m³/d):").pack(side=tk.LEFT, padx=5, pady=2)
            tk.Label(frm_row, text=f"{self.target_water_volumes[i]:.2f}", relief=tk.RIDGE, width=15).pack(side=tk.LEFT, padx=5, pady=2)
            
        # 2. 新增：更新层段平均效率展示
        for widget in self.coeffs_frame.winfo_children(): widget.destroy()

        invalid_limit = self.params_instance.invalid_efficiency_limit/100
        self.coeffs_label = tk.Label(self.coeffs_frame, text=f"层段平均效率（无效界限: <{invalid_limit:.2f}）：", justify=tk.LEFT)
        self.coeffs_label.pack(side=tk.TOP, fill='x', pady=5)
        
        # 遍历计算出的系数列表，显示平均注水效率
        for i, coeff in enumerate(self.coeffs):
            # coeff["seg_avg_efficiency"] 应该是百分数，如 65.0
            avg_efficiency = coeff["seg_avg_efficiency"] 
            is_invalid = avg_efficiency < invalid_limit 
            
            frm_row = tk.Frame(self.coeffs_frame)
            frm_row.pack(fill='x')
            
            label_text = f"层段 {i+1} 平均效率 (%):"
            tk.Label(frm_row, text=label_text).pack(side=tk.LEFT, padx=5, pady=2)
            
            # 使用颜色标记无效层段
            color = "red" if is_invalid else "green"
            status_text = " (无效)" if is_invalid else " (有效)"
            
            efficiency_label = tk.Label(
                frm_row, 
                text=f"{avg_efficiency:.2f}{status_text}", 
                relief=tk.RIDGE, 
                width=15, 
                fg=color, 
                anchor="w"
            )
            efficiency_label.pack(side=tk.LEFT, padx=5, pady=2)

        self.fit_btn.config(state=tk.NORMAL)
        self.fit_progress_var.set("文件加载完成。请检查目标配注量和层段效率后运行离散空间全局优化拟合。")

    def _on_run_fit(self):
        if not self.optimal_plan:
            messagebox.showwarning("警告", "请先完成步骤2 (读取文件并计算系数)。")
            return
            
        self.fit_btn.config(state=tk.DISABLED)
        self.cancel_btn.config(state=tk.NORMAL)
        self.cancel_event.clear()
        
        threading.Thread(target=self._run_fit_thread, daemon=True).start()

    def _on_cancel(self):
        self.cancel_event.set()
        self.fit_progress_var.set("正在取消，请等待...")
        
    # --- 新增：DE优化回调函数用于进度跟踪 ---
    def _de_callback(self, xk, convergence=0.):
        """Differential Evolution 每次迭代后的回调函数。"""
        # xk 是当前的最佳解，convergence 是收敛度
        
        # 跟踪迭代次数
        if not hasattr(self, 'de_iter_count'):
            self.de_iter_count = 0
            
        self.de_iter_count += 1
        
        # 在主线程中更新进度文本
        if not self.cancel_event.is_set():
            # 将更新调度回主线程
            self.master.after(0, lambda: self.fit_progress_var.set(
                f"正在优化... 当前迭代次数 (Generation): {self.de_iter_count}/{self.max_iter_de} (Convergence: {convergence:.4f})"
            ))
        else:
            # 如果取消事件被设置，则抛出 StopIteration 来中断 scipy.optimize
            raise StopIteration 
    # ----------------------------------------
    
    def _run_fit_thread(self):
        # AHP 1/9 到 9 的连续范围作为 DE 的搜索边界，但内部会被离散化
        bounds = [(1/9, 9)] * 12 
        
        # --- 进度条/迭代次数跟踪修改 start ---
        self.de_iter_count = 0 # 重置计数器
        self.max_iter_de = 2000 # 定义最大迭代次数
        # --- 进度条/迭代次数跟踪修改 end ---
        
        data_container = OptimizationData(
            coeffs=self.coeffs, 
            total_well_water=self.total_well_water, 
            params=self.params_instance,
            target_water_volumes=self.target_water_volumes
        )
        
        try:
            self.fit_progress_var.set(f"开始离散空间全局优化拟合 (Differential Evolution)，最大迭代次数: {self.max_iter_de}...")
            
            # 使用修改后的目标函数 ahp_mse_objective_discrete
            result = differential_evolution(
                func=ahp_mse_objective_discrete, 
                bounds=bounds,
                args=(data_container, DISCRETE_AHP_VALUES), # 传入离散值列表
                maxiter=self.max_iter_de, # 使用定义的迭代次数
                popsize=30,#调整每组大小能优化结果 
                disp=False,   
                polish=False, # 离散空间中 polish 通常无效
                workers=-1,
                # --- 进度条/迭代次数跟踪修改 start ---
                callback=self._de_callback # 传入回调函数
                # --- 进度条/迭代次数跟踪修改 end ---
            )
            
            if self.cancel_event.is_set(): 
                 # 理论上 StopIteration 已经处理，但以防万一
                raise Exception("任务已取消") 
            
            # 对最终结果进行强制离散化，以确保输出是离散值
            best_x_discrete = discretize_x(result.x, DISCRETE_AHP_VALUES)
            
            weights_valid = calc_ahp_weights(best_x_discrete[:6])
            weights_invalid = calc_ahp_weights(best_x_discrete[6:])
            
            # 重新计算 MSE，以防 result.fun 对应的是 DE 的连续搜索结果
            final_mse = ahp_mse_objective_discrete(best_x_discrete, data_container, DISCRETE_AHP_VALUES)

            fit_result = {
                "min_mse": final_mse,
                "best_w_valid": weights_valid.tolist(),
                "best_w_invalid": weights_invalid.tolist(),
                "target_volumes": self.target_water_volumes,
                # 存储最终离散化的结果
                "best_x_valid": best_x_discrete[:6].tolist(),
                "best_x_invalid": best_x_discrete[6:].tolist(),
                # 增加无效效率界限，用于 Excel 输出
                "invalid_efficiency_limit": self.params_instance.invalid_efficiency_limit
            }
            
            self.master.after(0, lambda: self._update_fit_result_display(fit_result))

        except StopIteration:
            # 由 callback 抛出，表示用户取消
            self.fit_progress_var.set("任务已取消")
        except Exception as e:
            if not self.cancel_event.is_set() and str(e) != "任务已取消":
                self.master.after(0, lambda: messagebox.showerror("拟合错误", f"全局优化过程中发生错误：{e}"))
                self.fit_progress_var.set(f"错误：{e}")
            elif self.cancel_event.is_set():
                self.fit_progress_var.set("任务已取消")
        finally:
            self.master.after(0, lambda: self.fit_btn.config(state=tk.NORMAL))
            self.master.after(0, lambda: self.cancel_btn.config(state=tk.DISABLED))

    def _update_fit_result_display(self, fit_result):
        """更新 GUI，显示 MSE 和拟合出的完整判断矩阵 (离散值)"""
        self.min_mse_var.set(f"{fit_result['min_mse']:.6f}")
        
        # 辅助函数：将矩阵元素转换为分式或整数的字符串形式
        def format_matrix_element(val):
            if np.isclose(val, round(val)):
                return f"{int(round(val))}"
            elif val != 0 and np.isclose(val * round(1/val), 1) and round(1/val) in [2, 3, 4, 5, 6, 7, 8, 9]:
                # 假设离散值只包含 1, 2...9 和 1/2, 1/3...1/9
                reciprocal = int(round(1/val))
                return f"1/{reciprocal}"
            elif np.isclose(val, 0):
                return "0"
            elif np.isnan(val) or np.isinf(val):
                return "NaN"
            else:
                return f"{val:.4f}" # 实在不是标准AHP值，显示原始浮点数

        # 1. 更新有效层段判断矩阵 (M_valid)
        matrix_valid = calc_judgment_matrix(np.array(fit_result['best_x_valid']))
        for r in range(4):
            for c in range(4):
                self.m_valid_vars[r][c].set(format_matrix_element(matrix_valid[r, c]))
            
        # 2. 更新无效层段判断矩阵 (M_invalid)
        matrix_invalid = calc_judgment_matrix(np.array(fit_result['best_x_invalid']))
        for r in range(4):
            for c in range(4):
                self.m_invalid_vars[r][c].set(format_matrix_element(matrix_invalid[r, c]))
        
        # 3. 计算并输出结果文件 
        best_water = calc_segment_water_volume(
            self.coeffs, self.total_well_water, self.params_instance, 
            fit_result['best_w_valid'], fit_result['best_w_invalid']
        )
        
        out_path = output_results_fit_matrix(
            df=self.df, optimal_plan=self.optimal_plan, coeffs=self.coeffs, 
            segment_water=best_water, total_well_water=self.total_well_water, 
            data_path=self.details_path, fit_result=fit_result
        )
        self.fit_progress_var.set(f"离散优化完成！最小MSE: {fit_result['min_mse']:.6f}。结果已保存。")
        messagebox.showinfo("拟合完成", f"最佳离散判断矩阵已找到！最小MSE: {fit_result['min_mse']:.6f}。\n计算出的拟合配注量和矩阵已保存至：\n{out_path}")


if __name__ == "__main__":
    root = tk.Tk()
    AHPFileLoaderFitterGUI(root)
    root.mainloop()