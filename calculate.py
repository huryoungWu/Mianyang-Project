import numpy as np
import torch
import itertools
from calculate_function_and_constant import *


FIXED_FREQUENCY_PUMPS = [4, 5, 6, 7]

# ====================== 基础配置 ======================
# 离散状态列（泵开闭状态）
discrete_cols_12 = [
    '一期泵房:P10A1状态', '一期泵房:P10A2状态', '一期泵房:P10B1状态', '一期泵房:P10B2状态',
    '一期泵房:P11A1状态', '一期泵房:P11A2状态', '一期泵房:P11B1状态', '一期泵房:P11B2状态'
]

continuous_cols_12 = [
        '一期泵房:出厂水压力',
        '一期泵房:变频器P11A1运行信号',
        '一期泵房:变频器P11A2运行信号',
        '一期泵房:变频器P11B1运行信号',
        '一期泵房:变频器P11B2运行信号',
        '一期泵房:P10A1运行信号',
        '一期泵房:P10A2运行信号',
        '一期泵房:P10B1运行信号',
        '一期泵房:P10B2运行信号'
]

# 泵核心配置：键=泵标识，值=(类型:变频/工频, 对应continuous_cols索引, 对应discrete_cols_12索引)
pump_config_12 = {
    'P10A1': {'type': '工频', 'continuous_idx': 5, 'discrete_idx': 0},
    'P10A2': {'type': '工频', 'continuous_idx': 6, 'discrete_idx': 1},
    'P10B1': {'type': '工频', 'continuous_idx': 7, 'discrete_idx': 2},
    'P10B2': {'type': '工频', 'continuous_idx': 8, 'discrete_idx': 3},
    'P11A1': {'type': '变频', 'continuous_idx': 1, 'discrete_idx': 4},
    'P11A2': {'type': '变频', 'continuous_idx': 2, 'discrete_idx': 5},
    'P11B1': {'type': '变频', 'continuous_idx': 3, 'discrete_idx': 6},
    'P11B2': {'type': '变频', 'continuous_idx': 4, 'discrete_idx': 7}
}

# 离散状态列（泵开闭状态）
discrete_cols_3 = [
    '三期2#变频', '三期1#工频'
]

continuous_cols_3 = [
        '三期泵房:出厂水压力',
        '三期2#变频',
        '三期1#工频'
]

# 泵核心配置：键=泵标识，值=(类型:变频/工频, 对应continuous_cols索引, 对应discrete_cols_12索引)
pump_config_3 = {
    '三期2#变频': {'type': '变频', 'continuous_idx': 1, 'discrete_idx': 0},
    '三期1#工频': {'type': '工频', 'continuous_idx': 2, 'discrete_idx': 1}
}

# 转速规则（核心）
variable_speed_range = list(range(0, 1501, 100))  # 变频泵可选转速：0,100,...,1400,1488
variable_speed_non_zero = [x for x in variable_speed_range if x != 0]  # 变频泵开启时非0转速
fixed_open_speed = 1488  # 工频泵开启转速
closed_speed = 0         # 所有泵关闭转速

# ====================== 核心函数：遍历所有转速组合 ======================
def generate_all_pump_speed_combinations(discrete_pump, pressure=0.5,pump_num=8):
    """
    遍历所有开启泵的合法转速组合：
    - 泵关闭 → 转速=0
    - 工频泵开启 → 固定1488（仅1种可能）
    - 变频泵开启 → 遍历variable_speed_non_zero所有值（非0）
    :param discrete_pump: pump_num个泵的开闭状态列表 [P10A1, P10A2, P10B1, P10B2, P11A1, P11A2, P11B1, P11B2]
    :param pressure: 出厂水压力（默认0.5）
    :return: 所有合法的continuous_pump组合列表
    """
    # 1. 校验输入
    if len(discrete_pump) != pump_num:
        raise ValueError("discrete_pump必须是pump_num个元素的列表（对应pump_num个泵的状态）")
    
    pump_config = pump_config_12 if pump_num == 8 else pump_config_3
    
    # 2. 筛选开启的泵，并为每个开启泵生成可选转速列表
    active_pumps = []  # 存储开启的泵信息：(continuous_idx, speed_options)
    for pump_id, config in pump_config.items():
        pump_status = discrete_pump[config['discrete_idx']]
        if pump_status == 1:  # 泵开启
            if config['type'] == '工频':
                # 工频泵开启：仅1种可选转速（1488）
                active_pumps.append((config['continuous_idx'], [fixed_open_speed]))
            else:
                # 变频泵开启：仅非0转速可选
                active_pumps.append((config['continuous_idx'], variable_speed_non_zero))
    
    # 3. 生成所有转速组合（笛卡尔积）
    speed_combinations = []
    if active_pumps:
        # 拆分索引和可选转速列表
        idx_list = [p[0] for p in active_pumps]
        speed_options_list = [p[1] for p in active_pumps]
        # 生成笛卡尔积（所有组合）
        for speeds in itertools.product(*speed_options_list):
            # 初始化continuous_pump（默认全0，压力位赋值）
            continuous_pump = [pressure] + [closed_speed] * pump_num
            # 填充开启泵的转速
            for idx, speed in zip(idx_list, speeds):
                continuous_pump[idx] = speed
            speed_combinations.append(continuous_pump)
    else:
        # 所有泵关闭：仅1种组合
        continuous_pump = [pressure] + [closed_speed] * pump_num
        speed_combinations.append(continuous_pump)
    
    return speed_combinations
def calculate_total_output_power(total_flow, target_pressure, water_level):
        """根据总管流量计算总管输出功率"""
        H = target_pressure * PRESSURE_TO_HEAD
        effective_head = H - (water_level - PUMP_LEVEL)
        if effective_head < 0:
            return 0.0
        return (DENSITY_WATER * GRAVITY * total_flow * effective_head) / EFFICIENCY_DENOMINATOR

def calculate_real_input_power(pump_name, H, n=None):
    """
    计算泵的输入功率（带功率上下限校验和理论公式 fallback）
    
    参数:
    ----------
    pump_name : str
        泵的名称，可选值：'一期泵房:P10A1 状态', '一期泵房:P10B1 状态', '一期泵房:P10B2 状态', 
                      '一期泵房:P11A1 状态', '一期泵房:P11A2 状态', '一期泵房:P11B1 状态', '一期泵房:P11B2 状态'
    H : float
        泵的扬程/压力 (单位根据公式确定)
    n : float, optional
        泵的转速 (rpm)，对于固定转速泵可为 None
        
    返回:
    ----------
    float
        泵的输入功率（如果经验公式结果在上下限内则返回计算值，否则使用理论公式或返回边界值）
        
    异常:
    ----------
    ValueError
        如果泵名称无效或无运行数据
    """
    power = 0.0
    use_theoretical_formula = False
    
    # 定义各泵的最小/最大功率（从表格提取）
    pump_power_limits = {
        '一期泵房:P10A1状态': {'min': 325.899939, 'max': 375.700012},
        '一期泵房:P10B1状态': {'min': 327.399993, 'max': 338.899993},
        '一期泵房:P10B2状态': {'min': 315.200012, 'max': 335.600006},
        '一期泵房:P11A1状态': {'min': 154.899993, 'max': 354.399993},
        '一期泵房:P11A2状态': {'min': 157.800003, 'max': 349.299987},
        '一期泵房:P11B1状态': {'min': 139.399993, 'max': 399.500000},
        '一期泵房:P11B2状态': {'min': 173.000000, 'max': 390.700012},
    }
    
    # 🔥 新增：额定功率配置（对应前 8 个泵）
    # 索引映射：0=P11A1, 1=P11A2, 2=P11B1, 3=P11B2, 4=P10A1, 5=P10A2, 6=P10B1, 7=P10B2
    RATED_POWERS = np.array([382.5, 344.0, 336.0, 344.0, 445.0, 348.0, 445.0, 348.0], dtype=np.float64)
    
    # 🔥 新增：额定转速配置（对应前 8 个泵）
    RATED_SPEEDS = np.array([1500, 1500, 1000, 1500, 1500, 1500, 1500, 1500], dtype=np.float64)
    
    # 🔥 新增：泵名到索引的映射
    pump_name_to_idx = {
        '一期泵房:P11A1状态': 0,  # 变频
        '一期泵房:P11A2状态': 1,  # 变频
        '一期泵房:P11B1状态': 2,  # 变频
        '一期泵房:P11B2状态': 3,  # 变频
        '一期泵房:P10A1状态': 4,  # 工频
        '一期泵房:P10A2状态': 5,  # 工频
        '一期泵房:P10B1状态': 6,  # 工频
        '一期泵房:P10B2状态': 7,  # 工频
    }
    
    # 🔥 新增：工频泵列表（不使用理论公式 fallback）
    fixed_frequency_pumps = ['一期泵房:P10A1状态', '一期泵房:P10A2状态', 
                             '一期泵房:P10B1状态', '一期泵房:P10B2状态']
    
    valid_pumps = list(pump_power_limits.keys())
    if pump_name not in valid_pumps:
        raise ValueError(f"无效的泵名称：{pump_name}。有效的泵名称：{valid_pumps}")
    
    # 获取该泵的功率限制
    min_power = pump_power_limits[pump_name]['min']
    max_power = pump_power_limits[pump_name]['max']
    
    # ==================== 经验公式计算 ====================
    if pump_name == '一期泵房:P10A1状态':
        # 固定转速泵 P10A1 (不需要转速 n)
        if n is not None:
            print(f"注意：{pump_name} 是固定转速泵，输入的转速参数 n={n} 将被忽略")
        power = 289.693347096310560573328985 + 622.427105391369423159630969 * H - 1276.764529060413451588829048 * H**2
    
    elif pump_name == '一期泵房:P10B1状态':
        # 固定转速泵 P10B1 (不需要转速 n)
        if n is not None:
            print(f"注意：{pump_name} 是固定转速泵，输入的转速参数 n={n} 将被忽略")
        power = 113.500097042217873877234524 + 1187.538379817172653929446824 * H - 1598.835590979952939960639924 * H**2
    
    elif pump_name == '一期泵房:P10B2状态':
        # 固定转速泵 P10B2 (不需要转速 n)
        if n is not None:
            print(f"注意：{pump_name} 是固定转速泵，输入的转速参数 n={n} 将被忽略")
        power = 190.684708721821948529395740 + 789.323534480104058275173884 * H - 1123.037517936882977664936334 * H**2
    
    elif pump_name == '一期泵房:P11A1状态':
        # 变频泵 P11A1 (需要转速 n)
        if n is None:
            raise ValueError(f"{pump_name} 是变频泵，需要提供转速参数 n")
        power = (-213.346647902145264197315555 - 0.008421131883539744941714 * n - 
                 0.003743255314963712249154 * H + 0.000986714293623486282669 * n**2 - 
                 2.605224681778054662828481 * n * H - 0.002299357666955890392574 * H**2 - 
                 0.000000578795827228112403 * n**3 + 0.002415814003987317489658 * n**2 * H - 
                 1.354034542682366830072427 * n * H**2 - 0.001035474888350988026398 * H**3)
    
    elif pump_name == '一期泵房:P11A2状态':
        # 变频泵 P11A2 (需要转速 n)
        if n is None:
            raise ValueError(f"{pump_name} 是变频泵，需要提供转速参数 n")
        power = (36.027016945267604342006962 - 0.003578540230366148312130 * n - 
                 0.001762281821605370633887 * H + 0.000239508385984507849234 * n**2 - 
                 1.238802466603323937377468 * n * H - 0.001311633108161039569517 * H**2 - 
                 0.000000126703781350937655 * n**3 + 0.001300851060269594223692 * n**2 * H - 
                 1.002775520871890257978976 * n * H**2 - 0.000726501749754103151070 * H**3)
    
    elif pump_name == '一期泵房:P11B1状态':
        # 变频泵 P11B1 (需要转速 n)
        if n is None:
            raise ValueError(f"{pump_name} 是变频泵，需要提供转速参数 n")
        power = (-4430.097221989078207116108388 + 14.805488174233861542461455 * n - 
                 0.004951539784180598521846 * H - 0.015919719523871941196935 * n**2 - 
                 1.792274925986136802080750 * n * H - 0.002077669616275815405587 * H**2 + 
                 0.000005809752421370717457 * n**3 + 0.002591414431647733399022 * n**2 * H - 
                 1.458630445766269323470965 * n * H**2 - 0.000114888433728665615135 * H**3)
    
    elif pump_name == '一期泵房:P11B2状态':
        # 变频泵 P11B2 (需要转速 n)
        if n is None:
            raise ValueError(f"{pump_name} 是变频泵，需要提供转速参数 n")
        power = (148.060191574087042454266339 - 0.004087657854437320124885 * n - 
                 0.001704735849193416081029 * H + 0.000026710006618687667237 * n**2 - 
                 1.200851391546636115492674 * n * H - 0.001462479027665554561985 * H**2 - 
                 0.000000015433380962971699 * n**3 + 0.001368587208614440928200 * n**2 * H - 
                 1.238121222692127876285895 * n * H**2 - 0.000902965310359173513148 * H**3)
    
    # ==================== 功率校验和 fallback 逻辑 ====================
    # 检查功率是否在有效范围内
    
    if min_power <= power <= max_power:
        # 功率在范围内，直接返回
        return power
    else:
        # 🔥 功率超出范围，检查是否可以使用理论公式 fallback
        if pump_name in fixed_frequency_pumps:
            # 工频泵：不使用理论公式，直接返回边界值
            if power < min_power:
                return min_power
            elif power > max_power:
                return max_power
        else:
            # 🔥 变频泵：使用理论公式计算
            if n is None:
                # 没有转速数据，返回边界值
                if power < min_power:
                    return min_power
                elif power > max_power:
                    return max_power
            else:
                # 获取额定功率和额定转速
                pump_idx = pump_name_to_idx[pump_name]
                rated_power = RATED_POWERS[pump_idx]
                rated_speed = RATED_SPEEDS[pump_idx]
                
                # 🔥 理论公式：P = P_rated * (n / n_rated)^3
                speed_ratio = n / rated_speed
                speed_ratio = min(speed_ratio, 1.0)  # 限制最大为 1
                theoretical_power = rated_power * (speed_ratio ** 3)
                
                # 使用理论公式计算的结果
                power = theoretical_power
                
    
    return power



power = calculate_real_input_power('一期泵房:P11B1状态',0.3,700)
