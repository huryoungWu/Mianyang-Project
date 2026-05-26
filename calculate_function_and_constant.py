from datetime import datetime, timedelta
import numpy as np
# ====== 1. 预计算常量 ======
DENSITY_WATER = 1000  # kg/m³
GRAVITY = 9.81        # m/s²
PRESSURE_TO_HEAD = 102  # 1MPa = 102m扬程
EFFICIENCY_DENOMINATOR = 3600000  # 输出功率计算分母
PUMP_LEVEL = 2.35
FLOW_EPS = 0  # 流量极小值阈值
POWER_EPS = 0  # 功率极小值阈值

# 泵额定功率 (kW)
PUMP_RATED_POWER = np.array([315, 315, 315, 315, 710, 710])  # 转为数组，支持向量化
PUMP_RATED_FLOWS = [1460, 1460, 1460, 1460, 2910, 2910]  # 各泵额定流量(m³/h)

# ====== 各泵运行压力区间（MPa）======
# 格式：{泵索引: (最小压力, 最大压力)}
PUMP_PRESSURE_RANGE = {
    0: (0.30, 0.60),  # 泵1：
    1: (0.30, 0.60),  # 泵2：
    2: (0.30, 0.60),  # 泵3：
    3: (0.30, 0.60),  # 泵4：
    4: (0.30, 0.60),  # 泵5：
    5: (0.30, 0.60)   # 泵6：
}

POWER_FACTORS = [0.89, 0.89, 0.86, 0.89, 0.83, 0.83]
PUMP_NUM = 5
# 约束条件
MIN_PUMP_EFFICIENCY = 0.0       # 单泵效率下限
MAX_PUMP_EFFICIENCY = float('inf')        # 单泵效率上限
MIN_EFFICIENCY = 0.0       # 效率下限
MAX_EFFICIENCY = float('inf')        # 效率上限
MIN_KWH_PER_KT = 0.0          # 千吨水电耗下限
MAX_KWH_PER_KT = float('inf')          # 千吨水电耗上限

# 流量超限允许值
FLOW_ALLOWANCES = [0, 50, 100, 150, 200, 250, 300]

# 频率范围
VALID_FREQUENCIES = list(np.arange(40, 50.5, 1))  # 40Hz到50Hz，步长1Hz

# 流量分组范围
FLOW_GROUP_RANGE = 50  # ±100m³/h

# 目标流量范围和步长
TARGET_FLOW_MIN = 900
TARGET_FLOW_MAX = 8800
TARGET_FLOW_STEP = 50


# 泵流量函数系数
PUMP_3D_FLOW_FUNC = {
    0: {'coeffs': [23540.939385055026, -366.462044718102, -128517.692376058520, 15.430073409260, 
                   256628.383506589773, -180.325217204460, -0.199748091461, -145981.420734983200, 
                   12.921481549101, -852.821334648068]},
    1: {'coeffs': [-195209.673963386391, 14182.283667032842, -70369.358774261738, -357.891043636560, 
                   -193987.326151943969, 6851.949224184375, 3.023905290362, 74473.910046129022, 
                   -92.322213337861, 1868.889679288404]},
    2: {'coeffs': [-8170.028206235113, 1164.363805794936, -60866.182610070304, -30.547366788111, 
                   54977.194179612656, 1326.308995558600, 0.281846940224, -50685.539225311557, 
                   -17.259543697787, 350.108797398027]},
    3: {'coeffs': [-230902.919692664407, 17859.688669478652, -181586.901734153187, -453.631581754467, 
                   -20630.703348970270, 8524.317440643503, 3.709453852869, 84515.679510828049, 
                   -70.133169101044, -2349.980362139823]},
    4: {'coeffs': [9159.564488096430, 655.691442320847, -125419.361232055409, -10.783326906945, 
                   232692.498928670771, 195.850677589376, -0.074252988581, -65567.251636595829, 
                   37.941431092700, -3349.002897698901]},
    5: {'coeffs': [9159.564488096430, 655.691442320847, -125419.361232055409, -10.783326906945, 
                   232692.498928670771, 195.850677589376, -0.074252988581, -65567.251636595829, 
                   37.941431092700, -3349.002897698901]}  # 使用泵5的系数作为泵6的系数
}

# 泵功率三维模型系数（横向紧凑格式）
PUMP_3D_POWER_FUNC_METHOD = {
    0: {'coeffs': [0.000266745983, 0.000012054513, -0.057280317667, 0.007245194755, -0.000309456416, 0.000174975566, 0.157355436798, -0.032472293747, -0.001149480814, -0.006781740731, -0.000428233685, -0.000000029825, -0.001499684716, -0.312072171736, -0.000280526566, -0.014282080967, -0.099314369929, -0.000000631615, 0.000101508839, 0.018406572579]},
    1: {'coeffs': [0.000463999715, 0.000380220520, 0.011525091290, 0.012933403617, 0.000185716879, 0.000344091991, 0.258963799069, 0.049362862202, 0.008962807726, -0.019266819906, 0.000064322581, 0.000000087348, -0.007652550079, -0.026854640157, 0.000166814037, 0.002571613073, 0.100002267574, -0.000018016309, 0.000808547324, -0.009331621316]},
    2: {'coeffs': [-0.000048657451, -0.000042258874, 0.046749788911, -0.002343865291, 0.000003229779, -0.000084991188, -0.073415836114, -0.012348793581, -0.000705553119, 0.003245874158, 0.000030616227, -0.000000007559, 0.002384425419, 0.002228163641, 0.000090888011, 0.001218475318, 0.034667507355, 0.000000813083, 0.000003112706, -0.003746868003]},
    3: {'coeffs': [0.000344874347, -0.000003055153, 0.053094764370, 0.007661567844, -0.000261412079, 0.000187049586, 0.113615422657, -0.015174363289, -0.002530329887, -0.010889428504, -0.000336608299, -0.000000022823, 0.000558111698, -0.192366143782, -0.000263985565, -0.012070995798, -0.160702104067, -0.000000979877, 0.000110373829, 0.017118920328]},
    4: {'coeffs': [0.000001107428, 0.000000400234, 0.000818696713, 0.000033278794, 0.000000061855, -0.000136123350, 0.000803749374, 0.000220413113, 0.000008219872, 0.017178414779, -0.000000066425, -0.000000001545, 0.007224768762, -0.000141868058, 0.000076627006, -0.000002806966, -0.000044924806, 0.000003031066, -0.000391720197, -0.003953992569]},
    5: {'coeffs': [0.000001107428, 0.000000400234, 0.000818696713, 0.000033278794, 0.000000061855, -0.000136123350, 0.000803749374, 0.000220413113, 0.000008219872, 0.017178414779, -0.000000066425, -0.000000001545, 0.007224768762, -0.000141868058, 0.000076627006, -0.000002806966, -0.000044924806, 0.000003031066, -0.000391720197, -0.003953992569]}
}


# ====== 2. 核心计算函数 ======

def calculate_pump_real_input_power(pump_idx, pressure, flow, frequency):
    """
    计算单个泵的功率
    
    参数说明：
    pump_idx: int - 泵的编号（0-5）
    pressure: float - 泵的压力值
    flow: float - 泵的流量值
    frequency: float - 泵的频率值
    
    返回值：
    float - 计算得到的泵功率值
    """
    
    coeffs = PUMP_3D_POWER_FUNC_METHOD[pump_idx]['coeffs']
    
    # 提取各阶项的系数（对应顺序：常数项、一次项、二次项、三次项、交叉项）
    c0 = coeffs[0]          # 常数项
    c_p = coeffs[1]         # 压力一次项
    c_f = coeffs[2]         # 流量一次项
    c_freq = coeffs[3]      # 频率一次项
    c_p2 = coeffs[4]        # 压力²项
    c_f2 = coeffs[5]        # 流量²项
    c_freq2 = coeffs[6]     # 频率²项
    c_pf = coeffs[7]        # 压力*流量项
    c_pfreq = coeffs[8]     # 压力*频率项
    c_ffreq = coeffs[9]     # 流量*频率项
    c_p3 = coeffs[10]       # 压力³项
    c_f3 = coeffs[11]       # 流量³项
    c_freq3 = coeffs[12]    # 频率³项
    c_p2f = coeffs[13]      # 压力²*流量项
    c_pf2 = coeffs[14]      # 压力*流量²项
    c_p2freq = coeffs[15]   # 压力²*频率项
    c_pfreq2 = coeffs[16]   # 压力*频率²项
    c_f2freq = coeffs[17]   # 流量²*频率项
    c_ffreq2 = coeffs[18]   # 流量*频率²项
    c_pffreq = coeffs[19]   # 压力*流量*频率项
    
    # 功率曲面公式计算
    power = (
        c0 +
        # 一次项
        c_p * pressure + c_f * flow + c_freq * frequency +
        # 二次项（平方+交叉）
        c_p2 * (pressure**2) + c_f2 * (flow**2) + c_freq2 * (frequency**2) +
        c_pf * pressure * flow + c_pfreq * pressure * frequency + c_ffreq * flow * frequency +
        # 三次项（立方+交叉）
        c_p3 * (pressure**3) + c_f3 * (flow**3) + c_freq3 * (frequency**3) +
        c_p2f * (pressure**2) * flow + c_pf2 * pressure * (flow**2) +
        c_p2freq * (pressure**2) * frequency + c_pfreq2 * pressure * (frequency**2) +
        c_f2freq * (flow**2) * frequency + c_ffreq2 * flow * (frequency**2) +
        # 三次交叉项
        c_pffreq * pressure * flow * frequency
    )
    
    return max(power,0)

def check_pump_pressure_valid(pump_idx, pressure):
    """检查单个泵在指定压力下是否可运行"""
    if pump_idx not in PUMP_PRESSURE_RANGE:
        return False
    min_p, max_p = PUMP_PRESSURE_RANGE[pump_idx]
    return min_p <= pressure <= max_p

def check_combination_pressure_valid(pump_status, pressure):
    """检查当前泵组合中所有运行泵的压力是否都在各自的运行区间内"""
    invalid_pumps = []
    active_pumps = [i for i, s in enumerate(pump_status) if s == 1]
    
    for pump_idx in active_pumps:
        if not check_pump_pressure_valid(pump_idx, pressure):
            invalid_pumps.append(pump_idx + 1)  # 转为泵编号（1-5）
    
    return len(invalid_pumps) == 0, invalid_pumps

def calculate_pump_flow_3d(pump_idx, frequency, actual_pressure):
    """基于三维多项式函数计算单个泵的出口流量"""
    if frequency <= FLOW_EPS:
        return 0.0

    coeffs = PUMP_3D_FLOW_FUNC[pump_idx]['coeffs']
    f, p = frequency, actual_pressure

    # 预计算幂次减少重复计算
    f2, f3 = f**2, f**3
    p2, p3 = p**2, p**3

    flow = (coeffs[0] + coeffs[1]*f + coeffs[2]*p + coeffs[3]*f2 + coeffs[4]*p2 +
            coeffs[5]*f*p + coeffs[6]*f3 + coeffs[7]*p3 + coeffs[8]*f2*p + coeffs[9]*f*p2)
    return max(flow, 0.0)

def calculate_pump_input_power(pump_idx, frequency):
    """计算单个泵的输入功率"""
    if frequency <= POWER_EPS:
        return 0.0
    # 获取额定功率和功率因子
    rated_power = PUMP_RATED_POWER[pump_idx]
    power_factor = POWER_FACTORS[pump_idx]

    # 计算基础功率
    base_power = rated_power * (frequency / 50) ** 3

    # 应用功率因子
    return base_power * power_factor

def calculate_single_pump_output_power(pump_flow, total_pressure, water_level):
    """计算单个泵的输出功率"""
    if pump_flow <= FLOW_EPS:
        return 0.0

    H = total_pressure * PRESSURE_TO_HEAD
    effective_head = H - (water_level - 2.35)
    if effective_head < 0:
        return 0.0

    output_power = (DENSITY_WATER * GRAVITY * pump_flow *
                    effective_head) / EFFICIENCY_DENOMINATOR
    return round(output_power, 4)

def calculate_single_pump_efficiency(pump_output_power, pump_input_power):
    """计算单个泵的效率"""
    efficiency = (pump_output_power / pump_input_power) if pump_input_power > 0 else 0
    return round(efficiency, 2)

def calculate_total_efficiency(total_output_power, total_input_power):
    """计算总管效率"""
    if total_input_power < POWER_EPS or total_output_power < POWER_EPS:
        return 0.0
    efficiency = (total_output_power / total_input_power)
    return round(efficiency, 2)

def calculate_kwh_per_kt(total_input_power, total_flow):
    """计算千吨水电耗"""
    if total_flow < FLOW_EPS or total_input_power < POWER_EPS:
        return 0.0
    return round(total_input_power / (total_flow / 1000), 2)

def format_seconds(seconds):
    """将秒数格式化为 时:分:秒 字符串"""
    return str(timedelta(seconds=round(seconds)))

def generate_running_combination_str(pump_status):
    """生成运行组合字符串，如果长度不足6则在末尾补0"""
    result = ''.join(str(s) for s in pump_status)
    # 如果长度不足6，在末尾补0
    if len(result) < 6:
        result = result.ljust(6, '0')
    return result

def generate_pump_combinations(pump_num=PUMP_NUM):
    """生成所有可能的泵运行组合"""
    return [[(i >> j) & 1 for j in range(pump_num)] for i in range(1, 2**pump_num)]

def get_theoretical_max_flow(pump_status):
    """根据泵运行状态计算理论最大流量"""
    max_flow = 0
    for i, status in enumerate(pump_status):
        if status == 1:
            max_flow += PUMP_RATED_FLOWS[i]
    return max_flow

def assign_flow_label(flow, pump_idx):
    """为单个泵的流量分配标签"""
    for i, allowance in enumerate(FLOW_ALLOWANCES):
        if flow <= PUMP_RATED_FLOWS[pump_idx] + allowance:
            return i
    return len(FLOW_ALLOWANCES)  # 如果超过所有允许值，返回最大标签

def create_pump_labels_string(pump_details):
    """根据泵详情创建标签字符串"""
    labels = []
    for detail in pump_details:
        pump_idx = detail['pump_idx']
        flow = detail['flow']
        label = assign_flow_label(flow, pump_idx)
        labels.append(str(label))
    # 补齐到5位（对应5个泵），未运行的泵为-1
    while len(labels) < 5:
        labels.append('-1')  # 用-1表示未运行的泵
    return ''.join(labels)

def is_possible_combination(pump_status, target_flow, target_pressure):
    """判断泵组合是否可能满足流量需求和压力约束"""
    active_pumps = [i for i, s in enumerate(pump_status) if s == 1]
    if not active_pumps:
        return False  # 无泵运行

    # 检查压力约束：所有运行泵都必须在各自的压力区间内
    for pump_idx in active_pumps:
        if not check_pump_pressure_valid(pump_idx, target_pressure):
            return False  # 有泵超出压力运行区间

    # 检查流量约束：流量必须在最小和最大可能流量之间
    total_min_flow = sum(
        PUMP_RATED_FLOWS[i] for i in active_pumps) * 0
    
    total_max_flow = sum(PUMP_RATED_FLOWS[i]
                         for i in active_pumps)

    return total_min_flow <= target_flow <= total_max_flow

# ====== 4. 结果格式化 ======
# def format_result(solution, pump_status, target_flow, target_pressure, water_level,pump_num=5):
#     """格式化输出结果"""
#     pump_freqs = [0.0] * pump_num
#     pump_effs = [0.0] * pump_num
#     pump_out_flows = [0.0] * pump_num

#     for pump in solution['pump_details']:
#         pump_id = pump['pump_idx']
#         if 0 <= pump_id < pump_num:
#             pump_freqs[pump_id] = pump['frequency']
#             pump_effs[pump_id] = pump['efficiency']
#             pump_out_flows[pump_id] = pump['flow']

#     return {
#         'Header_Press': round(target_pressure, 2),
#         'Flow_Lower': round(target_flow, 2),
#         'Flow_Upper': round(target_flow + 50, 2),
#         'Liquid_Level': round(water_level, 1),
#         'Pump_Group': ''.join(str(s) for s in pump_status),
#         'P1_Freq': pump_freqs[0],
#         'P2_Freq': pump_freqs[1],
#         'P3_Freq': pump_freqs[2],
#         'P4_Freq': pump_freqs[3],
#         'P5_Freq': pump_freqs[4],
#         'P6_Freq': pump_freqs[5],
#         'P1_Flow': pump_out_flows[0],
#         'P2_Flow': pump_out_flows[1],
#         'P3_Flow': pump_out_flows[2],
#         'P4_Flow': pump_out_flows[3],
#         'P5_Flow': pump_out_flows[4],
#         'P6_Flow': pump_out_flows[5],
#         'Total_Flow': round(solution['total_flow'], 2),
#         'Flow_Deviation': round(abs(solution['total_flow'] - (target_flow + 25)), 2),
#         'P1_Eff': pump_effs[0],
#         'P2_Eff': pump_effs[1],
#         'P3_Eff': pump_effs[2],
#         'P4_Eff': pump_effs[3],
#         'P5_Eff': pump_effs[4],
#         'P6_Eff': pump_effs[5],
#         'Eff': solution['total_efficiency'],
#         'PCTW': solution['kwh_per_kt']
#     }
def format_result(solution, pump_status, target_flow, target_pressure, water_level, pump_num=5):
    """格式化输出结果，根据实际泵数量动态生成字段"""
    pump_freqs = [0.0] * pump_num
    pump_effs = [0.0] * pump_num
    pump_out_flows = [0.0] * pump_num
    print(f'solution: {solution}')
    for pump in solution['pump_details']:
        pump_id = pump['pump_idx']
        if 0 <= pump_id < pump_num:
            pump_freqs[pump_id] = pump['frequency']
            pump_effs[pump_id] = pump['efficiency']
            pump_out_flows[pump_id] = pump['flow']

    # 构建结果字典
    result = {
        'Header_Press': round(target_pressure, 2),
        'Flow_Lower': round(target_flow, 2),
        'Flow_Upper': round(target_flow + 50, 2),
        'Liquid_Level': round(water_level, 1),
        'Pump_Group': ''.join(str(s) for s in pump_status),
        'Total_Flow': round(solution['total_flow'], 2),
        'Flow_Deviation': round(abs(solution['total_flow'] - (target_flow + 25)), 2),
        'Eff': solution['total_efficiency'],
        'PCTW': solution['kwh_per_kt']
    }

    # 动态添加泵相关的字段
    for i in range(pump_num):
        result[f'P{i+1}_Freq'] = pump_freqs[i]
        result[f'P{i+1}_Flow'] = pump_out_flows[i]
        result[f'P{i+1}_Eff'] = pump_effs[i]

    return result