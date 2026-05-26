import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import os
import time

# === 动态图特征生成函数（与训练代码一致）===
def get_dynamic_chain_graph_features(status_series, pump_order, name_to_pos):
    """
    生成动态链式图特征
    
    参数:
    status_series: 字典，包含泵状态键值对
    pump_order: 泵的物理位置顺序列表
    name_to_pos: 泵名到位置索引的映射字典
    
    返回:
    图特征数组
    """
    active_positions = []
    for pump_name in pump_order:
        val = status_series[pump_name]
        if isinstance(val, (int, float)) and val == 1:
            active_positions.append(name_to_pos[pump_name])
    
    n_active = len(active_positions)
    
    if n_active == 0:
        return np.array([0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    
    active_positions = np.sort(active_positions)
    min_pos = active_positions[0]
    max_pos = active_positions[-1]
    span = max_pos - min_pos
    
    if n_active == 1:
        avg_gap = 0.0
        isolated_count = 1
    else:
        gaps = np.diff(active_positions)
        avg_gap = np.mean(gaps)
        all_active_set = set(active_positions)
        isolated_count = 0
        for pos in active_positions:
            if (pos - 1) not in all_active_set and (pos + 1) not in all_active_set:
                isolated_count += 1
    
    pos_one_hot = np.zeros(8)
    pos_one_hot[active_positions] = 1
    
    features = np.concatenate([
        [n_active, span, avg_gap, min_pos, max_pos, isolated_count],
        pos_one_hot
    ])
    return features

# === Cross Network（与训练代码一致）===
class CrossNetwork(nn.Module):
    def __init__(self, input_dim, num_layers=2):
        super(CrossNetwork, self).__init__()
        self.num_layers = num_layers
        self.W = nn.ParameterList([nn.Parameter(torch.randn(input_dim, 1)) for _ in range(num_layers)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(input_dim)) for _ in range(num_layers)])
        for w in self.W:
            nn.init.xavier_normal_(w)

    def forward(self, x0):
        x = x0
        for i in range(self.num_layers):
            xl_w = torch.matmul(x, self.W[i])
            cross_term = x0 * xl_w
            x = cross_term + self.b[i] + x
        return x

# === WaterPlantModel（与训练代码一致）===
class WaterPlantModel(nn.Module):
    def __init__(self, discrete_dim, continuous_dim, graph_feature_dim, output_dim):
        super(WaterPlantModel, self).__init__()
        self.discrete_dim = discrete_dim
        self.continuous_dim = continuous_dim
        self.graph_feature_dim = graph_feature_dim
        self.output_dim = output_dim
        
        self.cross_input_dim = discrete_dim + continuous_dim
        self.cross_net = CrossNetwork(self.cross_input_dim, num_layers=2)
        
        self.discrete_fc1 = nn.Linear(discrete_dim, 64)
        self.discrete_fc2 = nn.Linear(64, 32)
        
        self.continuous_fc1 = nn.Linear(continuous_dim, min(128, continuous_dim * 2))
        self.continuous_fc2 = nn.Linear(min(128, continuous_dim * 2), 64)
        
        self.graph_fc1 = nn.Linear(graph_feature_dim, 32)
        self.graph_fc2 = nn.Linear(32, 16)
        
        combined_dim = 32 + 64 + 16
        self.deep_fc1 = nn.Linear(combined_dim, 128)
        self.deep_fc2 = nn.Linear(128, 64)
        self.deep_fc3 = nn.Linear(64, 32)
        
        self.dropout = nn.Dropout(0.4)
        self.layer_norm_discrete1 = nn.LayerNorm(64)
        self.layer_norm_discrete2 = nn.LayerNorm(32)
        self.layer_norm_continuous1 = nn.LayerNorm(min(128, continuous_dim * 2))
        self.layer_norm_continuous2 = nn.LayerNorm(64)
        self.layer_norm_graph1 = nn.LayerNorm(32)
        self.layer_norm_graph2 = nn.LayerNorm(16)
        self.layer_norm_deep1 = nn.LayerNorm(128)
        self.layer_norm_deep2 = nn.LayerNorm(64)
        self.layer_norm_deep3 = nn.LayerNorm(32)
        
        self.leaky_relu = nn.LeakyReLU(0.1)
        self.fusion_fc = nn.Linear(self.cross_input_dim + 32, output_dim)

    def forward(self, discrete_x, continuous_x, graph_features):
        x0_cross = torch.cat([discrete_x, continuous_x], dim=1)
        cross_out = self.cross_net(x0_cross)

        d = self.leaky_relu(self.discrete_fc1(discrete_x))
        d = self.layer_norm_discrete1(d)
        d = self.dropout(d)
        d = self.leaky_relu(self.discrete_fc2(d))
        d = self.layer_norm_discrete2(d)
        d = self.dropout(d)
        
        c = self.leaky_relu(self.continuous_fc1(continuous_x))
        c = self.layer_norm_continuous1(c)
        c = self.dropout(c)
        c = self.leaky_relu(self.continuous_fc2(c))
        c = self.layer_norm_continuous2(c)
        c = self.dropout(c)
        
        g = self.leaky_relu(self.graph_fc1(graph_features))
        g = self.layer_norm_graph1(g)
        g = self.dropout(g)
        g = self.leaky_relu(self.graph_fc2(g))
        g = self.layer_norm_graph2(g)
        g = self.dropout(g)
        
        combined = torch.cat([d, c, g], dim=1)
        x = self.leaky_relu(self.deep_fc1(combined))
        x = self.layer_norm_deep1(x)
        x = self.dropout(x)
        x = self.leaky_relu(self.deep_fc2(x))
        x = self.layer_norm_deep2(x)
        x = self.dropout(x)
        x = self.leaky_relu(self.deep_fc3(x))
        x = self.layer_norm_deep3(x)
        deep_out = self.dropout(x)

        fused = torch.cat([cross_out, deep_out], dim=1)
        output = self.fusion_fc(fused)
        return output

# === 预测器主类 ===
class WaterPlantPredictorFullData:
    """
    水厂流量预测器类（全量数据模型）
    提供简洁接口用于预测水厂流量
    """
    
    def __init__(self, model_path=r'weight\water_plant_model_full_data_best.pth'):
        """
        初始化预测器
        
        参数:
        model_path: 训练好的模型文件路径
        """
        self.model = None
        self.discrete_scaler = None
        self.continuous_scaler = None
        self.graph_scaler = None
        self.output_scaler = None
        self.pump_physical_order = None
        self.name_to_position = None
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件 '{model_path}' 不存在")
        
        print(f"正在加载模型: {model_path}")
        start_time = time.time()
        
        # 加载检查点
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        # 获取模型参数
        discrete_dim = checkpoint['discrete_scaler'].n_features_in_
        # print(f" discrete_dim: {discrete_dim}")
        continuous_dim = checkpoint['continuous_scaler'].n_features_in_
        # print(f" continuous_dim: {continuous_dim}")
        graph_feature_dim = checkpoint['graph_scaler'].n_features_in_
        # print(f" graph_feature_dim: {graph_feature_dim}")
        output_dim = checkpoint['output_scaler'].n_features_in_
        # print(f" output_dim: {output_dim}")
        
        # 初始化模型
        self.model = WaterPlantModel(discrete_dim, continuous_dim, graph_feature_dim, output_dim)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # 加载标准化器
        self.discrete_scaler = checkpoint['discrete_scaler']
        self.continuous_scaler = checkpoint['continuous_scaler']
        self.graph_scaler = checkpoint['graph_scaler']
        self.output_scaler = checkpoint['output_scaler']
        
        # 加载泵位置信息
        self.pump_physical_order = checkpoint['pump_physical_order']
        self.name_to_position = checkpoint['name_to_position']
        
        load_time = time.time() - start_time
        print(f"✅ 模型加载完成，耗时: {load_time:.2f} 秒")
        print(f"模型信息:")
        print(f"  - 离散特征维度: {discrete_dim}")
        print(f"  - 连续特征维度: {continuous_dim}")
        print(f"  - 图特征维度: {graph_feature_dim}")
        print(f"  - 输出维度: {output_dim}")
        print(f"  - 训练策略: {checkpoint.get('training_strategy', 'full_data_no_isolation')}")
        
    def _generate_graph_features(self, discrete_data_dict):
        """
        生成图特征
        
        参数:
        discrete_data_dict: 离散特征字典
        
        返回:
        图特征数组
        """
        graph_feature = get_dynamic_chain_graph_features(
            discrete_data_dict, 
            self.pump_physical_order, 
            self.name_to_position
        )
        return graph_feature.reshape(1, -1)
    
    def predict_single(self, discrete_data, continuous_data):
        """
        预测单个样本的流量
        
        参数:
        discrete_data: 离散特征列表/数组 (8个泵状态: 0/1)
        continuous_data: 连续特征列表/数组 (9个运行参数)
        
        返回:
        预测的流量值 (标量)
        """
        # 转换为numpy数组
        discrete_arr = np.array(discrete_data, dtype=np.float32).reshape(1, -1)
        continuous_arr = np.array(continuous_data, dtype=np.float32).reshape(1, -1)
        
        # 标准化连续特征
        discrete_scaled = self.discrete_scaler.transform(discrete_arr)
        continuous_scaled = self.continuous_scaler.transform(continuous_arr)
        
        # 创建离散特征字典用于生成图特征
        discrete_features = [
            '一期泵房:P10A1状态', '一期泵房:P10A2状态', '一期泵房:P10B1状态', '一期泵房:P10B2状态',
            '一期泵房:P11A1状态', '一期泵房:P11A2状态', '一期泵房:P11B1状态', '一期泵房:P11B2状态'
        ]
        discrete_dict = {name: discrete_data[i] for i, name in enumerate(discrete_features)}
        
        # 生成图特征
        graph_feature = self._generate_graph_features(discrete_dict)
        graph_scaled = self.graph_scaler.transform(graph_feature)
        
        # 转换为tensor
        discrete_tensor = torch.tensor(discrete_scaled, dtype=torch.float32)
        continuous_tensor = torch.tensor(continuous_scaled, dtype=torch.float32)
        graph_tensor = torch.tensor(graph_scaled, dtype=torch.float32)
        
        # 预测
        with torch.no_grad():
            prediction = self.model(discrete_tensor, continuous_tensor, graph_tensor)
            prediction_np = prediction.numpy()
        
        # 反标准化
        prediction_original = self.output_scaler.inverse_transform(prediction_np)
        prediction_original = np.maximum(prediction_original, 0)
        
        return float(prediction_original[0][0])
    
    def predict_batch(self, discrete_data, continuous_data):
        """
        批量预测流量
        
        参数:
        discrete_data: 离散特征数组 (n_samples, 8)
        continuous_data: 连续特征数组 (n_samples, 9)
        
        返回:
        预测的流量值数组 (n_samples,)
        """
        # 转换为numpy数组
        discrete_arr = np.array(discrete_data, dtype=np.float32)
        continuous_arr = np.array(continuous_data, dtype=np.float32)
        
        if discrete_arr.ndim == 1:
            discrete_arr = discrete_arr.reshape(1, -1)
        if continuous_arr.ndim == 1:
            continuous_arr = continuous_arr.reshape(1, -1)
        
        n_samples = discrete_arr.shape[0]
        
        # 标准化连续特征
        discrete_scaled = self.discrete_scaler.transform(discrete_arr)
        continuous_scaled = self.continuous_scaler.transform(continuous_arr)
        
        # 生成图特征
        discrete_features = [
            '一期泵房:P10A1状态', '一期泵房:P10A2状态', '一期泵房:P10B1状态', '一期泵房:P10B2状态',
            '一期泵房:P11A1状态', '一期泵房:P11A2状态', '一期泵房:P11B1状态', '一期泵房:P11B2状态'
        ]
        
        graph_features_list = []
        for i in range(n_samples):
            discrete_dict = {name: discrete_arr[i, j] for j, name in enumerate(discrete_features)}
            graph_feature = get_dynamic_chain_graph_features(
                discrete_dict, 
                self.pump_physical_order, 
                self.name_to_position
            )
            graph_features_list.append(graph_feature)
        
        graph_features = np.array(graph_features_list)
        graph_scaled = self.graph_scaler.transform(graph_features)
        
        # 转换为tensor
        discrete_tensor = torch.tensor(discrete_scaled, dtype=torch.float32)
        continuous_tensor = torch.tensor(continuous_scaled, dtype=torch.float32)
        graph_tensor = torch.tensor(graph_scaled, dtype=torch.float32)
        
        # 预测
        with torch.no_grad():
            predictions = self.model(discrete_tensor, continuous_tensor, graph_tensor)
            predictions_np = predictions.numpy()
        
        # 反标准化
        predictions_original = self.output_scaler.inverse_transform(predictions_np)
        predictions_original = np.maximum(predictions_original, 0)
        
        return predictions_original.flatten()
    
    def predict_from_dataframe(self, df):
        """
        从DataFrame预测流量
        
        参数:
        df: DataFrame，包含以下列:
            discrete_cols: 8个泵状态列
            continuous_cols: 9个运行参数列
            
        返回:
            预测的流量值数组
        """
        # 定义列名
        discrete_cols = [
            '一期泵房:P10A1状态', '一期泵房:P10A2状态', '一期泵房:P10B1状态', '一期泵房:P10B2状态',
            '一期泵房:P11A1状态', '一期泵房:P11A2状态', '一期泵房:P11B1状态', '一期泵房:P11B2状态'
        ]
        
        continuous_cols = [
            '一期泵房:出厂水压力',
            '一期泵房:变频器P11A1运行信号', '一期泵房:变频器P11A2运行信号',
            '一期泵房:变频器P11B1运行信号', '一期泵房:变频器P11B2运行信号',
            '一期泵房:P10A1运行信号', '一期泵房:P10A2运行信号',
            '一期泵房:P10B1运行信号', '一期泵房:P10B2运行信号'
        ]
        
        # 检查列是否存在
        missing_discrete = [col for col in discrete_cols if col not in df.columns]
        missing_continuous = [col for col in continuous_cols if col not in df.columns]
        
        if missing_discrete:
            raise ValueError(f"缺失离散特征列: {missing_discrete}")
        if missing_continuous:
            raise ValueError(f"缺失连续特征列: {missing_continuous}")
        
        # 提取数据
        discrete_data = df[discrete_cols].values
        continuous_data = df[continuous_cols].values
        
        return self.predict_batch(discrete_data, continuous_data)

# === 测试代码 ===
if __name__ == "__main__":
    print("="*60)
    print("水厂流量预测器测试（全量数据模型）")
    print("="*60)
    
    try:
        # 创建预测器实例
        predictor = WaterPlantPredictorFullData()
        
        # 测试单个样本预测
        print("\n🔍 测试单个样本预测:")
        discrete_sample = [1, 0, 0, 0, 0, 1, 0, 0]
        continuous_sample = [0.35, 0, 1000, 0, 0, 1488, 0, 0, 0]
        
        result = predictor.predict_single(discrete_sample, continuous_sample)
        print(f"单个样本预测结果: {result:.2f} 立方米/小时")
        
        # 测试批量预测
        print("\n🔍 测试批量预测:")
        discrete_samples = [
            [1, 0, 0, 0, 0, 1, 0, 1],
            [1, 0, 0, 0, 0, 1, 0, 1],
            [1, 0, 0, 0, 0, 1, 0, 1],
            [1, 0, 0, 0, 0, 1, 0, 1],
            [1, 0, 0, 0, 0, 1, 0, 1],
            [1, 0, 0, 0, 0, 1, 0, 1]
        ]
        
        continuous_samples = [
            [0.35, 0, 900, 0, 900, 1488, 0, 0, 0],
            [0.35, 0, 900, 0, 930, 1488, 0, 0, 0],
            [0.35, 0, 900, 0, 960, 1488, 0, 0, 0],
            [0.35, 0, 900, 0, 990, 1488, 0, 0, 0],
            [0.35, 0, 900, 0, 1020, 1488, 0, 0, 0],
            [0.35, 0, 900, 0, 1050, 1488, 0, 0, 0],
        ]
        
        results = predictor.predict_batch(discrete_samples, continuous_samples)
        for i, result in enumerate(results):
            print(f"样本 {i+1} 预测结果: {result:.2f} 立方米/小时")
        
        # 测试从DataFrame预测
        print("\n🔍 测试从DataFrame预测:")
        test_df = pd.DataFrame({
            '一期泵房:P10A1状态': [1, 0, 1],
            '一期泵房:P10A2状态': [0, 1, 1],
            '一期泵房:P10B1状态': [1, 0, 0],
            '一期泵房:P10B2状态': [0, 1, 0],
            '一期泵房:P11A1状态': [1, 0, 1],
            '一期泵房:P11A2状态': [0, 1, 1],
            '一期泵房:P11B1状态': [1, 0, 0],
            '一期泵房:P11B2状态': [0, 1, 0],
            '一期泵房:出厂水压力': [0.5, 0.4, 0.4],
            '一期泵房:变频器P11A1运行信号': [1300, 0, 1300],
            '一期泵房:变频器P11A2运行信号': [0, 1300, 0],
            '一期泵房:变频器P11B1运行信号': [1300, 0, 0],
            '一期泵房:变频器P11B2运行信号': [0, 1300, 1300],
            '一期泵房:P10A1运行信号': [1, 0, 1],
            '一期泵房:P10A2运行信号': [0, 1, 1],
            '一期泵房:P10B1运行信号': [1, 0, 0],
            '一期泵房:P10B2运行信号': [0, 1, 0]
        })
        
        df_results = predictor.predict_from_dataframe(test_df)
        for i, result in enumerate(df_results):
            print(f"DataFrame 样本 {i+1} 预测结果: {result:.2f} 立方米/小时")
            
        print("\n" + "="*60)
        print("✅ 所有测试通过！")
        print("="*60)
        
    except FileNotFoundError as e:
        print(f"❌ 错误: {e}")
        print("请确保模型文件 'water_plant_model_full_data_best.pth' 存在")
    except Exception as e:
        print(f"❌ 运行时错误: {e}")
