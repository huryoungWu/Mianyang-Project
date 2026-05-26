import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Cross Network（与训练代码一致）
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

# WaterPlantModel（与训练代码一致）
class WaterPlantModel(nn.Module):
    def __init__(self, discrete_dim, continuous_dim, output_dim):
        super(WaterPlantModel, self).__init__()
        
        self.discrete_dim = discrete_dim
        self.continuous_dim = continuous_dim
        self.input_dim = discrete_dim + continuous_dim
        
        self.cross_net = CrossNetwork(self.input_dim, num_layers=2)
        
        self.discrete_fc1 = nn.Linear(discrete_dim, 64)
        self.discrete_fc2 = nn.Linear(64, 32)
        
        self.continuous_fc1 = nn.Linear(continuous_dim, min(128, continuous_dim * 2))
        self.continuous_fc2 = nn.Linear(min(128, continuous_dim * 2), 64)
        
        combined_dim = 32 + 64
        
        self.deep_fc1 = nn.Linear(combined_dim, 128)
        self.deep_fc2 = nn.Linear(128, 64)
        self.deep_fc3 = nn.Linear(64, 32)
        self.deep_fc4 = nn.Linear(32, output_dim)
        
        self.dropout = nn.Dropout(0.3)
        self.batch_norm_discrete1 = nn.BatchNorm1d(64)
        self.batch_norm_discrete2 = nn.BatchNorm1d(32)
        self.batch_norm_continuous1 = nn.BatchNorm1d(min(128, continuous_dim * 2))
        self.batch_norm_continuous2 = nn.BatchNorm1d(64)
        self.batch_norm_deep1 = nn.BatchNorm1d(128)
        self.batch_norm_deep2 = nn.BatchNorm1d(64)
        self.batch_norm_deep3 = nn.BatchNorm1d(32)
        
        self.relu = nn.ReLU()
        self.fusion_fc = nn.Linear(self.input_dim + 32, output_dim)

    def forward(self, discrete_x, continuous_x):
        x0 = torch.cat([discrete_x, continuous_x], dim=1)
        cross_out = self.cross_net(x0)
        
        d = self.relu(self.discrete_fc1(discrete_x))
        d = self.batch_norm_discrete1(d)
        d = self.dropout(d)
        d = self.relu(self.discrete_fc2(d))
        d = self.batch_norm_discrete2(d)
        d = self.dropout(d)
        
        c = self.relu(self.continuous_fc1(continuous_x))
        c = self.batch_norm_continuous1(c)
        c = self.dropout(c)
        c = self.relu(self.continuous_fc2(c))
        c = self.batch_norm_continuous2(c)
        c = self.dropout(c)
        
        combined = torch.cat([d, c], dim=1)
        x = self.relu(self.deep_fc1(combined))
        x = self.batch_norm_deep1(x)
        x = self.dropout(x)
        x = self.relu(self.deep_fc2(x))
        x = self.batch_norm_deep2(x)
        x = self.dropout(x)
        x = self.relu(self.deep_fc3(x))
        x = self.batch_norm_deep3(x)
        deep_out = self.dropout(x)
        
        fused = torch.cat([cross_out, deep_out], dim=1)
        output = self.fusion_fc(fused)
        return output

class WaterPlantPredictor_3_period:
    """
    水厂流量预测器类
    提供简洁接口用于预测水厂流量
    """
    
    def __init__(self, model_path=r'weight\water_plant_model_by_state_pressure_combination.pth'):
        """
        初始化预测器
        
        参数:
        model_path: 训练好的模型文件路径
        """
        self.model = None
        self.discrete_scaler = None
        self.continuous_scaler = None
        self.output_scaler = None
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件 '{model_path}' 不存在")
        
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        discrete_dim = checkpoint['discrete_scaler'].n_features_in_
        continuous_dim = checkpoint['continuous_scaler'].n_features_in_
        output_dim = checkpoint['output_scaler'].n_features_in_
        
        self.model = WaterPlantModel(discrete_dim, continuous_dim, output_dim)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        self.discrete_scaler = checkpoint['discrete_scaler']
        self.continuous_scaler = checkpoint['continuous_scaler']
        self.output_scaler = checkpoint['output_scaler']
        
        print(f"模型加载成功，设备: {self.device}")
        print(f"离散特征维度: {discrete_dim}, 连续特征维度: {continuous_dim}, 输出维度: {output_dim}")

    def predict_single(self, discrete_features, continuous_features):
        """
        预测单个样本的流量
        
        参数:
        discrete_features: 离散特征列表/数组 (泵状态: 0/1)
        continuous_features: 连续特征列表/数组 (压力、转速等)
        
        返回:
        预测的流量值 (标量)
        """
        discrete_arr = np.array(discrete_features, dtype=np.float32).reshape(1, -1)
        continuous_arr = np.array(continuous_features, dtype=np.float32).reshape(1, -1)
        
        discrete_scaled = self.discrete_scaler.transform(discrete_arr)
        continuous_scaled = self.continuous_scaler.transform(continuous_arr)
        
        discrete_tensor = torch.tensor(discrete_scaled, dtype=torch.float32).to(self.device)
        continuous_tensor = torch.tensor(continuous_scaled, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            prediction = self.model(discrete_tensor, continuous_tensor)
            prediction_np = prediction.cpu().numpy()
        
        prediction_original = self.output_scaler.inverse_transform(prediction_np)
        prediction_original = np.maximum(prediction_original, 0)
        
        return float(prediction_original[0][0])

    def predict_batch(self, discrete_features, continuous_features):
        """
        批量预测流量
        
        参数:
        discrete_features: 离散特征数组 (n_samples, n_discrete_features)
        continuous_features: 连续特征数组 (n_samples, n_continuous_features)
        
        返回:
        预测的流量值数组 (n_samples,)
        """
        discrete_arr = np.array(discrete_features, dtype=np.float32)
        continuous_arr = np.array(continuous_features, dtype=np.float32)
        
        if discrete_arr.ndim == 1:
            discrete_arr = discrete_arr.reshape(1, -1)
        if continuous_arr.ndim == 1:
            continuous_arr = continuous_arr.reshape(1, -1)
        
        discrete_scaled = self.discrete_scaler.transform(discrete_arr)
        continuous_scaled = self.continuous_scaler.transform(continuous_arr)
        
        discrete_tensor = torch.tensor(discrete_scaled, dtype=torch.float32).to(self.device)
        continuous_tensor = torch.tensor(continuous_scaled, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(discrete_tensor, continuous_tensor)
            predictions_np = predictions.cpu().numpy()
        
        predictions_original = self.output_scaler.inverse_transform(predictions_np)
        predictions_original = np.maximum(predictions_original, 0)
        
        return predictions_original.flatten()

    def predict(self, discrete_features, continuous_features):
        """
        预测水流量（兼容性方法）
        
        参数:
        discrete_features: 离散特征列表/数组 (泵状态: 0/1)
        continuous_features: 连续特征列表/数组 (压力、转速等)
        
        返回:
        预测的流量值
        """
        return self.predict_single(discrete_features, continuous_features)

# 测试代码
if __name__ == "__main__":
    # 创建预测器实例
    predictor = WaterPlantPredictor_3_period()
    
    # 测试单个样本预测
    discrete_sample = [1, 0]  # 示例泵状态组合
    continuous_sample = [0.3, 990, 0]  # 示例运行参数
    
    result = predictor.predict_single(discrete_sample, continuous_sample)
    print(f"单个样本预测结果: {result:.2f} 立方米/小时")
    
    # 测试批量预测
    discrete_samples = [
        [1, 0],
        [0, 1],
        [1, 1]
    ]
    
    continuous_samples = [
        [0.5, 990, 0],
        [0.35, 0, 1],
        [0.35, 800, 1]
    ]
    
    results = predictor.predict_batch(discrete_samples, continuous_samples)
    for i, result in enumerate(results):
        print(f"样本 {i+1} 预测结果: {result:.2f} 立方米/小时")
