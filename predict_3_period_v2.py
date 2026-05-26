import os
import numpy as np
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')

# ======================== Cross Network ========================
class CrossNetwork(nn.Module):
    def __init__(self, input_dim, num_layers=2):
        super().__init__()
        self.W = nn.ParameterList([nn.Parameter(torch.randn(input_dim, 1)) for _ in range(num_layers)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(input_dim)) for _ in range(num_layers)])

        for w in self.W:
            nn.init.xavier_normal_(w)

    def forward(self, x0):
        x = x0
        for i in range(len(self.W)):
            xl_w = torch.matmul(x, self.W[i])
            x = x0 * xl_w + self.b[i] + x
        return x

# ======================== 模型（与训练完全一致） ========================
class WaterPlantModel(nn.Module):
    def __init__(self, discrete_dim, continuous_dim, output_dim):
        super().__init__()

        self.input_dim = discrete_dim + continuous_dim
        self.cross_net = CrossNetwork(self.input_dim, num_layers=2)

        # 离散
        self.discrete_fc1 = nn.Linear(discrete_dim, 64)
        self.discrete_fc2 = nn.Linear(64, 32)

        # 连续
        self.continuous_fc1 = nn.Linear(continuous_dim, min(128, continuous_dim * 2))
        self.continuous_fc2 = nn.Linear(min(128, continuous_dim * 2), 64)

        # Deep
        self.deep_fc1 = nn.Linear(32 + 64, 128)
        self.deep_fc2 = nn.Linear(128, 64)
        self.deep_fc3 = nn.Linear(64, 32)

        # BN（名字必须一致）
        self.bn_d1 = nn.BatchNorm1d(64)
        self.bn_d2 = nn.BatchNorm1d(32)
        self.bn_c1 = nn.BatchNorm1d(min(128, continuous_dim * 2))
        self.bn_c2 = nn.BatchNorm1d(64)
        self.bn_1 = nn.BatchNorm1d(128)
        self.bn_2 = nn.BatchNorm1d(64)
        self.bn_3 = nn.BatchNorm1d(32)

        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()

        self.fusion_fc = nn.Linear(self.input_dim + 32, output_dim)

    def forward(self, d_x, c_x):
        x0 = torch.cat([d_x, c_x], dim=1)
        cross_out = self.cross_net(x0)

        d = self.relu(self.bn_d1(self.discrete_fc1(d_x)))
        d = self.dropout(d)
        d = self.relu(self.bn_d2(self.discrete_fc2(d)))
        d = self.dropout(d)

        c = self.relu(self.bn_c1(self.continuous_fc1(c_x)))
        c = self.dropout(c)
        c = self.relu(self.bn_c2(self.continuous_fc2(c)))
        c = self.dropout(c)

        x = torch.cat([d, c], dim=1)

        x = self.relu(self.bn_1(self.deep_fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn_2(self.deep_fc2(x)))
        x = self.dropout(x)
        x = self.relu(self.bn_3(self.deep_fc3(x)))
        deep_out = self.dropout(x)

        fused = torch.cat([cross_out, deep_out], dim=1)
        return self.fusion_fc(fused)

# ======================== Predictor ========================
class WaterPlantPredictor_3_period:
    def __init__(self, model_path='water_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        # 加载 scaler
        self.discrete_scaler = checkpoint['discrete_scaler']
        self.continuous_scaler = checkpoint['continuous_scaler']
        self.output_scaler = checkpoint['output_scaler']

        # 自动获取维度
        discrete_dim = self.discrete_scaler.n_features_in_
        continuous_dim = self.continuous_scaler.n_features_in_
        output_dim = self.output_scaler.n_features_in_

        # 初始化模型
        self.model = WaterPlantModel(discrete_dim, continuous_dim, output_dim)

        # 加载权重（严格模式）
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)

        self.model.to(self.device)
        self.model.eval()

        print("✅ 模型加载成功")
        print(f"设备: {self.device}")
        print(f"离散维度: {discrete_dim}")
        print(f"连续维度: {continuous_dim}")

    # ================= 单样本 =================
    def predict_single(self, discrete_features, continuous_features):
        d = np.array(discrete_features, dtype=np.float32).reshape(1, -1)
        c = np.array(continuous_features, dtype=np.float32).reshape(1, -1)

        d = self.discrete_scaler.transform(d)
        c = self.continuous_scaler.transform(c)

        d = torch.tensor(d, dtype=torch.float32).to(self.device)
        c = torch.tensor(c, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            pred = self.model(d, c).cpu().numpy()

        pred = self.output_scaler.inverse_transform(pred)
        pred = np.maximum(pred, 0)

        return float(pred[0][0])

    # ================= 批量 =================
    def predict_batch(self, discrete_features, continuous_features):
        d = np.array(discrete_features, dtype=np.float32)
        c = np.array(continuous_features, dtype=np.float32)

        if d.ndim == 1:
            d = d.reshape(1, -1)
        if c.ndim == 1:
            c = c.reshape(1, -1)

        d = self.discrete_scaler.transform(d)
        c = self.continuous_scaler.transform(c)

        d = torch.tensor(d, dtype=torch.float32).to(self.device)
        c = torch.tensor(c, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            pred = self.model(d, c).cpu().numpy()

        pred = self.output_scaler.inverse_transform(pred)
        pred = np.maximum(pred, 0)

        return pred.flatten()

    def predict(self, d, c):
        return self.predict_single(d, c)

# ======================== 测试 ========================
if __name__ == "__main__":
    predictor = WaterPlantPredictor_3_period()

    print("\n--- 单样本测试 ---")
    d = [1, 0]
    c = [0.3, 990, 0]

    result = predictor.predict(d, c)
    print(f"预测流量: {result:.2f}")

    print("\n--- 批量测试 ---")
    d_batch = [[1,0],[0,1],[1,1]]
    c_batch = [[0.35,990,0],[0.35,0,1],[0.4,990,1]]

    results = predictor.predict_batch(d_batch, c_batch)
    for i, r in enumerate(results):
        print(f"样本{i+1}: {r:.2f}")