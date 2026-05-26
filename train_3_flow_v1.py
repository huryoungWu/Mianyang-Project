import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os
import time

# ================= 基础设置 =================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("水厂模型训练（推理对齐完整版）")
print("="*60)
print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

# ================= Dataset =================
class WaterPlantDataset(Dataset):
    def __init__(self, discrete_X, continuous_X, y):
        self.discrete_X = torch.tensor(discrete_X, dtype=torch.float32)
        self.continuous_X = torch.tensor(continuous_X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.discrete_X[idx], self.continuous_X[idx], self.y[idx]

# ================= 模型 =================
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

class WaterPlantModel(nn.Module):
    def __init__(self, discrete_dim, continuous_dim, output_dim):
        super().__init__()

        self.input_dim = discrete_dim + continuous_dim
        self.cross_net = CrossNetwork(self.input_dim, num_layers=2)

        self.discrete_fc1 = nn.Linear(discrete_dim, 64)
        self.discrete_fc2 = nn.Linear(64, 32)

        self.continuous_fc1 = nn.Linear(continuous_dim, min(128, continuous_dim*2))
        self.continuous_fc2 = nn.Linear(min(128, continuous_dim*2), 64)

        self.deep_fc1 = nn.Linear(32+64, 128)
        self.deep_fc2 = nn.Linear(128, 64)
        self.deep_fc3 = nn.Linear(64, 32)

        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()

        self.bn_d1 = nn.BatchNorm1d(64)
        self.bn_d2 = nn.BatchNorm1d(32)
        self.bn_c1 = nn.BatchNorm1d(min(128, continuous_dim*2))
        self.bn_c2 = nn.BatchNorm1d(64)
        self.bn_1 = nn.BatchNorm1d(128)
        self.bn_2 = nn.BatchNorm1d(64)
        self.bn_3 = nn.BatchNorm1d(32)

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

# ================= 数据加载 =================
file_paths = [
    r'data/3_revised_data_with_power_0225_0309.csv',
    r'data/3_revised_data_with_power_1226_0225.csv'
]

df_list = []
for f in file_paths:
    if os.path.exists(f):
        print(f"读取: {f}")
        df_list.append(pd.read_csv(f))

if not df_list:
    raise ValueError("没有找到数据文件")

df = pd.concat(df_list, ignore_index=True)
print(f"总数据量: {len(df)}")

# ================= 列定义（自己改） =================
discrete_cols = [
    '三期泵房:管网变频泵状态','三期泵房:管网高压泵状态'  
]
continuous_cols = [
    '三期泵房:管网出厂水压力', '三期泵房:管网变频器运行转速信号', '三期泵房:管网高压泵状态'  
]
target_col = ['三期泵房:出厂水流量']  # 输出 = 1

# ================= 数据 =================
X_d = df[discrete_cols].values
X_c = df[continuous_cols].values
y = df[target_col].values

# ================= 标准化 =================
d_scaler = StandardScaler()
c_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

X_d = d_scaler.fit_transform(X_d)
X_c = c_scaler.fit_transform(X_c)
y = y_scaler.fit_transform(y)

# ================= 划分 =================
idx = np.arange(len(df))
np.random.shuffle(idx)

split = int(0.95 * len(df))
train_idx, val_idx = idx[:split], idx[split:]

train_ds = WaterPlantDataset(X_d[train_idx], X_c[train_idx], y[train_idx])
val_ds   = WaterPlantDataset(X_d[val_idx], X_c[val_idx], y[val_idx])

train_loader = DataLoader(train_ds, batch_size=2048, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=2048)

# ================= 训练 =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = WaterPlantModel(X_d.shape[1], X_c.shape[1], y.shape[1]).to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.MSELoss()

best_loss = 1e9
patience = 10
trigger = 0

print("\n开始训练...\n")

for epoch in range(100):
    model.train()
    train_loss = 0

    for d, c, t in train_loader:
        d, c, t = d.to(device), c.to(device), t.to(device)

        optimizer.zero_grad()
        out = model(d, c)
        loss = criterion(out, t)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for d, c, t in val_loader:
            d, c, t = d.to(device), c.to(device), t.to(device)
            val_loss += criterion(model(d, c), t).item()

    train_loss /= len(train_loader)
    val_loss /= len(val_loader)

    print(f"Epoch {epoch+1}: train={train_loss:.6f}, val={val_loss:.6f}")

    if val_loss < best_loss:
        best_loss = val_loss
        best_state = model.state_dict()
        trigger = 0
    else:
        trigger += 1

    if trigger >= patience:
        print("早停触发")
        break

model.load_state_dict(best_state)

# ================= 保存 =================
torch.save({
    'model_state_dict': best_state,
    'discrete_scaler': d_scaler,
    'continuous_scaler': c_scaler,
    'output_scaler': y_scaler
}, 'water_model.pth')

print("模型已保存")

# ================= 评估 =================
def evaluate(loader):
    model.eval()
    preds, trues = [], []

    with torch.no_grad():
        for d, c, t in loader:
            d, c = d.to(device), c.to(device)
            out = model(d, c).cpu().numpy()
            preds.append(out)
            trues.append(t.numpy())

    preds = y_scaler.inverse_transform(np.vstack(preds))
    trues = y_scaler.inverse_transform(np.vstack(trues))

    return preds.flatten(), trues.flatten()

train_pred, train_true = evaluate(train_loader)
val_pred, val_true = evaluate(val_loader)

def print_metrics(name, y_true, y_pred):
    print(f"\n{name}:")
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("MAE :", mean_absolute_error(y_true, y_pred))
    print("R2  :", r2_score(y_true, y_pred))

print_metrics("训练集", train_true, train_pred)
print_metrics("测试集", val_true, val_pred)

# ================= 抽样 =================
def sample(y_true, y_pred, n=500):
    if len(y_true) <= n:
        return y_true, y_pred
    idx = np.random.choice(len(y_true), n, replace=False)
    return y_true[idx], y_pred[idx]

train_true_s, train_pred_s = sample(train_true, train_pred)
val_true_s, val_pred_s = sample(val_true, val_pred)

# ================= 画图 =================
def plot(y_true, y_pred, title, path):
    plt.figure(figsize=(8,6))
    plt.scatter(y_true, y_pred, alpha=0.6)

    min_v = min(y_true.min(), y_pred.min())
    max_v = max(y_true.max(), y_pred.max())

    plt.plot([min_v, max_v], [min_v, max_v], 'r--')
    plt.title(title)
    plt.xlabel("真实流量")
    plt.ylabel("预测流量")
    plt.grid()

    plt.savefig(path, dpi=300)
    plt.show()

plot(train_true_s, train_pred_s, "训练集", "train.png")
plot(val_true_s, val_pred_s, "测试集", "test.png")

print("\n完成 ✅")