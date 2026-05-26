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
import random
import time

# 设置中文字体，防止绘图乱码
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("水厂数据深度学习模型训练程序启动 (全量数据训练模式)")
print("="*60)
print(f"当前时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("策略变更: 移除状态组合隔离，使用 100% 数据进行训练，以充分挖掘数据价值。")
print("="*60)

# === 动态图特征生成逻辑 (保持不变) ===
pump_physical_order = [
    '一期泵房:P10A2状态', '一期泵房:P11A2状态', '一期泵房:P10A1状态', '一期泵房:P11A1状态',
    '一期泵房:P10B2状态', '一期泵房:P11B2状态', '一期泵房:P10B1状态', '一期泵房:P11B1状态'
]
name_to_position = {name: idx for idx, name in enumerate(pump_physical_order)}

def get_dynamic_chain_graph_features(status_series, pump_order, name_to_pos):
    active_positions = []
    for pump_name in pump_order:
        # 处理可能的非数值情况，确保健壮性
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

# === 模型定义 (保持不变) ===
class WaterPlantDataset(Dataset):
    def __init__(self, discrete_X, continuous_X, graph_features, y):
        self.discrete_X = torch.tensor(discrete_X, dtype=torch.float32)
        self.continuous_X = torch.tensor(continuous_X, dtype=torch.float32)
        self.graph_features = torch.tensor(graph_features, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.discrete_X[idx], self.continuous_X[idx], self.graph_features[idx], self.y[idx]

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

# === 数据预处理与加载 (核心修改部分) ===
print("\n" + "="*40)
print("开始数据预处理 (全量模式)...")
print("="*40)

file_paths = [
    r'data/3_revised_data_with_power_0225_0309.csv',
    r'data/3_revised_data_with_power_1226_0225.csv',
    # '3_revised_data_before1226.csv',
]

df_list = []
for file_path in file_paths:
    if not os.path.exists(file_path):
        print(f"  ⚠️ 文件不存在，跳过: {file_path}")
        continue
    print(f"  读取：{file_path}")
    try:
        df_temp = pd.read_csv(file_path, encoding='gbk')
    except UnicodeDecodeError:
        try:
            df_temp = pd.read_csv(file_path, encoding='gb2312')
        except UnicodeDecodeError:
            df_temp = pd.read_csv(file_path, encoding='utf-8-sig')
    df_list.append(df_temp)

if not df_list:
    raise FileNotFoundError("未找到任何有效的数据文件！请检查文件路径。")

df = pd.concat(df_list, ignore_index=True)
print(f"✅ 成功合并 {len(df_list)} 个文件，总数据量: {len(df)} 条")

# 定义列名
output_cols = [
    '一二期总功率'
]

discrete_cols = [
    '一期泵房:P10A1状态', '一期泵房:P10A2状态', '一期泵房:P10B1状态', '一期泵房:P10B2状态',
    '一期泵房:P11A1状态', '一期泵房:P11A2状态', '一期泵房:P11B1状态', '一期泵房:P11B2状态'
]

continuous_cols = [
    '一二期出厂水流量',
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

# 清理不存在的列
for col_list, name in [(discrete_cols, "离散"), (continuous_cols, "连续"), (output_cols, "输出")]:
    missing = [c for c in col_list if c not in df.columns]
    if missing:
        print(f"  ⚠️ 警告: 以下{name}列不存在，已自动剔除: {missing}")
        col_list[:] = [c for c in col_list if c in df.columns]

if not all([discrete_cols, continuous_cols, output_cols]):
    raise ValueError("关键列缺失，无法继续训练。")

# 【关键修改】不再按 state_combination 划分测试集
# 我们创建一个辅助列仅用于后续的统计分析，不用于划分数据集
df['state_combination'] = df[discrete_cols].astype(str).agg('_'.join, axis=1)
unique_combos = df['state_combination'].nunique()
print(f"📊 数据中包含 {unique_combos} 种不同的泵状态组合。")

# 提取特征
X_discrete_raw = df[discrete_cols].values
X_continuous = df[continuous_cols].values
y = df[output_cols].values

# 生成动态图特征 (向量化优化可选，这里保持循环以确保逻辑清晰)
print("正在生成动态链式图特征 (这可能花费一点时间)...")
graph_features = []
# 为了加速，直接使用 numpy 数组迭代，避免 pandas loc 开销
discrete_np = df[discrete_cols].to_numpy()
for i in range(len(df)):
    # 构造一个临时的 Series 或直接传字典给函数，这里简化处理
    # 修改函数以接受 numpy array 行会更块，但为了复用原函数，构造 dict
    row_dict = {discrete_cols[j]: discrete_np[i, j] for j in range(len(discrete_cols))}
    feat = get_dynamic_chain_graph_features(row_dict, pump_physical_order, name_to_position)
    graph_features.append(feat)
graph_features = np.array(graph_features)
print(f"✅ 图特征生成完成，维度: {graph_features.shape}")

# 标准化
print("正在进行数据标准化...")
discrete_scaler = StandardScaler()
X_discrete_scaled = discrete_scaler.fit_transform(X_discrete_raw)

continuous_scaler = MinMaxScaler()
X_continuous_scaled = continuous_scaler.fit_transform(X_continuous)

graph_scaler = StandardScaler()
graph_features_scaled = graph_scaler.fit_transform(graph_features)

output_scaler = MinMaxScaler()
y_scaled = output_scaler.fit_transform(y)

# 【关键修改】随机划分少量数据作为验证集 (Validation Set)，其余全部用于训练
# 目的：监控过拟合，而不是测试未见过的工况（因为所有工况都参与训练了）
val_ratio = 0.05  # 5% 用于验证，95% 用于训练
indices = np.arange(len(df))
np.random.seed(42)
np.random.shuffle(indices)

split_idx = int(len(df) * (1 - val_ratio))
train_indices = indices[:split_idx]
val_indices = indices[split_idx:]

print(f"🚀 数据划分策略: 训练集 {len(train_indices)} 条 ({100-len(val_indices)*100/len(df):.1f}%), 验证集 {len(val_indices)} 条 ({val_ratio*100:.1f}%)")

# 构建 Dataset
train_dataset = WaterPlantDataset(
    X_discrete_scaled[train_indices],
    X_continuous_scaled[train_indices],
    graph_features_scaled[train_indices],
    y_scaled[train_indices]
)
val_dataset = WaterPlantDataset(
    X_discrete_scaled[val_indices],
    X_continuous_scaled[val_indices],
    graph_features_scaled[val_indices],
    y_scaled[val_indices]
)

# 增大 Batch Size 以利用全量数据加速收敛，同时保持稳定性
batch_size = 4096 
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"💻 使用设备: {device}")

model = WaterPlantModel(
    discrete_dim=X_discrete_scaled.shape[1],
    continuous_dim=X_continuous_scaled.shape[1],
    graph_feature_dim=graph_features_scaled.shape[1],
    output_dim=y_scaled.shape[1]
).to(device)

# 训练设置
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
# 由于数据量增加，可能需要更多 epoch 或者更早收敛，这里设大一点配合早停
num_epochs = 100 
train_losses = []
val_losses = []

# === 训练循环 (带早停) ===
best_val_loss = float('inf')
best_model_state = None
patience = 15  # 增加耐心值，因为数据多了，波动可能更平滑但也可能需要更多轮次收敛
trigger_times = 0
start_time = time.time()

print("\n" + "="*50)
print("开始全量数据训练...")
print(f"早停耐心值: {patience} | 最大 Epochs: {num_epochs}")
print("="*50)

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    for discrete_batch, continuous_batch, graph_batch, y_batch in train_loader:
        discrete_batch = discrete_batch.to(device)
        continuous_batch = continuous_batch.to(device)
        graph_batch = graph_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        outputs = model(discrete_batch, continuous_batch, graph_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    # 验证阶段
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for discrete_batch, continuous_batch, graph_batch, y_batch in val_loader:
            discrete_batch = discrete_batch.to(device)
            continuous_batch = continuous_batch.to(device)
            graph_batch = graph_batch.to(device)
            y_batch = y_batch.to(device)
            outputs = model(discrete_batch, continuous_batch, graph_batch)
            val_loss += criterion(outputs, y_batch).item()
    
    avg_train_loss = train_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    
    # 每 10 轮打印一次详细日志，其他轮次只打印进度
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}] | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}')
    
    # 早停逻辑
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        trigger_times = 0
    else:
        trigger_times += 1
    
    if trigger_times >= patience:
        print(f"\n🛑 早停触发！在第 {epoch+1} 轮停止 (验证损失未改善超过 {patience} 轮)。")
        break

end_time = time.time()
print(f"\n⏱️ 训练总耗时: {end_time - start_time:.2f} 秒")

# 加载最佳模型
if best_model_state is not None:
    model.load_state_dict(best_model_state)
    model.to(device)
    print(f"✨ 已加载最佳模型参数 (Val Loss: {best_val_loss:.6f})")

# === 保存模型 ===
model_save_path = 'water_plant_model_full_data_best.pth'
torch.save({
    'epoch': epoch + 1,
    'model_state_dict': best_model_state,
    'optimizer_state_dict': optimizer.state_dict(),
    'train_losses': train_losses,
    'val_losses': val_losses,
    'best_val_loss': best_val_loss,
    'discrete_scaler': discrete_scaler,
    'continuous_scaler': continuous_scaler,
    'graph_scaler': graph_scaler,
    'output_scaler': output_scaler,
    'pump_physical_order': pump_physical_order,
    'name_to_position': name_to_position,
    'training_strategy': 'full_data_no_isolation'
}, model_save_path)
print(f"💾 最佳模型已保存至: {model_save_path}")

# === 全量评估与分析 ===
print("\n" + "="*60)
print("开始全量数据评估 (基于验证集 + 整体分布分析)...")
print("="*60)

model.eval()
y_pred_val = []
y_true_val = []

with torch.no_grad():
    for discrete_batch, continuous_batch, graph_batch, y_batch in val_loader:
        discrete_batch = discrete_batch.to(device)
        continuous_batch = continuous_batch.to(device)
        graph_batch = graph_batch.to(device)
        outputs = model(discrete_batch, continuous_batch, graph_batch)
        y_pred_val.extend(outputs.cpu().numpy())
        y_true_val.extend(y_batch.numpy())

y_pred_val = np.array(y_pred_val)
y_true_val = np.array(y_true_val)

# 反标准化
y_pred_orig = output_scaler.inverse_transform(y_pred_val)
y_true_orig = output_scaler.inverse_transform(y_true_val)
y_pred_orig = np.maximum(y_pred_orig, 0)

# 计算指标
total_rmse = np.sqrt(mean_squared_error(y_true_orig, y_pred_orig))
total_mae = mean_absolute_error(y_true_orig, y_pred_orig)
total_r2 = r2_score(y_true_orig, y_pred_orig)

print(f"\n📈 验证集整体指标:")
print(f"   RMSE: {total_rmse:.4f}")
print(f"   MAE:  {total_mae:.4f}")
print(f"   R²:   {total_r2:.4f}")

# 新增：按状态组合分析验证集中的表现（虽然所有组合都参与了训练，但看验证集里的表现依然有意义）
# 重建验证集的 DataFrame 以便分组
val_df = df.iloc[val_indices].reset_index(drop=True)
val_df['pred_flow'] = y_pred_orig[:, 0]
val_df['true_flow'] = y_true_orig[:, 0]

print("\n🔍 验证集中各状态组合的表现 (Top 5 样本数最多的组合):")
combo_stats = val_df.groupby('state_combination').agg(
    count=('true_flow', 'size'),
    mae=('true_flow', lambda x: mean_absolute_error(x, val_df.loc[x.index, 'pred_flow'])),
    r2=('true_flow', lambda x: r2_score(x, val_df.loc[x.index, 'pred_flow'])) if len(x)>1 else 1.0
).reset_index()

# 排序并显示前几个
combo_stats_sorted = combo_stats.sort_values('count', ascending=False).head(10)
print(combo_stats_sorted[['state_combination', 'count', 'mae', 'r2']].to_string(index=False))

# 残差分析
residuals = y_true_orig - y_pred_orig
print(f"\n📉 残差分析:")
print(f"   平均残差: {np.mean(residuals):.4f} (接近0表示无系统性偏差)")
print(f"   残差标准差: {np.std(residuals):.4f}")

# === 可视化 ===
print("\n🎨 生成可视化图表...")
plt.figure(figsize=(18, 6))

# 1. 损失曲线
plt.subplot(1, 3, 1)
plt.plot(train_losses, label='Training Loss', alpha=0.7)
plt.plot(val_losses, label='Validation Loss', alpha=0.7)
plt.title('训练与验证损失曲线 (全量数据)')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. 预测 vs 真实 (散点)
plt.subplot(1, 3, 2)
plt.scatter(y_true_orig, y_pred_orig, alpha=0.4, s=15, c='blue', label='样本点')
min_v = min(y_true_orig.min(), y_pred_orig.min())
max_v = max(y_true_orig.max(), y_pred_orig.max())
plt.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='完美预测')
plt.xlabel('真实流量')
plt.ylabel('预测流量')
plt.title(f'验证集预测效果 (R²={total_r2:.3f})')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. 残差分布直方图
plt.subplot(1, 3, 3)
plt.hist(residuals, bins=50, color='green', alpha=0.7, edgecolor='black')
plt.axvline(0, color='red', linestyle='--', linewidth=2, label='零误差线')
plt.xlabel('残差 (真实值 - 预测值)')
plt.ylabel('频数')
plt.title('残差分布直方图')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = 'train_P_full_data_analysis.png'
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"✅ 可视化图表已保存: {plot_path}")

print("\n" + "="*60)
print("训练程序全部完成！")
print("建议：由于使用了全量数据，模型现在应该能更好地捕捉各种泵组合下的非线性关系。")
print("请检查残差分布是否呈现正态分布，以确认模型没有系统性偏差。")
print("="*60)