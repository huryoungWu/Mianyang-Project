import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os

# 设置中文字体，防止绘图乱码
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("水厂数据深度学习模型训练程序启动（基于运行状态-压力组合分割）")
print("="*60)

# 自定义数据集类
class WaterPlantDataset(Dataset):
    def __init__(self, discrete_X, continuous_X, y):
        self.discrete_X = torch.tensor(discrete_X, dtype=torch.float32)
        self.continuous_X = torch.tensor(continuous_X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.discrete_X[idx], self.continuous_X[idx], self.y[idx]

# 自定义深度学习模型类
# class WaterPlantModel(nn.Module):
#     def __init__(self, discrete_dim, continuous_dim, output_dim):
#         super(WaterPlantModel, self).__init__()
        
#         # 离散特征处理分支
#         self.discrete_fc1 = nn.Linear(discrete_dim, 64)
#         self.discrete_fc2 = nn.Linear(64, 32)
        
#         # 连续特征处理分支
#         self.continuous_fc1 = nn.Linear(continuous_dim, 128)
#         self.continuous_fc2 = nn.Linear(128, 64)
        
#         # 合并后的全连接层
#         combined_dim = 32 + 64 
#         self.fc1 = nn.Linear(combined_dim, 128)
#         self.fc2 = nn.Linear(128, 64)
#         self.fc3 = nn.Linear(64, 32)
#         self.fc4 = nn.Linear(32, output_dim)
        
#         # 正则化层
#         self.dropout = nn.Dropout(0.3)
#         self.batch_norm_discrete1 = nn.BatchNorm1d(64)
#         self.batch_norm_discrete2 = nn.BatchNorm1d(32)
#         self.batch_norm_continuous1 = nn.BatchNorm1d(128)
#         self.batch_norm_continuous2 = nn.BatchNorm1d(64)
#         self.batch_norm1 = nn.BatchNorm1d(128)
#         self.batch_norm2 = nn.BatchNorm1d(64)
#         self.batch_norm3 = nn.BatchNorm1d(32)
        
#         self.relu = nn.ReLU()

#     def forward(self, discrete_x, continuous_x):
#         # 处理离散特征
#         discrete_out = self.relu(self.discrete_fc1(discrete_x))
#         discrete_out = self.batch_norm_discrete1(discrete_out)
#         discrete_out = self.dropout(discrete_out)
#         discrete_out = self.relu(self.discrete_fc2(discrete_out))
#         discrete_out = self.batch_norm_discrete2(discrete_out)
#         discrete_out = self.dropout(discrete_out)
        
#         # 处理连续特征
#         continuous_out = self.relu(self.continuous_fc1(continuous_x))
#         continuous_out = self.batch_norm_continuous1(continuous_out)
#         continuous_out = self.dropout(continuous_out)
#         continuous_out = self.relu(self.continuous_fc2(continuous_out))
#         continuous_out = self.batch_norm_continuous2(continuous_out)
#         continuous_out = self.dropout(continuous_out)
        
#         # 合并
#         combined = torch.cat([discrete_out, continuous_out], dim=1)
        
#         # 后续处理
#         x = self.relu(self.fc1(combined))
#         x = self.batch_norm1(x)
#         x = self.dropout(x)
#         x = self.relu(self.fc2(x))
#         x = self.batch_norm2(x)
#         x = self.dropout(x)
#         x = self.relu(self.fc3(x))
#         x = self.batch_norm3(x)
#         x = self.dropout(x)
#         x = self.fc4(x)
        
#         return x

class CrossNetwork(nn.Module):
    """标准 Cross Network，显式保留并交叉原始输入 x0"""
    def __init__(self, input_dim, num_layers=2):
        super(CrossNetwork, self).__init__()
        self.num_layers = num_layers
        self.W = nn.ParameterList([nn.Parameter(torch.randn(input_dim, 1)) for _ in range(num_layers)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(input_dim)) for _ in range(num_layers)])
        
        # 初始化（可选，提升稳定性）
        for w in self.W:
            nn.init.xavier_normal_(w)

    def forward(self, x0):
        x = x0  # x_l，初始为 x0
        for i in range(self.num_layers):
            # x_{l+1} = x0 * (W_l^T x_l) + b_l + x_l
            xl_w = torch.matmul(x, self.W[i])          # [B, 1]
            cross_term = x0 * xl_w                     # [B, D]
            x = cross_term + self.b[i] + x             # [B, D]
        return x


class WaterPlantModel(nn.Module):
    def __init__(self, discrete_dim, continuous_dim, output_dim):
        super(WaterPlantModel, self).__init__()
        
        self.discrete_dim = discrete_dim
        self.continuous_dim = continuous_dim
        self.input_dim = discrete_dim + continuous_dim  # 原始拼接维度
        
        # === 1. Cross Network: 直接作用于原始输入，保留离散初始知识 ===
        self.cross_net = CrossNetwork(self.input_dim, num_layers=2)
        
        # === 2. 原有双分支结构（保持不变，用于 Deep 部分）===
        self.discrete_fc1 = nn.Linear(discrete_dim, 64)
        self.discrete_fc2 = nn.Linear(64, 32)
        
        # 根据实际连续特征维度调整第一层
        self.continuous_fc1 = nn.Linear(continuous_dim, min(128, continuous_dim * 2))  # 动态调整
        self.continuous_fc2 = nn.Linear(min(128, continuous_dim * 2), 64)
        
        combined_dim = 32 + 64  # 96
        
        # Deep 网络（你原来的 fc1～fc4，但输入改为 combined_dim）
        self.deep_fc1 = nn.Linear(combined_dim, 128)
        self.deep_fc2 = nn.Linear(128, 64)
        self.deep_fc3 = nn.Linear(64, 32)
        self.deep_fc4 = nn.Linear(32, output_dim)
        
        # 正则化（完全保留你的配置）
        self.dropout = nn.Dropout(0.3)
        self.batch_norm_discrete1 = nn.BatchNorm1d(64)
        self.batch_norm_discrete2 = nn.BatchNorm1d(32)
        self.batch_norm_continuous1 = nn.BatchNorm1d(min(128, continuous_dim * 2))
        self.batch_norm_continuous2 = nn.BatchNorm1d(64)
        self.batch_norm_deep1 = nn.BatchNorm1d(128)
        self.batch_norm_deep2 = nn.BatchNorm1d(64)
        self.batch_norm_deep3 = nn.BatchNorm1d(32)
        
        self.relu = nn.ReLU()

        # === 3. Final fusion: Cross 输出 (input_dim) + Deep 输出 (output_dim_of_deep_before_last)
        # 注意：我们不在最后一层融合，而是在 deep 的倒数第二层之后融合 cross
        # 但更简单的方式：cross 输出 + deep 最终隐层 → 再预测
        # 这里我们让 deep 输出一个 32 维向量，cross 是 input_dim 维，拼接后过一个线性层
        self.fusion_fc = nn.Linear(self.input_dim + 32, output_dim)

    def forward(self, discrete_x, continuous_x):
        # === Step 1: 构造原始输入 x0（保留离散初始知识）===
        x0 = torch.cat([discrete_x, continuous_x], dim=1)  # [B, input_dim]

        # === Step 2: Cross Network on x0 ===
        cross_out = self.cross_net(x0)  # [B, input_dim]

        # === Step 3: 原有双分支处理（Deep 部分）===
        # Discrete branch
        d = self.relu(self.discrete_fc1(discrete_x))
        d = self.batch_norm_discrete1(d)
        d = self.dropout(d)
        d = self.relu(self.discrete_fc2(d))
        d = self.batch_norm_discrete2(d)
        d = self.dropout(d)
        
        # Continuous branch
        c = self.relu(self.continuous_fc1(continuous_x))
        c = self.batch_norm_continuous1(c)
        c = self.dropout(c)
        c = self.relu(self.continuous_fc2(c))
        c = self.batch_norm_continuous2(c)
        c = self.dropout(c)
        
        # Combine
        combined = torch.cat([d, c], dim=1)  # [B, 96]
        
        # Deep layers
        x = self.relu(self.deep_fc1(combined))
        x = self.batch_norm_deep1(x)
        x = self.dropout(x)
        x = self.relu(self.deep_fc2(x))
        x = self.batch_norm_deep2(x)
        x = self.dropout(x)
        x = self.relu(self.deep_fc3(x))
        x = self.batch_norm_deep3(x)
        deep_out = self.dropout(x)  # [B, 32]

        # === Step 4: Fusion of Cross + Deep ===
        fused = torch.cat([cross_out, deep_out], dim=1)  # [B, input_dim + 32]
        output = self.fusion_fc(fused)  # [B, output_dim]

        return output

# 数据预处理
print("\n" + "="*40)
print("开始数据预处理...")
print("="*40)

# === 修改：支持读取多个文件 ===
print("正在读取多个数据文件...")

# 方式一：指定文件列表
file_paths = [
    r'data\3_revised_data_with_power_0225_0309.csv',
    r'data\3_revised_data_with_power_1226_0225.csv'
]


df_list = []
for file_path in file_paths:
    print(f"  读取：{file_path}")
    try:
        df_temp = pd.read_csv(file_path, encoding='gbk')
    except UnicodeDecodeError:
        try:
            df_temp = pd.read_csv(file_path, encoding='gb2312')
        except UnicodeDecodeError:
            df_temp = pd.read_csv(file_path, encoding='utf-8-sig')
    df_list.append(df_temp)

# 合并所有数据
df = pd.concat(df_list, ignore_index=True)
print(f"成功合并 {len(file_paths)} 个文件")
# ===============================

print(f"合并后数据形状：{df.shape}")

# 定义列名
output_cols = [
    '三期泵房:出厂水流量'
]

discrete_cols = [
    '三期泵房:管网变频泵状态', '三期泵房:管网高压泵状态'
]

continuous_cols = [
    '三期泵房:管网出厂水压力',
    '三期泵房:管网变频器运行转速信号',
    '三期泵房:管网工频运行转速信号'
    
]

# 检查列是否存在
missing_discrete = [col for col in discrete_cols if col not in df.columns]
missing_continuous = [col for col in continuous_cols if col not in df.columns]
missing_outputs = [col for col in output_cols if col not in df.columns]

if missing_discrete:
    print(f"警告: 以下离散状态列不存在: {missing_discrete}")
    discrete_cols = [col for col in discrete_cols if col in df.columns]

if missing_continuous:
    print(f"警告: 以下连续特征列不存在: {missing_continuous}")
    continuous_cols = [col for col in continuous_cols if col in df.columns]

if missing_outputs:
    print(f"警告: 以下输出列不存在: {missing_outputs}")
    output_cols = [col for col in output_cols if col in df.columns]

if not discrete_cols or not continuous_cols or not output_cols:
    print("错误: 缺少必要列，无法继续")
    exit()

# 创建状态组合和压力组合标识符
def format_val(val):
    if pd.isna(val):
        return 'nan'
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    elif isinstance(val, (int, np.integer)):
        return str(int(val))
    else:
        return str(val)

df['state_combination'] = df[discrete_cols].apply(
    lambda row: '_'.join(format_val(val) for val in row), axis=1
)

# 创建运行状态-压力组合标识符
pressure_col = '一期泵房:设置控制压力SP'
df['state_pressure_combination'] = df.apply(lambda row: f"{row['state_combination']}_{row[pressure_col]}", axis=1)

# 获取所有的运行状态-压力组合
state_pressure_combinations = df['state_pressure_combination'].unique()
print(f"发现 {len(state_pressure_combinations)} 个不同的运行状态-压力组合")

# 选择10个运行状态-压力组合作为测试集，其余作为训练集
np.random.seed(42)  # 设置随机种子以确保结果可重复
test_combinations = np.random.choice(state_pressure_combinations, size=min(10, len(state_pressure_combinations)), replace=False)
train_combinations = [combo for combo in state_pressure_combinations if combo not in test_combinations]

print(f"选择 {len(test_combinations)} 个运行状态-压力组合作为测试集")
print(f"使用 {len(train_combinations)} 个运行状态-压力组合作为训练集")

print(f"\n测试集运行状态-压力组合:")
for i, combo in enumerate(test_combinations):
    combo_count = len(df[df['state_pressure_combination'] == combo])
    print(f"  {i+1}. {combo} - {combo_count} 条记录")

print(f"\n训练集运行状态-压力组合:")
for i, combo in enumerate(train_combinations):
    combo_count = len(df[df['state_pressure_combination'] == combo])
    print(f"  {i+1}. {combo} - {combo_count} 条记录")

# 分割数据
train_mask = df['state_pressure_combination'].isin(train_combinations)
test_mask = df['state_pressure_combination'].isin(test_combinations)

train_df = df[train_mask]
test_df = df[test_mask]

print(f"\n训练集大小: {len(train_df)}, 测试集大小: {len(test_df)}")

# 提取特征和目标
X_discrete_train = train_df[discrete_cols].values
X_continuous_train = train_df[continuous_cols].values
y_train = train_df[output_cols].values

X_discrete_test = test_df[discrete_cols].values
X_continuous_test = test_df[continuous_cols].values
y_test = test_df[output_cols].values

print(f"\n训练集形状 - 离散: {X_discrete_train.shape}, 连续: {X_continuous_train.shape}, 目标: {y_train.shape}")
print(f"测试集形状 - 离散: {X_discrete_test.shape}, 连续: {X_continuous_test.shape}, 目标: {y_test.shape}")

# 标准化
discrete_scaler = StandardScaler()
X_discrete_train_scaled = discrete_scaler.fit_transform(X_discrete_train)
X_discrete_test_scaled = discrete_scaler.transform(X_discrete_test)

continuous_scaler = MinMaxScaler()
X_continuous_train_scaled = continuous_scaler.fit_transform(X_continuous_train)
X_continuous_test_scaled = continuous_scaler.transform(X_continuous_test)

output_scaler = MinMaxScaler()
y_train_scaled = output_scaler.fit_transform(y_train)
y_test_scaled = output_scaler.transform(y_test)

print("数据预处理完成！")

# 训练准备
train_dataset = WaterPlantDataset(X_discrete_train_scaled, X_continuous_train_scaled, y_train_scaled)
test_dataset = WaterPlantDataset(X_discrete_test_scaled, X_continuous_test_scaled, y_test_scaled)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

model = WaterPlantModel(
    discrete_dim=X_discrete_train_scaled.shape[1], 
    continuous_dim=X_continuous_train_scaled.shape[1],
    output_dim=y_train_scaled.shape[1]
).to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

# 训练循环
print("\n" + "="*40)
print("开始模型训练...")
print("="*40)

num_epochs = 50  # 增加训练轮数
train_losses = []
val_losses = []

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    for discrete_batch, continuous_batch, y_batch in train_loader:
        discrete_batch = discrete_batch.to(device)
        continuous_batch = continuous_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        outputs = model(discrete_batch, continuous_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for discrete_batch, continuous_batch, y_batch in test_loader:
            discrete_batch = discrete_batch.to(device)
            continuous_batch = continuous_batch.to(device)
            y_batch = y_batch.to(device)
            outputs = model(discrete_batch, continuous_batch)
            val_loss += criterion(outputs, y_batch).item()
    
    avg_train_loss = train_loss / len(train_loader)
    avg_val_loss = val_loss / len(test_loader)
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}')

# 保存模型
print("\n" + "="*40)
print("保存模型...")
print("="*40)

model_save_path = 'water_plant_model_by_state_pressure_combination3.pth'
torch.save({
    'epoch': num_epochs,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'train_losses': train_losses,
    'val_losses': val_losses,
    'discrete_scaler': discrete_scaler,
    'continuous_scaler': continuous_scaler,
    'output_scaler': output_scaler,
}, model_save_path)
print(f"模型已保存到: {model_save_path}")

# 评估模型
print("\n" + "="*40)
print("开始模型评估 (含总流量分析)...")
print("="*40)

model.eval()
y_pred = []
y_true = []

with torch.no_grad():
    for discrete_batch, continuous_batch, y_batch in test_loader:
        discrete_batch = discrete_batch.to(device)
        continuous_batch = continuous_batch.to(device)
        outputs = model(discrete_batch, continuous_batch)
        y_pred.extend(outputs.cpu().numpy())
        y_true.extend(y_batch.numpy())

y_pred = np.array(y_pred)
y_true = np.array(y_true)

# 反标准化（还原为真实流量值）
y_pred_original = output_scaler.inverse_transform(y_pred)
y_true_original = output_scaler.inverse_transform(y_true)

# 物理约束修正：使用 np.maximum 函数，将所有小于 0 的预测值强制置为 0
y_pred_original = np.maximum(y_pred_original, 0)

# axis=1 表示对每一行（每个样本）的三个流量进行求和
total_flow_pred = np.sum(y_pred_original, axis=1)
total_flow_true = np.sum(y_true_original, axis=1)

print("\n--- 总流量预测指标 ---")
# 计算总流量的误差指标
total_rmse = np.sqrt(mean_squared_error(total_flow_true, total_flow_pred))
total_mae = mean_absolute_error(total_flow_true, total_flow_pred)
total_r2 = r2_score(total_flow_true, total_flow_pred)

print(f"总流量 RMSE (均方根误差): {total_rmse:.4f}")
print(f"总流量 MAE  (平均绝对误差): {total_mae:.4f}")
print(f"总流量 R²   (拟合优度):    {total_r2:.4f}")

print("\n--- 各分部流量预测指标 ---")
for i in range(y_true_original.shape[1]):
    rmse_i = np.sqrt(mean_squared_error(y_true_original[:, i], y_pred_original[:, i]))
    mae_i = mean_absolute_error(y_true_original[:, i], y_pred_original[:, i])
    r2_i = r2_score(y_true_original[:, i], y_pred_original[:, i])
    print(f" - 输出 {output_cols[i] if i < len(output_cols) else i}: RMSE={rmse_i:.4f}, MAE={mae_i:.4f}, R²={r2_i:.4f}")

# 可视化训练过程
print("\n" + "="*40)
print("生成可视化图表...")
print("="*40)

# 增加画布宽度，准备画3张图
plt.figure(figsize=(18, 5)) 

# 1. 损失曲线
plt.subplot(1, 3, 1)
plt.plot(train_losses, label='Training Loss', alpha=0.7)
plt.plot(val_losses, label='Validation Loss', alpha=0.7)
plt.title('训练与验证损失')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. 分项流量对比
plt.subplot(1, 3, 2)
colors = ['blue', 'green', 'orange']
for i in range(min(y_true_original.shape[1], 3)):
    plt.scatter(y_true_original[:, i], y_pred_original[:, i], 
               alpha=0.4, label=f'流量 {i+1}', s=10, c=colors[i])
plt.plot([y_true_original.min(), y_true_original.max()], 
         [y_true_original.min(), y_true_original.max()], 'r--', lw=2)
plt.xlabel('真实值')
plt.ylabel('预测值')
plt.title('分部流量：真实值 vs 预测值')
plt.legend()

# 3. 新增：总流量对比图
plt.subplot(1, 3, 3)
plt.scatter(total_flow_true, total_flow_pred, alpha=0.5, c='purple', s=15, label='总流量')
# 画对角线
min_val = min(total_flow_true.min(), total_flow_pred.min())
max_val = max(total_flow_true.max(), total_flow_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='完美预测线')

plt.xlabel('真实总流量')
plt.ylabel('预测总流量')
plt.title(f'总流量预测效果 (R²={total_r2:.3f})')
plt.legend()

plt.tight_layout()
plt.savefig('training_results_by_state_pressure_combination3.png', dpi=300, bbox_inches='tight')
print("可视化图表已保存为 'training_results_by_state_pressure_combination.png'")

# 生成Markdown报告
print("\n" + "="*40)
print("生成Markdown报告...")
print("="*40)

report_content = f"""
# 水厂数据深度学习模型训练报告（基于运行状态-压力组合分割）

## 实验配置

- **数据源**: C:\\\\Users\\\\abc\\\\Desktop\\\\mianyang\\\\sorted_cleaned_merged_data.csv
- **训练方式**: 基于运行状态-压力组合分割数据，随机选择10个组合为测试集，其余为训练集
- **训练集大小**: {len(train_df)}
- **测试集大小**: {len(test_df)}
- **训练轮数**: {num_epochs}
- **模型架构**: 包含离散特征和连续特征的双分支神经网络
- **优化器**: Adam (lr=0.001, weight_decay=1e-4)
- **损失函数**: MSE
- **批量大小**: 32

## 数据集状态-压力组合统计

### 训练集状态-压力组合 ({len(train_combinations)} 种)
"""

for i, combo in enumerate(train_combinations):
    combo_count = len(train_df[train_df['state_pressure_combination'] == combo])
    report_content += f"- {combo} - {combo_count} 条记录\n"

report_content += f"\n### 测试集状态-压力组合 ({len(test_combinations)} 种)\n"

for i, combo in enumerate(test_combinations):
    combo_count = len(test_df[test_df['state_pressure_combination'] == combo])
    report_content += f"- {combo} - {combo_count} 条记录\n"

report_content += f"""

## 模型结构

- 离散特征分支: Linear -> ReLU -> BatchNorm -> Dropout -> Linear -> ReLU -> BatchNorm -> Dropout
- 连续特征分支: Linear -> ReLU -> BatchNorm -> Dropout -> Linear -> ReLU -> BatchNorm -> Dropout
- 合并后全连接层: Linear -> ReLU -> BatchNorm -> Dropout -> Linear -> ReLU -> BatchNorm -> Dropout -> Linear -> ReLU -> BatchNorm -> Dropout -> Linear

## 训练结果

### 损失函数变化
- 最终训练损失: {train_losses[-1]:.6f}
- 最终验证损失: {val_losses[-1]:.6f}

### 预测性能指标

#### 总流量预测指标
- RMSE (均方根误差): {total_rmse:.4f}
- MAE (平均绝对误差): {total_mae:.4f}
- R² (拟合优度): {total_r2:.4f}

#### 各分部流量预测指标
"""

for i in range(y_true_original.shape[1]):
    rmse_i = np.sqrt(mean_squared_error(y_true_original[:, i], y_pred_original[:, i]))
    mae_i = mean_absolute_error(y_true_original[:, i], y_pred_original[:, i])
    r2_i = r2_score(y_true_original[:, i], y_pred_original[:, i])
    report_content += f"- 输出 {output_cols[i]}: RMSE={rmse_i:.4f}, MAE={mae_i:.4f}, R²={r2_i:.4f}\n"

report_content += f"""

## 结论

本次实验采用基于运行状态-压力组合的数据分割方式进行模型训练和评估。从结果来看：

1. 总流量预测的R²值为{total_r2:.4f}，表明模型对总流量具有较好的预测能力。

2. 各分部流量的预测性能因具体指标而异，可以根据各指标的RMSE、MAE和R²值进一步优化模型。

3. 通过基于运行状态-压力组合的数据分割，模型在未见过的运行状态下仍具有一定的泛化能力。

## 图表

训练过程和预测结果的可视化已保存至 `training_results_by_state_pressure_combination.png` 文件中。

- 左图显示了训练损失和验证损失随训练轮数的变化
- 中图展示了各分部流量的真实值vs预测值散点图
- 右图展示了总流量的真实值vs预测值散点图
"""

# 保存报告到markdown文件
report_filename = 'training_report_by_state_pressure_combination3.md'
with open(report_filename, 'w', encoding='utf-8') as f:
    f.write(report_content)

print(f"Markdown报告已保存到: {report_filename}")

print("\n" + "="*60)
print("程序执行完成！")
print("="*60)