# 基于 DGraphFin 数据集的简单诈骗检测模型
# 使用 PyTorch Geometric 构建一个 GCN 二分类基线

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
import matplotlib.pyplot as plt
import os

# 1. 读取数据
np_data = np.load('dgraphfin.npz', allow_pickle=True)

x = torch.tensor(np_data['x'], dtype=torch.float)
y = torch.tensor(np_data['y'], dtype=torch.long)
edge_index = torch.tensor(np_data['edge_index'], dtype=torch.long)
# 修正 edge_index 形状为 [2, num_edges]
if edge_index.dim() == 2 and edge_index.size(0) != 2:
    edge_index = edge_index.t().contiguous()

# 原始 mask 长度与节点数不一致（DGraphFin 的常见情况）
# 仅前 len(mask) 个节点有监督标签
raw_train_mask = torch.tensor(np_data['train_mask'], dtype=torch.bool)
raw_test_mask = torch.tensor(np_data['test_mask'], dtype=torch.bool)

num_nodes = x.size(0)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask = torch.zeros(num_nodes, dtype=torch.bool)

train_mask[: raw_train_mask.size(0)] = raw_train_mask
test_mask[: raw_test_mask.size(0)] = raw_test_mask

# 2. 构建 PyG Data 对象
data = Data(x=x, edge_index=edge_index, y=y)
data.train_mask = train_mask
data.test_mask = test_mask


# 3. 定义模型
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, num_classes)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x


# 4. 初始化
model = GCN(in_channels=x.size(1), hidden_channels=64, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = torch.nn.CrossEntropyLoss()

# 添加列表来记录训练过程中的损失和准确率
train_losses = []
test_accuracies = []
epochs_list = []


# 5. 训练函数
def train():
    model.train()
    optimizer.zero_grad()
    out = model(data)
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


# 6. 测试函数
def test():
    model.eval()
    out = model(data)
    pred = out.argmax(dim=1)
    correct = pred[data.test_mask] == data.y[data.test_mask]
    acc = int(correct.sum()) / int(data.test_mask.sum())
    return acc


# 7. 可视化函数
def plot_training_curves(train_losses, test_accuracies, epochs_list):
    """绘制训练损失和测试准确率曲线"""
    plt.figure(figsize=(15, 5))

    # 绘制训练损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs_list, train_losses, 'b-', linewidth=2, label='Training Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training Loss Curve', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 绘制测试准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs_list, test_accuracies, 'r-', linewidth=2, label='Test Accuracy')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Test Accuracy Curve', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 调整布局
    plt.tight_layout()

    # 保存图片
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')

    # 显示图片
    plt.show()

    # 额外绘制一个组合图
    plt.figure(figsize=(10, 6))

    # 双y轴图
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:blue'
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', color=color, fontsize=12)
    ax1.plot(epochs_list, train_losses, color=color, linewidth=2, label='Training Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Accuracy', color=color, fontsize=12)
    ax2.plot(epochs_list, test_accuracies, color=color, linewidth=2, label='Test Accuracy')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Training Loss and Test Accuracy', fontsize=14, fontweight='bold')
    fig.tight_layout()

    # 保存组合图
    plt.savefig('combined_training_curves.png', dpi=300, bbox_inches='tight')

    plt.show()


# 8. 主训练循环
print("开始训练模型...")
for epoch in range(1, 101):
    loss = train()
    train_losses.append(loss)

    # 每10个epoch测试一次
    if epoch % 10 == 0:
        acc = test()
        test_accuracies.append(acc)
        epochs_list.append(epoch)
        print(f"Epoch {epoch:03d}, Loss: {loss:.4f}, Test Acc: {acc:.4f}")
    else:
        # 对于非测试epoch，我们使用最近一次的测试准确率或0
        if test_accuracies:
            test_accuracies.append(test_accuracies[-1])
        else:
            test_accuracies.append(0.0)
        epochs_list.append(epoch)

print("\n训练完成！")

# 9. 绘制训练曲线
plot_training_curves(train_losses, test_accuracies, epochs_list)

# 10. 最终测试
final_acc = test()
print(f"\n最终测试准确率: {final_acc:.4f}")

# 11. 统计信息输出
print(f"\n模型统计信息:")
print(f"- 总节点数: {num_nodes}")
print(f"- 训练节点数: {int(train_mask.sum())}")
print(f"- 测试节点数: {int(test_mask.sum())}")
print(f"- 特征维度: {x.size(1)}")
print(f"- 最终训练损失: {train_losses[-1]:.4f}")
print(f"- 最终测试准确率: {final_acc:.4f}")
