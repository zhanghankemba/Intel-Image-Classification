import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd


# 解决 matplotlib 画图中文乱码问题（针对 Windows/Mac）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS'] # 优先用黑体
plt.rcParams['axes.unicode_minus'] = False

# ================= 1. 加载特征数据 =================
print("正在加载特征数据...")
X = np.load(os.path.join("result", "X_scaled.npy"))
y = np.load(os.path.join("result", "y_labels.npy"), allow_pickle=True)

print(f"数据加载成功！总样本数: {X.shape[0]}, 特征维度: {X.shape[1]}")

# ================= 2. 划分训练集和测试集 =================
# 80% 用于训练，20% 用于测试。
# stratify=y 保证划分后，训练集和测试集里 6 个类别的比例与原始数据一致
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")

# ================= 3. 构建并训练 SVM 模型 =================
print("\n正在训练 SVM 模型...")
# 使用 RBF 核，C=10 是常用的基准参数，class_weight='balanced' 处理可能的样本不平衡
svm_model = SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced')
svm_model.fit(X_train, y_train)
print("模型训练完成！")

# ================= 4. 模型预测与评估 =================
y_pred = svm_model.predict(X_test)

# 计算准确率
acc = accuracy_score(y_test, y_pred)
print(f"\n========== 测试集准确率 (Accuracy): {acc:.4f} ==========\n")

# 打印详细的分类报告 (精确率、召回率、F1分数)
print("分类报告 (Classification Report):")
print(classification_report(y_test, y_pred))

# ================= 5. 绘制混淆矩阵 =================
cm = confusion_matrix(y_test, y_pred, labels=svm_model.classes_)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=svm_model.classes_,
            yticklabels=svm_model.classes_)
plt.xlabel('预测类别 (Predicted)')
plt.ylabel('真实类别 (True)')
plt.title('Intel 场景分类混淆矩阵 (SVM)')
plt.tight_layout()
plt.show()
plt.savefig(os.path.join("result", "confusion_matrix.png"), dpi=300)
