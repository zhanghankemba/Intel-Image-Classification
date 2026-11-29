import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# ================= 1. 加载特征 =================
X = np.load(os.path.join("result", "X_cnn.npy"))
y = np.load(os.path.join("result", "y_cnn_labels.npy"), allow_pickle=True)

print(f"CNN 特征维度: {X.shape}")

# ================= 2. 完全一致的预处理和划分 =================
# 特征标准化（SVM必须的）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 同样的 test_size, random_state, stratify
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ================= 3. 完全一致的 SVM 参数 =================
print("\n训练 SVM (CNN特征)...")
svm_model = SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced')
svm_model.fit(X_train, y_train)

# ================= 4. 评估 =================
y_pred = svm_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n========== CNN特征 + SVM 准确率: {acc:.4f} ==========\n")
print(classification_report(y_test, y_pred))