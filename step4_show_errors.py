import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# 1. 重新加载你的特征和标签
X = np.load(os.path.join("result", "X_scaled.npy"))
y = np.load(os.path.join("result", "y_labels.npy"), allow_pickle=True)
# 2. 收集所有图片的路径（与提取特征时的顺序保持一致）
data_dir = "My_dataset"
image_paths = []
for category in sorted(os.listdir(data_dir)):  # 注意这里用 sorted 保证顺序与之前一致
    cat_path = os.path.join(data_dir, category)
    if os.path.isdir(cat_path):
        for img_name in sorted(os.listdir(cat_path)):
            image_paths.append(os.path.join(cat_path, img_name))

# 3. 用相同的 random_state 复现数据集划分，获取测试集的索引
_, X_test, _, y_test, _, paths_test = train_test_split(
    X, y, image_paths, test_size=0.2, random_state=42, stratify=y
)

# 4. 重新训练一个 SVM（确保结果一致）
svm = SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced')
# 为了获取训练集，我们再划分一次
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
svm.fit(X_train, y_train)

# 5. 预测
y_pred = svm.predict(X_test)

# 6. 找出错分样本，并按真实类别分组
errors_by_class = {}
for i in range(len(y_test)):
    if y_test[i] != y_pred[i]:
        true_label = y_test[i]
        if true_label not in errors_by_class:
            errors_by_class[true_label] = []
        # 记录：图片路径，真实标签，预测标签
        errors_by_class[true_label].append((paths_test[i], true_label, y_pred[i]))

# 7. 每个类别挑出前 3 张错分图并画出来
classes = svm.classes_
plt.figure(figsize=(15, len(classes) * 3))

plot_idx = 1
for cls in classes:
    if cls in errors_by_class and len(errors_by_class[cls]) > 0:
        # 该类别最多取 3 张
        samples = errors_by_class[cls][:3]
        for j, (img_path, true_lbl, pred_lbl) in enumerate(samples):
            # 读取并转 RGB
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            plt.subplot(len(classes), 3, plot_idx)
            plt.imshow(img)
            plt.title(f"True: {true_lbl}\nPred: {pred_lbl}", color='red', fontsize=10)
            plt.axis('off')
            plot_idx += 1

plt.tight_layout()
plt.savefig(os.path.join("result", "misclassified_samples.png"), dpi=300) # 保存为高清图供报告使用
plt.show()