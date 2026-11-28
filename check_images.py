import os
import random
import cv2
import matplotlib.pyplot as plt

# 你的新数据集路径
data_dir = "My_dataset"

# 收集所有图片的路径和类别
all_images = []
for category in os.listdir(data_dir):
    cat_path = os.path.join(data_dir, category)
    if os.path.isdir(cat_path):
        for img_name in os.listdir(cat_path):
            all_images.append((category, os.path.join(cat_path, img_name)))

# 随机抽 3 张 (固定随机种子保证每次抽到的可能一样，方便调试)
random.seed(42)
sampled_images = random.sample(all_images, 3)

# 设置 matplotlib 画布大小
plt.figure(figsize=(15, 5))

for i, (category, img_path) in enumerate(sampled_images):
    # 1. 读取图片
    img = cv2.imread(img_path)

    # 2. 检查是否损坏
    if img is None:
        print(f"❌ 警告：图片损坏，无法读取 -> {img_path}")
        continue

    # 3. 检查维度（判断是否是灰度图）
    # 彩色图 shape 是 (高, 宽, 3)，灰度图通常是 (高, 宽) 或 (高, 宽, 1)
    if len(img.shape) == 2 or img.shape[2] != 3:
        print(f"⚠️ 警告：混入了非彩色图 -> {img_path}, Shape: {img.shape}")
        # 强制转成彩色，防止后面报错
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        print(f"✅ 正常彩色图 -> 类别: {category}, Shape: {img.shape}")

    # 4. 画图 (注意：OpenCV 默认是 BGR，Matplotlib 默认是 RGB，必须转换)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.subplot(1, 3, i + 1)
    plt.imshow(img_rgb)
    plt.title(f"Class: {category}\nShape: {img.shape}")
    plt.axis('off')

plt.tight_layout()
plt.show()