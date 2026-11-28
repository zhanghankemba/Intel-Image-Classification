import os
import random
import shutil

# 设定你的原始数据路径和新数据路径
original_dir = r"G:\workbuddy\project\图像作业\Date\seg_train\seg_train"  # 解压后的原始路径
new_dir = "My_dataset"  # 你自己建立的新文件夹
samples_per_class = 150  # 每类抽 150 张

if not os.path.exists(new_dir):
    os.makedirs(new_dir)

# 遍历每个类别文件夹
for category in os.listdir(original_dir):
    cat_path = os.path.join(original_dir, category)
    if not os.path.isdir(cat_path):
        continue

    # 获取所有图片文件
    images = [f for f in os.listdir(cat_path) if f.endswith(('.jpg', '.png'))]

    # 随机抽样
    random.seed(42)  # 固定随机种子
    sampled_images = random.sample(images, min(samples_per_class, len(images)))

    # 创建新目录并复制
    new_cat_path = os.path.join(new_dir, category)
    if not os.path.exists(new_cat_path):
        os.makedirs(new_cat_path)

    for img in sampled_images:
        shutil.copy(os.path.join(cat_path, img), os.path.join(new_cat_path, img))
    print(f"{category}: 抽取了 {len(sampled_images)} 张")