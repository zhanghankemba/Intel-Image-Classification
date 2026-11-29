import os
import cv2
import numpy as np
from skimage import feature
from sklearn.preprocessing import StandardScaler
import time


# ================= 1. 定义特征提取函数 =================

# LBP 特征 (10维)
def get_lbp_feature(gray_img):
    lbp = feature.local_binary_pattern(gray_img, P=8, R=1, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), density=True)
    return hist


# 颜色直方图特征 (32维)
def get_color_feature(bgr_img):
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [32], [0, 180])
    hist = cv2.normalize(hist, hist).flatten()
    return hist


# Gabor 特征 (80维)
def get_gabor_feature(gray_img):
    features = []
    # 8个方向, 5个尺度
    for theta in np.arange(0, np.pi, np.pi / 8):
        for sigma in [1, 2, 3, 4, 5]:
            kernel = cv2.getGaborKernel((15, 15), sigma, theta, 10, 0.5, 0, ktype=cv2.CV_32F)
            filtered = cv2.filter2D(gray_img, cv2.CV_32F, kernel)
            features.extend([filtered.mean(), filtered.std()])
    return np.array(features)


# 融合特征 (总共 122维)
def extract_all_features(img_path):
    bgr_img = cv2.imread(img_path)
    if bgr_img is None:
        return None
    # 统一缩放，防止个别图片尺寸不对 (Intel数据集原本就是150x150)
    bgr_img = cv2.resize(bgr_img, (128, 128), interpolation=cv2.INTER_AREA)
    gray_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    lbp_feat = get_lbp_feature(gray_img)
    color_feat = get_color_feature(bgr_img)
    gabor_feat = get_gabor_feature(gray_img)

    return np.concatenate([lbp_feat, color_feat, gabor_feat])


# ================= 2. 批量读取数据并提取 =================

if __name__ == "__main__":
    data_dir = "My_dataset"  # 确认你的路径是对的
    X = []
    y = []

    print("开始提取特征，请耐心等待...")
    start_time = time.time()

    for category in os.listdir(data_dir):
        cat_path = os.path.join(data_dir, category)
        if not os.path.isdir(cat_path):
            continue

        print(f"正在处理类别: {category}")
        for img_name in os.listdir(cat_path):
            img_path = os.path.join(cat_path, img_name)
            feat = extract_all_features(img_path)
            if feat is not None:
                X.append(feat)
                y.append(category)

    X = np.array(X)
    y = np.array(y)

    print(f"\n特征提取完成！耗时: {time.time() - start_time:.2f} 秒")
    print(f"特征矩阵 X 的形状: {X.shape}")  # 应该是 (900, 122)
    print(f"标签 y 的形状: {y.shape}")

    # 标准化特征并保存，为下一步 SVM 做准备
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 保存为 .npy 文件，这样训练 SVM 时不用重新提取一遍
    np.save(os.path.join("result", "X_scaled.npy"), X_scaled)
    np.save(os.path.join("result", "y_labels.npy"), y)

    print("特征已标准化并保存为 X_scaled.npy 和 y_labels.npy 文件！")