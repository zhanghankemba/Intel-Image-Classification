# Intel Image Classification: 基于手工特征与深度特征的场景分类对比

## 📖 项目简介
本项目基于 **Intel Image Classification** 数据集（6类自然场景：建筑物、森林、冰川、山脉、海洋、街道），构建了一套完整的图像分类流水线。
实验核心目标是对比 **传统手工特征**（LBP + 颜色直方图 + Gabor）与 **深度预训练特征**（ResNet18）在同一个支持向量机（SVM）分类器下的表现，并进行错分样本分析。

## 📁 目录结构
```text
图像作业/
│
├── dowload_Date/               # 原始数据集文件夹 (需自行从 Kaggle 下载解压，不参与 Git 追踪)
├── My_dataset/                 # 抽样后的数据集 (每类 150 张，共 900 张)
├── result/                     # 存放所有运行生成的图表和特征数据 (.npy, .png)
│
├── step1_sample_data.py        # 步骤1：数据抽样 (每类抽取固定数量图像)
├── step2_extract_features.py   # 步骤2：手工特征提取 (LBP + HSV + Gabor) 并保存
├── step3_train_svm.py          # 步骤3：手工特征 SVM 训练、评估与混淆矩阵绘制
├── step4_show_errors.py        # 步骤4：错分样本提取与可视化
├── step5_cnn_svm.py            # 步骤5：深度特征 (ResNet18) 提取与 SVM 训练
├── step6.py                    # 步骤6：手工特征与深度特征的综合比较
│
├── main.py                     # 🚀 一键运行总控脚本
├── requirements.txt            # 依赖包清单
├── check_images.py             # 辅助脚本：检查图像是否为损坏或灰度图
└── README.md                   # 项目说明文档