import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import numpy as np

# ================= 1. 准备预训练模型 =================
print("加载预训练 ResNet18 模型...")
# 加载在 ImageNet 上预训练的 ResNet18
model = models.resnet18(pretrained=True)
# 关键步骤：去掉最后的全连接层（分类层），只保留特征提取部分
model.fc = torch.nn.Identity()
# 冻结参数（其实使用 eval 模式下提取特征，不冻结也不会更新梯度）
for param in model.parameters():
    param.requires_grad = False
model.eval()

# 自动判断使用 CPU 还是 GPU (如果有的话)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# ================= 2. 数据预处理 =================
# 注意：CNN 必须使用 ImageNet 标准的归一化参数
transform = transforms.Compose([
    transforms.Resize((128, 128)), # 为了和之前的传统特征保持输入尺寸一致
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 使用 ImageFolder 自动读取分类文件夹
dataset = ImageFolder(root="my_dataset", transform=transform)
dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

# ================= 3. 提取特征 =================
print("开始提取 CNN 特征...")
cnn_features = []
cnn_labels = []

with torch.no_grad(): # 不需要计算梯度，节省内存
    for images, labels in dataloader:
        images = images.to(device)
        # 得到 512 维的特征向量
        outputs = model(images)
        # 转成 numpy 并保存
        cnn_features.append(outputs.cpu().numpy())
        cnn_labels.append(labels.numpy())

# 拼接所有 batch 的数据
X_cnn = np.vstack(cnn_features)
y_cnn = np.concatenate(cnn_labels)

# ImageFolder 默认把标签转成了 0, 1, 2...，我们还原成类别名称
class_names = dataset.classes
y_cnn_labels = np.array([class_names[i] for i in y_cnn], dtype=object)

print(f"CNN 特征提取完成！形状: {X_cnn.shape}")

# 保存特征，方便后续直接跑 SVM
np.save(os.path.join("result", "X_cnn.npy"), X_cnn)
np.save(os.path.join("result", "y_cnn_labels.npy"), y_cnn_labels)