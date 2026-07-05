"""
从一张照片里提取「特征向量」——把图片变成一串数字，机器学习模型才能处理。

这里用的是最轻量、装好就能跑的经典视觉特征（颜色直方图 + 明暗统计 + 边缘/纹理），
不需要下载任何大模型，普通电脑几毫秒就能算完，非常适合小白入门。

👉 想更准？把下面 extract_features 换成「预训练 CNN（如 MobileNet/ResNet）提特征」即可，
   其余代码（训练、预测、网站）一行都不用改。README「进阶」一节有说明。
"""
import numpy as np
from PIL import Image

IMG_SIZE = 128  # 统一把图片缩到 128x128 再提特征


def extract_features(image_path: str) -> np.ndarray:
    """输入图片路径，返回一个固定长度的特征向量(numpy 数组)。"""
    img = Image.open(image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0   # 归一化到 0~1
    feats = []

    # 1) 每个颜色通道的直方图（各 8 个区间，共 24 维）——描述整体配色分布
    for c in range(3):
        hist, _ = np.histogram(arr[:, :, c], bins=8, range=(0, 1))
        feats.extend(hist / (hist.sum() + 1e-9))

    # 2) 每个通道的均值和标准差（共 6 维）——描述明暗与色彩浓淡
    flat = arr.reshape(-1, 3)
    feats.extend(flat.mean(axis=0))
    feats.extend(flat.std(axis=0))

    # 3) 边缘/纹理强度（共 2 维）——真假货往往在做工纹理上有差异
    gray = arr.mean(axis=2)
    feats.append(np.abs(np.diff(gray, axis=1)).mean())  # 横向梯度
    feats.append(np.abs(np.diff(gray, axis=0)).mean())  # 纵向梯度

    return np.asarray(feats, dtype=np.float32)          # 一共 32 维
