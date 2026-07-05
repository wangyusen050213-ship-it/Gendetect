"""
生成「演示用」的真/假图片，放进 data/images/real 和 data/images/fake。

⚠️ 同样只是让你没下 Kaggle 图片数据集前也能把「照片识别」整条流程跑通的假图。
   真正训练请换成 Kaggle 上的真实图片数据集（见 README「第 4 步·图片版」）。
   数据集只要整理成这个文件夹结构即可：
       data/images/real/xxx.jpg
       data/images/fake/yyy.jpg
"""
import os
import numpy as np
from PIL import Image

BASE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.join(BASE, "..", "data", "images")


def _make(kind, n, seed):
    rng = np.random.default_rng(seed)
    out = os.path.join(ROOT, kind)
    os.makedirs(out, exist_ok=True)
    for i in range(n):
        if kind == "real":
            # 真品：偏冷色调、纹理平滑（低噪声）
            base = np.array([60, 120, 210]) + rng.normal(0, 12, 3)
            noise = rng.normal(0, 10, (128, 128, 3))
        else:
            # 假品：偏暖色调、纹理粗糙（高噪声）
            base = np.array([200, 90, 70]) + rng.normal(0, 12, 3)
            noise = rng.normal(0, 45, (128, 128, 3))
        img = np.clip(base + noise, 0, 255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(out, f"{kind}_{i:03d}.png"))
    print(f"已生成 {n} 张 {kind} 演示图 -> {out}")


def main():
    _make("real", 120, seed=1)
    _make("fake", 120, seed=2)


if __name__ == "__main__":
    main()
