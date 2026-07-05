"""
生成一份「演示用」的钞票真伪数据集 data/banknote.csv。

⚠️ 这只是让你在还没下载 Kaggle 数据前也能马上把整套流程跑通的假数据。
   真正训练请替换成 Kaggle 上的真实数据集（见 README「第 4 步」）。

真实数据集：Banknote Authentication（钞票真伪）
  https://www.kaggle.com/datasets/ritesaluja/bank-note-authentication-uci-data
  它有 4 个特征列 + 1 个标签列，正好和这里的格式一致，下载后直接替换即可。
"""
import os
import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.dirname(__file__))
OUT = os.path.join(BASE, "..", "data", "banknote.csv")

def main(n=1200, seed=42):
    rng = np.random.default_rng(seed)
    half = n // 2
    # 真钞（label=0）：4 个特征围绕一组均值分布
    real = rng.normal(loc=[2.5, 5.0, 1.0, -1.0], scale=[2.0, 4.0, 3.0, 2.0], size=(half, 4))
    # 假钞（label=1）：特征分布明显不同，模型才学得会区分
    fake = rng.normal(loc=[-1.5, -3.0, 4.0, -0.2], scale=[2.2, 4.5, 4.0, 2.0], size=(half, 4))
    X = np.vstack([real, fake])
    y = np.array([0] * half + [1] * half)
    df = pd.DataFrame(X, columns=["variance", "skewness", "curtosis", "entropy"])
    df["label"] = y
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)  # 打乱
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"已生成演示数据 {OUT}，共 {len(df)} 行（真钞 {half} / 假钞 {half}）")

if __name__ == "__main__":
    main()
