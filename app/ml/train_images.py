"""
训练「照片版」真伪识别模型。
读取 data/images/real 和 data/images/fake 下的所有图片 ->
提取特征 -> 拆训练集/测试集 -> 训练 -> 评估 -> 保存 image_model.pkl。

运行： python ml/train_images.py
"""
import os
import glob
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

from features import extract_features   # 同目录下的 features.py

BASE = os.path.abspath(os.path.dirname(__file__))
IMG_ROOT = os.path.join(BASE, "..", "data", "images")
MODEL_PATH = os.path.join(BASE, "image_model.pkl")
CLASSES = {"real": 0, "fake": 1}          # 文件夹名 -> 标签


def load_dataset():
    X, y = [], []
    for name, label in CLASSES.items():
        folder = os.path.join(IMG_ROOT, name)
        paths = glob.glob(os.path.join(folder, "*"))
        for p in paths:
            try:
                X.append(extract_features(p))
                y.append(label)
            except Exception as e:
                print(f"跳过无法读取的图片 {p}: {e}")
    return np.array(X), np.array(y)


def main():
    X, y = load_dataset()
    if len(X) < 10:
        raise SystemExit(
            "图片太少，无法训练。\n"
            "请先运行：python ml/make_sample_images.py 生成演示图，"
            "或把 Kaggle 图片按 data/images/real、data/images/fake 放好。"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"共 {len(X)} 张图；训练集 {len(X_train)}，测试集 {len(X_test)}")

    clf = RandomForestClassifier(n_estimators=300, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print(f"\n✅ 测试集准确率：{accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, target_names=["real(真)", "fake(假)"]))

    joblib.dump({"model": clf}, MODEL_PATH)
    print(f"照片模型已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
