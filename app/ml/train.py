"""
训练脚本：读取样本 CSV -> 拆成「训练集 / 测试集」-> 训练模型 -> 评估 -> 保存模型。

运行： python ml/train.py

这一步就是机器学习的核心。对小白，你只需要理解三件事：
  1) 训练集(train)：给模型看的「课本+答案」，模型从中学规律。
  2) 测试集(test) ：藏起来的「考卷」，用来检验模型有没有真学会（防止死记硬背）。
  3) 准确率(accuracy)：模型在没见过的测试集上答对的比例，越高越好。
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

BASE = os.path.abspath(os.path.dirname(__file__))
DATA = os.path.join(BASE, "..", "data", "banknote.csv")
MODEL_PATH = os.path.join(BASE, "model.pkl")
FEATURES = ["variance", "skewness", "curtosis", "entropy"]


def main():
    if not os.path.exists(DATA):
        raise SystemExit(
            f"找不到数据文件 {DATA}\n"
            f"请先运行：python ml/make_sample_data.py 生成演示数据，"
            f"或把 Kaggle 下载的 CSV 放到 data/banknote.csv"
        )

    df = pd.read_csv(DATA)
    # 兼容：有些数据集最后一列叫 class，这里统一改名成 label
    if "label" not in df.columns and "class" in df.columns:
        df = df.rename(columns={"class": "label"})

    X = df[FEATURES]
    y = df["label"]

    # ⭐ 这一行就是「拆分训练集 / 测试集」：80% 训练，20% 测试
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"训练集 {len(X_train)} 条，测试集 {len(X_test)} 条")

    # 用随机森林（对小白最省心、效果又好的经典模型）
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)                # 学习

    preds = clf.predict(X_test)             # 在「没见过」的测试集上考试
    acc = accuracy_score(y_test, preds)
    print(f"\n✅ 测试集准确率：{acc:.4f}")
    print(classification_report(y_test, preds, target_names=["real(真)", "fake(假)"]))

    joblib.dump({"model": clf, "features": FEATURES}, MODEL_PATH)
    print(f"模型已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
