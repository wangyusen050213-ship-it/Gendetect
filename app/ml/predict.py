"""
预测：网站调用这里，把用户输入的特征交给训练好的模型，返回 真/假 + 置信度。
"""
import os
import joblib
import pandas as pd

BASE = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE, "model.pkl")

_bundle = None


def _load():
    """懒加载模型，只在第一次预测时读一次文件。"""
    global _bundle
    if _bundle is None and os.path.exists(MODEL_PATH):
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def model_ready() -> bool:
    return _load() is not None


def predict_sample(features: dict) -> dict:
    """
    features 例：{"variance":2.1,"skewness":4.3,"curtosis":0.9,"entropy":-1.2}
    返回 例：{"label":"real","confidence":0.98}
    """
    bundle = _load()
    if bundle is None:
        return {"error": "模型还没训练，请先运行 python ml/train.py"}
    model, cols = bundle["model"], bundle["features"]
    try:
        # 用 DataFrame 并带上列名，和训练时保持一致（避免 sklearn 警告）
        X = pd.DataFrame([[float(features[c]) for c in cols]], columns=cols)
    except (KeyError, ValueError, TypeError):
        return {"error": "输入的特征不完整或不是数字"}
    pred = int(model.predict(X)[0])
    proba = float(max(model.predict_proba(X)[0]))
    return {"label": "fake" if pred == 1 else "real", "confidence": round(proba, 4)}
