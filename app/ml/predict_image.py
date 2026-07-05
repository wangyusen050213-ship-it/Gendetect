"""
照片版预测：网站上传一张图 -> 提特征 -> 交给训练好的模型 -> 返回 真/假 + 置信度。
"""
import os
import sys
import joblib

# 保证无论从哪里被调用，都能找到同目录下的 features.py
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from features import extract_features

BASE = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE, "image_model.pkl")

_bundle = None


def _load():
    global _bundle
    if _bundle is None and os.path.exists(MODEL_PATH):
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def image_model_ready() -> bool:
    return _load() is not None


def predict_image(image_path: str) -> dict:
    """返回 例：{"label":"fake","confidence":0.93}"""
    bundle = _load()
    if bundle is None:
        return {"error": "照片模型还没训练，请先运行 python ml/train_images.py"}
    model = bundle["model"]
    try:
        feats = extract_features(image_path).reshape(1, -1)
    except Exception:
        return {"error": "这张图片无法读取，请换一张。"}
    pred = int(model.predict(feats)[0])
    proba = float(max(model.predict_proba(feats)[0]))
    return {"label": "fake" if pred == 1 else "real", "confidence": round(proba, 4)}
