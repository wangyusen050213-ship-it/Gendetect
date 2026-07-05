"""
数据库模型定义。
这里定义了两张表：
  - User   ：用户表（注册/登录用）
  - Sample ：样本表（用户上传的、用来做真伪鉴定/攒训练集的物品图片）
用的是 SQLite —— 一个「一个文件就是一整个数据库」的轻量数据库，
最适合小白起步，不用单独安装 MySQL/PostgreSQL。
"""
from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(UserMixin, db.Model):
    """用户表：一行 = 一个注册用户。"""
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    # 注意：数据库里绝不存明文密码，只存「哈希」(不可逆加密) 后的字符串
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    # 一个用户可以有很多个样本
    samples = db.relationship("Sample", backref="owner", lazy=True)

    def set_password(self, raw_password: str) -> None:
        """把明文密码转成哈希后存起来。"""
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        """登录时校验密码是否正确。"""
        return check_password_hash(self.password_hash, raw_password)


class Sample(db.Model):
    """
    样本表：一行 = 一件用户提交的物品。
    这就是你的「样本数据库」。当同一类物品的真/假样本攒得足够多，
    就可以导出来喂给机器学习模型，训练出更准的鉴定器。
    """
    id = db.Column(db.Integer, primary_key=True)
    item_type = db.Column(db.String(80))          # 物品类别，如 banknote / sneaker
    label = db.Column(db.String(20))              # 人工标注：real / fake / unknown
    image_path = db.Column(db.String(255))        # 图片保存路径
    note = db.Column(db.String(500))              # 备注
    predicted = db.Column(db.String(20))          # 模型预测结果：real / fake
    confidence = db.Column(db.Float)              # 模型置信度 0~1
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
