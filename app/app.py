"""
Gendetect 主程序（Flask 网站后端）。
运行： python app.py    然后浏览器打开 http://127.0.0.1:5000

包含的功能：
  - 用户注册 / 登录 / 退出           -> 用户数据库(User)
  - 上传物品样本并人工标注 真/假     -> 样本数据库(Sample)
  - 输入特征做真伪鉴定               -> 调用训练好的机器学习模型
"""
import os
from flask import (Flask, render_template, request, redirect,
                   url_for, flash, send_from_directory)
from flask_login import (LoginManager, login_user, logout_user,
                         login_required, current_user)
from werkzeug.utils import secure_filename

from models import db, User, Sample
from ml.predict import predict_sample, model_ready
from ml.predict_image import predict_image, image_model_ready

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "instance"), exist_ok=True)

app = Flask(__name__)
# ⚠️ 上线前请改成随机字符串，并用环境变量传入，别写死在代码里
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-change-me-in-production")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "instance", "gendetect.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024   # 上传图片最大 8MB

db.init_app(app)

login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "请先登录。"


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


# ---------------------- 首页 / 静态营销页 ----------------------
@app.route("/")
def index():
    # 直接把根目录那份精美落地页发给浏览器
    return send_from_directory(os.path.join(BASE_DIR, ".."), "gendetect-en.html")


# ---------------------- 用户注册 ----------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        # 基础校验
        if not email or not username or len(password) < 6:
            flash("邮箱/用户名不能为空，密码至少 6 位。", "error")
            return redirect(url_for("register"))
        if User.query.filter_by(email=email).first():
            flash("该邮箱已注册。", "error")
            return redirect(url_for("register"))
        if User.query.filter_by(username=username).first():
            flash("该用户名已被占用。", "error")
            return redirect(url_for("register"))

        user = User(email=email, username=username)
        user.set_password(password)          # 密码哈希后入库
        db.session.add(user)
        db.session.commit()
        login_user(user)
        flash("注册成功，欢迎！", "ok")
        return redirect(url_for("dashboard"))
    return render_template("register.html")


# ---------------------- 用户登录 ----------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user)
            flash("登录成功。", "ok")
            return redirect(url_for("dashboard"))
        flash("邮箱或密码错误。", "error")
        return redirect(url_for("login"))
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("已退出登录。", "ok")
    return redirect(url_for("index"))


# ---------------------- 控制台（登录后主页）----------------------
@app.route("/dashboard")
@login_required
def dashboard():
    samples = Sample.query.filter_by(user_id=current_user.id)\
        .order_by(Sample.created_at.desc()).all()
    return render_template("dashboard.html", samples=samples,
                           model_ready=model_ready())


# ---------------------- 照片真伪鉴定（上传图片自动识别）----------------------
@app.route("/detect", methods=["GET", "POST"])
@login_required
def detect():
    result = None
    image_url = None
    if request.method == "POST":
        file = request.files.get("image")
        if not file or not file.filename:
            flash("请先选择一张照片。", "error")
            return redirect(url_for("detect"))

        # 保存上传的照片
        fname = secure_filename(f"u{current_user.id}_{file.filename}")
        save_to = os.path.join(UPLOAD_DIR, fname)
        file.save(save_to)
        image_url = url_for("uploaded_file", filename=fname)

        # 调模型做识别
        result = predict_image(save_to)

        # 把这次鉴定连同结果一并存进样本库
        s = Sample(item_type=request.form.get("item_type") or "unknown",
                   label="unknown", image_path=fname, user_id=current_user.id)
        if "label" in result:
            s.predicted = result["label"]
            s.confidence = result["confidence"]
        db.session.add(s)
        db.session.commit()

    return render_template("detect.html", result=result, image_url=image_url,
                           model_ready=image_model_ready())


# ---------------------- 数字特征鉴定（钞票表格数据演示，保留）----------------------
@app.route("/detect-numeric", methods=["GET", "POST"])
@login_required
def detect_numeric():
    result = None
    if request.method == "POST":
        features = {k: request.form.get(k) for k in
                    ["variance", "skewness", "curtosis", "entropy"]}
        result = predict_sample(features)
    return render_template("detect_numeric.html", result=result,
                           model_ready=model_ready())


# ---------------------- 样本库：上传并标注 ----------------------
@app.route("/samples", methods=["GET", "POST"])
@login_required
def samples():
    if request.method == "POST":
        item_type = (request.form.get("item_type") or "banknote").strip()
        label = request.form.get("label") or "unknown"
        note = (request.form.get("note") or "").strip()[:500]
        image_path = None

        file = request.files.get("image")
        if file and file.filename:
            fname = secure_filename(f"u{current_user.id}_{file.filename}")
            save_to = os.path.join(UPLOAD_DIR, fname)
            file.save(save_to)
            image_path = fname

        s = Sample(item_type=item_type, label=label, note=note,
                   image_path=image_path, user_id=current_user.id)
        db.session.add(s)
        db.session.commit()
        flash("样本已保存到样本库。", "ok")
        return redirect(url_for("dashboard"))
    return render_template("samples.html")


@app.route("/uploads/<path:filename>")
@login_required
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


def init_db():
    """第一次运行时自动建表。"""
    with app.app_context():
        db.create_all()


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
