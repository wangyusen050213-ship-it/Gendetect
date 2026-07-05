# Gendetect —— 防伪鉴别网站（小白上手版）

一个能真正跑起来的最小项目：**用户注册/登录 + 用户数据库 + 样本数据库 + 机器学习真伪鉴定**。
先用「钞票真伪」这个 Kaggle 上最经典、数据最干净的题目把整套流程走通，以后再换别的物品。

---

## 一、项目里都有哪些文件，各干什么？

```
app/
├── app.py                  # 网站主程序：注册/登录/上传/鉴定 全在这
├── models.py               # 数据库表结构：User(用户表) 和 Sample(样本表)
├── requirements.txt        # 需要安装的 Python 库清单
├── ml/                     # 机器学习相关
│   ├── features.py         # 📷 把照片变成一串数字（特征）
│   ├── make_sample_images.py # 生成演示照片（没下 Kaggle 图片前先用它）
│   ├── train_images.py     # ⭐ 照片版训练：读图→提特征→拆训练/测试→训练→存模型
│   ├── predict_image.py    # 照片版预测：网站上传图后调它判断真假
│   ├── make_sample_data.py # 生成演示表格数据
│   ├── train.py            # 表格版训练（钞票 4 个数字特征演示）
│   ├── predict.py          # 表格版预测
│   ├── image_model.pkl     # 照片模型（训练后自动生成）
│   └── model.pkl           # 表格模型（训练后自动生成）
├── data/
│   ├── images/{real,fake}/ # 照片数据集（按真/假分文件夹放）
│   └── banknote.csv        # 表格样本数据（4个特征 + 真/假标签）
├── templates/              # 网页界面（HTML）
│   ├── base.html  register.html  login.html
│   ├── dashboard.html  detect.html  samples.html
├── uploads/                # 用户上传的图片存这里
└── instance/
    └── gendetect.db        # SQLite 数据库文件（运行后自动生成）
```

## 二、几步把它跑起来

```bash
cd app
pip install -r requirements.txt          # 1. 安装依赖

# 2. 照片鉴定（主功能）：生成演示图 + 训练照片模型
python ml/make_sample_images.py
python ml/train_images.py                # 会打印测试集准确率

# 3.（可选）表格数据鉴定演示
python ml/make_sample_data.py
python ml/train.py

python app.py                            # 4. 启动网站
# 5. 浏览器打开 http://127.0.0.1:5000 ，点「注册」→「照片鉴定」上传图片体验
```

> 「照片鉴定」页：选一张图 → 自动提取特征 → 模型判断真/假 → 结果自动存进你的样本库。

---

## 三、几个核心概念（小白必读）

**1. 用户注册 / 登录怎么做的？**
- 注册时：把邮箱、用户名存进「用户表 User」。**密码绝不存明文**，而是用 `werkzeug`
  做成一串不可逆的「哈希」再存（见 `models.py` 的 `set_password`）。这样即使数据库泄露，
  别人也拿不到你的真实密码。
- 登录时：把用户输入的密码同样哈希一遍，和数据库里那串对比，一致就放行。
- 登录状态由 `Flask-Login` 维护，`@login_required` 装饰的页面必须登录才能访问。

**2. 用户数据库 / 样本数据库是什么？**
- 用的是 **SQLite**：一个文件 `instance/gendetect.db` 就是整个数据库，零安装，适合起步。
  以后用户量大了，把 `app.py` 里的 `SQLALCHEMY_DATABASE_URI` 换成 MySQL/PostgreSQL 即可，代码几乎不用改。
- **用户表 User**：谁注册了。
- **样本表 Sample**：用户上传的每一件物品（类别、真/假标注、图片、备注、模型预测结果）。
  这就是你日后训练模型的原料仓库。

**3. 训练集 / 测试集 是啥？怎么操作？（机器学习的关键）**
- 把所有带标签的数据**随机拆成两份**：80% 当**训练集**（给模型学），20% 当**测试集**（藏起来考它）。
  代码就一行 —— `train.py` 里的 `train_test_split(..., test_size=0.2)`。
- 为什么要拆？防止模型「死记硬背」。只有在**没见过的测试集**上也答得准，才说明它真学会了。
- `train.py` 运行后会打印**测试集准确率**，这就是衡量模型好坏的第一指标。
- 训练好的模型被存成 `ml/model.pkl`，网站每次鉴定就加载它来预测。

---

## 四、机器学习样本：Kaggle 上现成能用的数据集

你不用自己从零收集，Kaggle 上有大量现成的真伪数据集。**推荐从「钞票真伪」起步**——
它是这类问题里数据最干净、体量合适、最容易出效果的「入门标准题」：

| 推荐顺序 | 物品 | Kaggle 数据集（搜索关键词） | 说明 |
|---|---|---|---|
| ⭐ 首选 | **钞票真伪** | `Banknote Authentication`（ritesaluja/bank-note-authentication-uci-data）| 1372 行、4 个数字特征，几秒训练出 ~99% 准确率，本项目默认用它 |
| 次选 | **纸币照片** | 搜 `Fake Currency` / `Indian Currency Note` | 图片版，练习「用照片鉴定」 |
| 进阶 | **球鞋/logo** | 搜 `Sneaker` / `Fake Logo Detection` | 图片版，数据更杂，适合有基础后再做 |

**图片版：换成真实照片数据集**
1. 在 Kaggle 搜 `Fake Currency` / `Real vs Fake` / `Fake Logo Detection` 等，下载图片。
2. 把图片按真/假分好，放进两个文件夹：`app/data/images/real/` 和 `app/data/images/fake/`。
3. 重新 `python ml/train_images.py` 即可。文件夹结构对了，其余全自动。

**表格版：换成真实钞票数据集的步骤：**
1. 打开上面第一个数据集，点 **Download** 下载 CSV。
2. 它的列是 `variance, skewness, curtosis, entropy, class`（class：0=真，1=假）。
3. 把它重命名成 `banknote.csv` 放到 `app/data/` 覆盖演示文件。
4. 重新 `python ml/train.py`，真实准确率通常能到 98%~99%。

> 为什么先做「输入 4 个数字」而不是「直接拍照识别」？
> 因为**照片识别（图像深度学习）对小白门槛高、数据也脏**。先用干净的表格数据把
> 「注册→登录→存样本→训练→预测」这条完整链路走通，理解每一环，之后再把 `detect` 页面
> 升级成「上传照片→自动提取特征→判断」会顺理成章得多。

---

## 五、想让照片识别更准（进阶）
现在 `features.py` 用的是轻量视觉特征（颜色/纹理），装好即用、适合入门。想更准：
- 把 `features.py` 里的 `extract_features` 换成**预训练 CNN 提特征**（如 torchvision 的
  MobileNet/ResNet，去掉最后一层，输出一个几百维的向量）。其余训练/预测/网站代码一行都不用改。
- 需要额外装 `torch torchvision`，第一次会下载预训练权重。

## 六、更多下一步
- 让用户上传并标注的样本攒够后，一键导出重新训练，形成「越用越准」的闭环。
- 上线部署：把 `SECRET_KEY` 改成环境变量、数据库换成 PostgreSQL、用 gunicorn + nginx 跑。
