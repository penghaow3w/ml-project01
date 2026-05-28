# 项目学习指南：荷兰租房价格预测

## 一、项目整体思路

### 我们要解决什么问题？

用户在 Kamernet（荷兰租房网站）上找房时，需要逐个浏览房源才能了解不同城市、不同房型的租金水平。我们想做一个工具：**用户只需输入部分已知信息（城市、面积、房型等），就能预测出合理的月租金**。

### 核心思路拆解

```
用户输入 ──→ 机器学习模型 ──→ 预测租金
(城市,面积,房型...)      (神经网络)       (€/月)

模型的训练数据从哪里来？──→ 从 Kamernet 爬取真实房源数据
```

整个项目分 4 个阶段：

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  ① 数据采集   │ →  │  ② 数据预处理  │ →  │  ③ 模型训练   │ →  │  ④ Web 应用   │
│  (爬虫)       │    │  (清洗/编码)   │    │  (PyTorch)   │    │  (Flask)      │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

### 为什么选神经网络？

- 房价/租金受多种因素影响，且它们之间不是简单的线性关系
- 例如：阿姆斯特丹 30m² 的房间可能 €1200，但在格罗宁根同样条件只要 €600
- 城市 × 面积 × 房型 × 设施 之间存在复杂的交互效应
- 神经网络可以自动学习这些非线性关系

---

## 二、项目流程详解

### 阶段 1: 数据采集 (Web Scraper)

**文件**: `src/scraper/kamernet_scraper.py`

爬虫做了两件事：

1. **爬取列表页** - 用 `requests + BeautifulSoup` 快速获取每个城市的房源链接列表
2. **爬取详情页** - 用 `Selenium` 模拟浏览器访问每个房源，提取详细信息

```
列表页 (快速)                    详情页 (精细)
┌─────────────────┐            ┌─────────────────┐
│ 城市: Amsterdam   │            │ 价格: €875       │
│ 400 个房源        │  逐个访问  │ 面积: 15 m²      │
│ 分 23 页          │ ───────→  │ 房型: Room       │
│ 每页 ~18 个卡片   │            │ 家具: furnished  │
└─────────────────┘            │ 设施: washing...  │
                               │ 房东: private     │
                               │ 室友: 2人         │
                               └─────────────────┘
```

**爬取的特征清单**:
- 基础: 价格(€)、面积(m²)、城市、房型(Room/Studio/Apartment)
- 家具: furnished / unfurnished
- 费用: 是否包水电、押金
- 日期: 可入住日期
- Filter 标签: 设施、理想租客、性别限制、年龄、状态、室友数、室友性别、房东类型

---

### 阶段 2: 数据预处理 (Data Preprocessing)

**文件**: `src/data/preprocessing.py`

这是机器学习中**最重要**的一步。神经网络只能处理数字，而我们有文字（城市名、房型等），所以要做：

#### 2.1 数据清洗
```
原始数据                         清洗后
€1,600          ──→             1600.0
86 m²           ──→             86.0
furnished       ──→             furnished (统一小写)
(缺失)          ──→             0 (默认值)
异常价格 >10000  ──→             删除
```

#### 2.2 特征编码 - 把文字变成数字

**类别型特征** → Label Encoding:
```
Amsterdam  →  0
Rotterdam  →  1
Utrecht    →  2
...
```

**多标签特征** → Multi-Hot Encoding:
```
"facilities" 字段: "parking;balcony;dishwasher"

变成了多个 0/1 列:
  facilities_parking     = 1
  facilities_balcony     = 1
  facilities_dishwasher  = 1
  facilities_garden      = 0
  facilities_elevator    = 0
  ...
```

#### 2.3 数值标准化

面积(5-500m²)和租金(100-5000€)范围差异巨大，需要缩放到同一尺度：

```
StandardScaler: (x - 平均值) / 标准差
→ 所有数值特征变成均值=0、标准差=1 的分布
```

#### 2.4 训练/测试集拆分

```
全部数据 (10000条)
    ├── 训练集 80% (8000条) → 用来训练模型
    └── 测试集 20% (2000条) → 用来评估模型（模型从未见过这些数据）
```

**为什么必须拆分？** 如果模型在见过的数据上考100分，不代表它真的学会了——考试得用没见过的题。

---

### 阶段 3: 模型训练 (Neural Network Training)

**文件**: `src/models/neural_net.py` + `train.py`

#### 网络结构

```
输入层 (100+ 特征) ──→ 城市编码 + 面积 + 房型 + 设施 + ...
    │
    ▼
隐层1: 256 神经元 → BatchNorm → ReLU → Dropout(0.3)
    │
    ▼
隐层2: 128 神经元 → BatchNorm → ReLU → Dropout(0.3)
    │
    ▼
隐层3: 64 神经元  → BatchNorm → ReLU → Dropout(0.3)
    │
    ▼
隐层4: 32 神经元  → BatchNorm → ReLU → Dropout(0.3)
    │
    ▼
输出层: 1 神经元 → 预测租金(€)
```

#### 每个组件的作用

| 组件 | 作用 | 通俗解释 |
|---|---|---|
| **Linear** | 线性变换 | wx + b，计算加权和 |
| **BatchNorm** | 批归一化 | 让每一层的数据分布稳定，训练更快更稳 |
| **ReLU** | 激活函数 | max(0, x)，引入非线性能力 |
| **Dropout(0.3)** | 随机丢弃30%神经元 | 防止过拟合，相当于"考前不让你偷看答案" |
| **MSELoss** | 均方误差损失 | 衡量预测值和真实值差多少 |

#### 训练技巧

```
训练循环:
for epoch in 1..300:
    ① 前向传播: 输入数据 → 网络 → 得到预测
    ② 计算损失: MSELoss(预测, 真实价格)
    ③ 反向传播: 计算梯度
    ④ 更新权重: Adam 优化器调整参数
    ⑤ 验证: 在测试集上评估 MAE/RMSE/MAPE

早停 (Early Stopping):
如果连续 30 轮验证损失没有改善 → 停止训练（防过拟合）

学习率调度 (ReduceLROnPlateau):
如果连续 10 轮验证损失没改善 → 学习率减半（更精细地搜索最优解）
```

#### 评估指标

| 指标 | 公式 | 含义 |
|---|---|---|
| **MAE** | 平均(|预测 - 真实|) | 平均误差多少欧元 |
| **RMSE** | √平均((预测 - 真实)²) | 对大误差更敏感 |
| **MAPE** | 平均(|预测 - 真实| / 真实) × 100% | 误差百分比 |

---

### 阶段 4: Web 应用

**文件**: `src/web/app.py` + `templates/index.html`

#### 技术栈
- **后端**: Flask (Python Web 框架)
- **前端**: HTML + CSS + 原生 JavaScript
- **设计**: 深色主题、渐变配色、响应式布局

#### 两种使用方式

**Web 页面 (`/`)**:
```
浏览器打开 → 看到表单 → 选城市/填面积 → 勾选filter标签 → 点"Predict Rent"
→ 页面显示预测的月租金
```

**API 接口 (`/api/predict`)**:
```
其他程序发送 POST 请求 → 返回 JSON 预测结果
可以被手机 App、其他网站、或任何程序调用
```

#### 部分信息预测

核心设计：用户不需要填所有字段。缺失的特征会被自动填充为默认值（0 或均值），
模型依然能给出合理的预测。当然，信息越完整，预测越准确。

---

## 三、需要学习的知识

###   Python 基础

| 知识点 | 在本项目中的应用 |
|---|---|
| 变量、数据类型、函数 | 所有代码的基础 |
| 面向对象编程 | `HousePriceDataset`, `PricePredictor` 类 |
| 模块导入 `__init__.py` | `from src.scraper import ...` 包结构 |
| 文件读写 `csv`, `json` | 保存爬取数据 |
| 列表推导式、字典操作 | 数据处理 |

**学习资源**:
- 廖雪峰 Python 教程: https://www.liaoxuefeng.com/
- Python 官方教程 (中文): https://docs.python.org/zh-cn/3/tutorial/

---

###   Web 爬虫

| 知识点 | 在本项目中的应用 |
|---|---|
| HTTP 请求 (GET/POST) | `requests` 库发送请求 |
| HTML 解析 (CSS选择器) | `BeautifulSoup` 提取页面内容 |
| 正则表达式 `re` | 从文本中提取价格 `€1,600`、面积 `86 m²` |
| Selenium 自动化浏览器 | 处理 JS 渲染的动态页面 |
| 反爬策略 (User-Agent, 延迟) | 避免被网站封禁 |

**学习资源**:
- BeautifulSoup 官方文档: https://www.crummy.com/software/BeautifulSoup/bs4/doc/
- Selenium Python 教程: https://selenium-python.readthedocs.io/
- 正则表达式 30 分钟入门: https://deerchao.cn/tutorials/regex/regex.htm

---

###   NumPy & Pandas (数据处理核心)

| 知识点 | 在本项目中的应用 |
|---|---|
| Pandas DataFrame 操作 | 读取 CSV、过滤、分组、填充缺失值 |
| `fillna()`, `drop()`, `apply()` | 数据清洗 |
| `pd.get_dummies()` / 手动编码 | 特征工程 |
| NumPy 数组操作 | 数据处理和模型输入 |
| `train_test_split` | 拆分训练/测试集 |

**学习资源**:
- Pandas 10 分钟入门: https://pandas.pydata.org/docs/user_guide/10min.html
- Kaggle Pandas 微课程 (免费): https://www.kaggle.com/learn/pandas

---

###   机器学习基础 ⭐ 核心

| 知识点 | 在本项目中的应用 |
|---|---|
| **监督学习** | 有标签的数据（价格已知） |
| **回归问题** | 预测连续值（价格）而非分类 |
| **特征工程** | 怎么把城市名、房型变成模型能用的数字 |
| **过拟合 vs 欠拟合** | 为什么需要 Dropout + 早停 |
| **训练/验证/测试集划分** | 80/20 拆分，防止数据泄漏 |
| **标准化 (StandardScaler)** | 不同尺度的特征缩放到统一范围 |
| **损失函数 (MSE)** | 衡量预测有多不准 |
| **MAE / RMSE / MAPE** | 多种角度评估模型性能 |
| **交叉验证** | 更可靠的模型评估方法 |

**学习资源**:
- 吴恩达 Machine Learning 课程 (Coursera): https://www.coursera.org/learn/machine-learning
  → 中文版在 Bilibili 有搬运
- 李宏毅 机器学习 2023 (Bilibili): https://www.bilibili.com/video/BV1TD4y137mP
  → 台湾大学，中文授课，讲的非常好
- 《统计学习方法》李航 著 → 偏理论
- 《机器学习实战》→ 偏代码实践

---

###   深度学习 & PyTorch ⭐ 核心

| 知识点 | 在本项目中的应用 |
|---|---|
| **神经网络原理** | 前向传播、反向传播、梯度下降 |
| **激活函数 (ReLU)** | 引入非线性 |
| **Batch Normalization** | 加速训练、稳定收敛 |
| **Dropout 正则化** | 防止过拟合 |
| **PyTorch `nn.Module`** | 定义网络结构 |
| **PyTorch `DataLoader`** | 批量加载数据 |
| **`torch.optim.Adam`** | 自适应学习率优化器 |
| **学习率调度 (Scheduler)** | ReduceLROnPlateau |
| **GPU 训练 (`cuda`)** | 加速训练（本项目 CPU 也可以） |
| **模型保存/加载 (`torch.save`)** | 持久化训练好的模型 |

**学习资源**:
- **PyTorch 官方 60 分钟入门**: https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html
  → 必看！有中文版
- **动手学深度学习 (D2L)**: https://zh.d2l.ai/
  → 李沐著，最好的深度学习入门书，免费，中文，有视频
- **李沐 动手学深度学习 视频 (Bilibili)**: https://space.bilibili.com/1567748478
  → 跟着视频一行行写代码，非常推荐
- 吴恩达 Deep Learning Specialization (Coursera) → 5 门课，系统全面

---

###   Web 开发 (Flask)

| 知识点 | 在本项目中的应用 |
|---|---|
| Flask 路由 (`@app.route`) | 定义 URL → 函数的映射 |
| Jinja2 模板渲染 | 动态生成 HTML 页面 |
| `request.get_json()` | 接收前端发来的数据 |
| `jsonify()` | 返回 JSON 格式的 API 响应 |
| RESTful API 设计 | `/api/predict` POST 接口 |
| HTML 表单 + CSS | 用户界面 |
| JavaScript Fetch API | 前端发送异步请求，不刷新页面 |

**学习资源**:
- Flask 官方快速入门: https://flask.palletsprojects.com/en/stable/quickstart/
- MDN HTML/CSS/JS 教程: https://developer.mozilla.org/zh-CN/

---

## 四、推荐学习路线（按优先级）

```
第一周: Python 基础复习 + NumPy + Pandas 入门
第二周: 机器学习基础 (吴恩达课程前半部分)
第三周: PyTorch 入门 (D2L 前 5 章)
第四周: 深度学习 + 本项目代码阅读理解

并行学习:
- 爬虫部分相对独立，了解 HTTP + BeautifulSoup 即可上手
- Flask Web 开发放在最后，等模型跑通再学
```

### 最核心的三门课（按推荐顺序）

1. **动手学深度学习 (D2L)** - 李沐
   - 链接: https://zh.d2l.ai/
   - 重点看: 第 1-5 章（线性回归 → 多层感知机）

2. **PyTorch 官方 60 分钟教程**
   - 链接: https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html
   - 快速上手 PyTorch 的 API

3. **吴恩达 Machine Learning**
   - 链接: https://www.coursera.org/learn/machine-learning
   - 重点看: Week 1-5（线性回归、逻辑回归、神经网络基础）

---

## 五、项目代码阅读顺序

如果你是第一次接触这类项目，推荐按以下顺序阅读代码：

```
1. src/scraper/config.py          ← 最简单的配置，了解有哪些城市
2. src/data/dataset.py            ← PyTorch Dataset，理解数据如何喂给模型
3. src/models/neural_net.py       ← 神经网络结构，代码很短
4. src/models/train.py            ← 训练流程，理解训练循环
5. src/data/preprocessing.py      ← 数据处理，比较长但逻辑清晰
6. src/scraper/kamernet_scraper.py ← 爬虫逻辑
7. src/models/predict.py          ← 预测类，理解如何加载模型做推理
8. src/web/app.py                 ← Flask，理解 Web 和 API 如何工作
```

---

## 六、常见问题

**Q: 爬虫会不会被网站封？**
A: 我们设置了 1.5 秒的请求间隔 + 随机延迟，模拟人类浏览速度。如果被封，可以加代理 IP。

**Q: 10000 条数据够吗？**
A: 对于租金预测这种问题，如果特征做得好，几千条数据也能拿到不错的效果。更多数据当然更好。

**Q: 没有 GPU 能训练吗？**
A: 可以！这个网络不大（100 个特征、4 层隐层），CPU 训练几百条数据也能在几分钟内完成。

**Q: 预测不准怎么办？**
A: 可以从几个方向优化：
- 增加更多数据（爬更多城市、更多页）
- 调网络结构（更深或更宽）
- 更好的特征工程（邮编、离市中心距离等）
- 尝试更简单的模型对比（XGBoost、随机森林）