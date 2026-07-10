# 🧠 智能问答系统 — 神州信息新员工入职指引

基于 **TF-IDF + DeepSeek AI** 的智能问答系统，帮助新员工快速查阅《神州信息新员工入职指南》PDF 中的信息。

- 🔍 **本地检索模式** — TF-IDF + 关键词混合检索，无需网络
- 🤖 **AI 增强模式** — 检索相关资料后，调用 DeepSeek API 生成智能回答
- 🌐 **Web 服务** — 支持局域网共享、手机扫码、公网隧道（ngrok / SSH）
- 💻 **命令行交互** — 终端模式，适合 SSH 或纯文本环境

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> **国内推荐使用清华镜像加速**：
> ```bash
> pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
> ```

### 2. 准备数据

将《神州信息新员工入职指南》PDF 文件放入项目根目录，命名为：

```
新员工入职指引-20260112版.pdf
```

> 如需使用其他文件名，可直接修改 `qa_app.py` 和 `web_app.py` 中的 `PDF_PATH` 变量。

### 3. 运行

#### Web 版（推荐）

```bash
python web_app.py
```

浏览器打开 http://localhost:5000

#### 命令行版

```bash
python qa_app.py
```

> 首次使用时，输入 `/key <你的 DeepSeek API Key>` 开启 AI 模式。

---

## Web 版功能详解

### 局域网共享

启动后会自动检测局域网 IP 地址，同一 WiFi 下的设备可直接访问。

如果其他设备无法连接，请以**管理员身份**运行：

```bash
firewall_setup.bat
```

### 手机扫码

点击网页右上角的 **📱 扫码** 按钮，可生成三种模式的二维码：

| 模式 | 说明 |
|------|------|
| 📡 局域网 | 同一 WiFi 下扫码访问（推荐） |
| 💻 本机 | 仅当前设备可访问 |
| 🌐 公网 | 生成外网可访问的临时地址 |

### 公网分享

点击 **🌐 公网** 按钮自动尝试以下两种隧道：

1. **ngrok**（优先）— 需提前安装：[https://ngrok.com/download](https://ngrok.com/download)
2. **localhost.run**（备选）— 纯 SSH，无需安装任何东西

> **Windows 用户注意**：OpenSSH 客户端默认未安装，请先在「设置 → 应用 → 可选功能」中添加「OpenSSH 客户端」，或运行：
> ```powershell
> Add-WindowsCapability -Online -Name OpenSSH.Client~~~~0.0.1.0
> ```

### AI 模式配置

1. 访问 [platform.deepseek.com](https://platform.deepseek.com) 注册并获取 API Key
2. 在网页右上角 **⚙️ 设置** 中输入 API Key 并保存
3. 切换至 **🔥 AI 回答** 模式即可使用

API Key 加密保存在 `~/.qa_app_config.json` 中，也可通过环境变量 `DEEPSEEK_API_KEY` 设置。

---

## 命令行版使用

```
╔══════════════════════════════════════════════════════════╗
║      🧠 智能问答 · 神州信息新员工入职指南（AI增强版）    ║
║                                                         ║
║   🔥 AI 模式  → 检索资料 + DeepSeek 智能回答            ║
║   📋 本地模式 → 仅展示 TF-IDF 检索结果                   ║
║                                                         ║
║   /local  — 切换到本地模式   /ai    — 切换到 AI 模式    ║
║   /key    — 设置 API Key      /model — 查看当前模型     ║
║   exit / quit / q — 退出                                ║
╚══════════════════════════════════════════════════════════╝
```

### 命令清单

| 命令 | 说明 |
|------|------|
| `/local` | 切换至本地检索模式 |
| `/ai` | 切换至 AI 增强模式 |
| `/key <your_key>` | 设置 DeepSeek API Key |
| `/model` | 查看当前使用的模型 |
| `exit` / `quit` / `q` | 退出程序 |

---

## 项目结构

```
├── web_app.py              # Web 服务入口（Flask）
├── qa_app.py               # 命令行交互入口
├── templates/
│   └── index.html          # Web 前端页面
├── requirements.txt        # Python 依赖列表
├── .gitignore              # Git 忽略规则
├── firewall_setup.bat      # Windows 防火墙放行脚本
├── start_with_tunnel.bat   # 快捷启动脚本（含公网隧道）
├── 新员工入职指引-20260112版.pdf  # 数据源（请自行放入）
└── README.md               # 本说明文件
```

## 依赖清单

| 依赖 | 用途 |
|------|------|
| flask | Web 框架 |
| jieba | 中文分词 |
| pypdf | PDF 文本提取 |
| scikit-learn | TF-IDF 向量化 + 余弦相似度 |
| qrcode | 二维码生成 |
| Pillow | 图片处理（二维码渲染） |
| openai | DeepSeek / OpenAI API 调用 |
| psutil | 网络接口检测（获取局域网 IP） |

---

## 技术原理

1. **PDF 解析**：使用 `pypdf` 提取 PDF 文本内容
2. **智能分块**：根据章节标题自动切分为语义段落
3. **混合检索**：TF-IDF 余弦相似度（权重 0.7）+ 关键词重叠率（权重 0.3）
4. **AI 增强**：将检索到的相关段落作为上下文，通过 DeepSeek API 生成精准回答
5. **特征工程**：中文分词 + 字符二元组（bigram）+ n-gram 向量化

---

## License

MIT
