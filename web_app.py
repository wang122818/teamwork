#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Web 版智能问答系统
==================
基于 Flask，支持局域网访问和 ngrok 公网暴露。

启动：
  python web_app.py

然后浏览器打开 http://localhost:5000
局域网其他设备用 http://你的IP:5000

公网分享（需要安装 ngrok）：
  ngrok http 5000
"""

import sys, os, re, json, threading, logging, warnings
import io, base64, subprocess, time
from pathlib import Path
from functools import lru_cache
import qrcode
from qrcode.image.pil import PilImage

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

import jieba
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask, request, jsonify, render_template

# ── 抑制警告 ──
logging.getLogger('jieba').setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger('werkzeug').setLevel(logging.WARNING)

# ── 配置 ──
PDF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '新员工入职指引-20260112版.pdf')
TOP_K = 4
CONFIG_FILE = Path.home() / ".qa_app_config.json"
DEEPSEEK_API_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-chat"

app = Flask(__name__)


# ═══════════════════════════════════════════════════════════════
#  搜索引擎（复用 CLI 版核心逻辑）
# ═══════════════════════════════════════════════════════════════

def load_pdf(path):
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        text = re.sub(r'欢迎加入神州信息大家庭！.*?开放共赢\s*\d+\s*/\s*\d*', '', text)
        text = re.sub(r'\d+\s*/\s*\d*', '', text)
        pages.append((i + 1, text.strip()))
    return pages


def split_into_chunks(pages):
    chunks = []
    for page_num, text in pages:
        lines = text.split('\n')
        buf = ""
        for line in lines:
            line = line.strip()
            if not line: continue
            is_num_title = bool(re.match(r'^[\d一二三四五六七八九十]+[、．\.\-\—]\s*\S', line))
            if is_num_title and len(buf) > 50:
                chunks.append((page_num, buf.strip()))
                buf = line
            else:
                buf = buf + " " + line if buf else line
        if buf.strip(): chunks.append((page_num, buf.strip()))
    return chunks


def tokenize(text):
    words = jieba.lcut(text)
    tokens = []
    for w in words:
        w = w.strip().lower()
        if len(w) < 2: continue
        if re.match(r'^[\s\.\,\:\;\?\!\(\)\[\]\{\}\-\+\\/@#\$%\^&\*\"\'=《》【】、，。！？：；""''（）]+$', w): continue
        tokens.append(w)
    chars = list(text.replace(' ', '').replace('\n', '').lower())
    bigrams = [''.join(chars[i:i + 2]) for i in range(len(chars) - 1)]
    bigrams = [b for b in bigrams if len(b) == 2]
    return " ".join(tokens) + " " + " ".join(bigrams)


class QASearch:
    def __init__(self, chunks):
        self.chunks = chunks
        self.texts = [t for _, t in chunks]
        self.tokenized_texts = [tokenize(t) for t in self.texts]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), max_features=8000, token_pattern=r'(?u)\S+',
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.tokenized_texts)
        self.tokenized_words = [set(jieba.lcut(t)) for t in self.texts]

    def _keyword_overlap(self, query, text_idx):
        q_words = set(jieba.lcut(query))
        q_words = {w for w in q_words if len(w.strip()) >= 2}
        d_words = self.tokenized_words[text_idx]
        if not q_words: return 0.0
        return len(q_words & d_words) / len(q_words)

    def search(self, query, top_k=TOP_K):
        if not query.strip(): return []
        q_vec = self.vectorizer.transform([tokenize(query)])
        tfidf_scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        scored = []
        for idx in range(len(self.chunks)):
            tfidf = float(tfidf_scores[idx])
            tfidf_norm = min(tfidf * 3.0, 1.0)
            kw = self._keyword_overlap(query, idx)
            score = tfidf_norm * 0.7 + kw * 0.3
            if score > 0.01:
                scored.append((idx, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        scored = scored[:top_k]
        return [(self.chunks[i][0], self.chunks[i][1], round(s, 3)) for i, s in scored]


# ═══════════════════════════════════════════════════════════════
#  DeepSeek API
# ═══════════════════════════════════════════════════════════════

def load_api_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key and CONFIG_FILE.exists():
        try:
            cfg = json.loads(CONFIG_FILE.read_text(encoding='utf-8'))
            key = cfg.get("deepseek_api_key", "")
        except: pass
    return key


def save_api_key(key):
    cfg = {"deepseek_api_key": key}
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False), encoding='utf-8')


def ask_deepseek(api_key, query, context_chunks):
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_API_URL)

    context_parts = []
    for i, (page_num, text, _) in enumerate(context_chunks, 1):
        trimmed = text[:800]
        if len(text) > 800: trimmed += "…（后略）"
        context_parts.append(f"[{i}]（第{page_num}页）\n{trimmed}")

    context_str = "\n\n".join(context_parts)

    system_prompt = """你是一名专业的入职问答助手，基于《神州信息新员工入职指南》回答新员工的问题。

核心原则：
1. 直接给出答案：把资料中的具体信息（网址、APP名称、联系电话、操作步骤等）直接写出来
2. 严格依据资料：仅使用下方提供的参考资料来回答问题，不要编造信息
3. 如实告知：如果资料中找不到相关信息，请诚实回答「指南中未找到相关信息」
4. 清晰简洁：分点列出关键信息，避免冗长
5. 纯文本输出：禁止使用任何 Markdown 标记符号（包括 ** * # - ` [] () > 等）

参考资料：
{context_str}"""

    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"问题：{query}"},
            ],
            temperature=0.3,
            max_tokens=2048,
            stream=False,
        )
        return response.choices[0].message.content.strip(), True
    except Exception as e:
        return f"API 调用失败：{e}", False


# ═══════════════════════════════════════════════════════════════
#  初始化引擎
# ═══════════════════════════════════════════════════════════════

print("\n  📂 正在加载 PDF…")
pages = load_pdf(PDF_PATH)
print(f"  ✅ {len(pages)} 页")

print("  ✂️  正在切分段落…")
chunks = split_into_chunks(pages)
print(f"  ✅ {len(chunks)} 个段落")

print("  🔧 构建搜索引擎…")
engine = QASearch(chunks)
print(f"  ✅ 搜索引擎就绪（{len(chunks)} 段落，{engine.tfidf_matrix.shape[1]} 维）")

api_key = load_api_key()
if api_key:
    print("  🔥 DeepSeek API 已配置")
else:
    print("  📋 未配置 API Key，仅支持本地检索")
print()


# ═══════════════════════════════════════════════════════════════
#  Flask 路由
# ═══════════════════════════════════════════════════════════════

@app.route('/')
def index():
    """主页面"""
    return render_template('index.html')


@app.route('/api/status')
def api_status():
    """获取服务器状态"""
    return jsonify({
        "status": "ok",
        "has_api_key": bool(api_key),
        "pages": len(pages),
        "chunks": len(chunks),
        "ai_mode": bool(api_key),
    })


@app.route('/api/search', methods=['POST'])
def api_search():
    """纯本地搜索"""
    data = request.get_json()
    query = (data.get('query', '') if data else '').strip()
    if not query:
        return jsonify({"error": "请输入问题"}), 400

    results = engine.search(query)
    items = [
        {"page": p, "text": t, "score": s}
        for p, t, s in results
    ]
    return jsonify({"results": items, "count": len(items)})


@app.route('/api/ask', methods=['POST'])
def api_ask():
    """AI 问答（先检索，再调用 DeepSeek）"""
    data = request.get_json()
    query = (data.get('query', '') if data else '').strip()
    mode = data.get('mode', 'auto') if data else 'auto'

    if not query:
        return jsonify({"error": "请输入问题"}), 400

    # 检索
    results = engine.search(query)
    sources = [
        {"page": p, "text": t[:200], "score": s}
        for p, t, s in results
    ]

    # AI 模式
    if mode == 'ai' or (mode == 'auto' and api_key):
        if not api_key:
            return jsonify({
                "mode": "local",
                "answer": None,
                "sources": sources,
                "error": "未配置 API Key",
            })
        answer, ok = ask_deepseek(api_key, query, results)
        return jsonify({
            "mode": "ai" if ok else "local",
            "answer": answer if ok else None,
            "sources": sources,
            "error": None if ok else answer,
        })

    # 本地模式
    return jsonify({
        "mode": "local",
        "answer": None,
        "sources": sources,
    })


@app.route('/api/key', methods=['GET', 'POST'])
def api_key_route():
    """获取/设置 API Key"""
    global api_key
    if request.method == 'POST':
        data = request.get_json()
        key = (data.get('key', '') if data else '').strip()
        if not key:
            return jsonify({"error": "Key 不能为空"}), 400
        api_key = key
        save_api_key(key)
        return jsonify({"status": "ok", "message": "API Key 已保存"})
    return jsonify({"has_key": bool(api_key)})


# ═══════════════════════════════════════════════════════════════
#  网络工具
# ═══════════════════════════════════════════════════════════════

def get_lan_ips():
    """获取所有局域网 IP 地址（排除虚拟网卡和回环地址）"""
    import socket
    ips = []
    try:
        # 方法1: 通过 hostname 获取默认 IP
        hostname = socket.gethostname()
        default_ip = socket.gethostbyname(hostname)
        if default_ip and not default_ip.startswith('127.'):
            ips.append(default_ip)
    except:
        pass

    try:
        # 方法2: 遍历所有网络接口
        import psutil
        for iface, addrs in psutil.net_if_addrs().items():
            # 排除虚拟网卡
            if any(k in iface.lower() for k in ('vmware', 'virtualbox', 'hyper-v', 'virtual', 'loopback', 'docker', 'bluetooth', 'vmnet')):
                continue
            for addr in addrs:
                if addr.family == socket.AF_INET:  # IPv4
                    ip = addr.address
                    if ip and not ip.startswith('127.') and not ip.startswith('169.254'):
                        if ip not in ips:
                            ips.append(ip)
    except ImportError:
        # 没有 psutil，用之前获取的默认 IP
        pass
    except Exception:
        pass

    # 方法3: 备选 - 解析 hosts 或直接获取
    if not ips:
        try:
            import socket
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            if ip and not ip.startswith('127.'):
                ips.append(ip)
        except:
            pass

    return ips


tunnel_process = None
tunnel_url = None
tunnel_type = None  # 'ngrok' or 'localrun'


def start_tunnel(port=5000):
    """启动公网隧道 — 优先 ngrok，其次 localhost.run（纯 SSH，无需安装）"""
    global tunnel_process, tunnel_url, tunnel_type

    # 先试 ngrok
    url, proc = _try_ngrok(port)
    if url:
        tunnel_process = proc
        tunnel_url = url
        tunnel_type = 'ngrok'
        return url, 'ngrok'

    # ngrok 不行就用 localhost.run（纯 SSH，Windows 自带）
    url, proc = _try_localrun(port)
    if url:
        tunnel_process = proc
        tunnel_url = url
        tunnel_type = 'localrun'
        return url, 'localrun'

    return None, None


def stop_tunnel():
    """停止隧道"""
    global tunnel_process, tunnel_url, tunnel_type
    if tunnel_process:
        try:
            if sys.platform == 'win32':
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(tunnel_process.pid)],
                               capture_output=True, timeout=5)
            else:
                tunnel_process.terminate()
        except:
            tunnel_process.kill()
        tunnel_process = None
    tunnel_url = None
    tunnel_type = None


def _try_ngrok(port):
    """尝试 ngrok 隧道"""
    try:
        subprocess.run(['ngrok', 'version'], capture_output=True, text=True, timeout=5)
    except (FileNotFoundError, Exception):
        return None, None

    try:
        proc = subprocess.Popen(
            ['ngrok', 'http', str(port), '--log=stdout'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0,
        )
        time.sleep(3)
        import urllib.request
        for _ in range(10):
            try:
                resp = urllib.request.urlopen('http://127.0.0.1:4040/api/tunnels', timeout=3)
                data = json.loads(resp.read())
                for tunnel in data.get('tunnels', []):
                    if tunnel.get('public_url', '').startswith('https'):
                        return tunnel['public_url'], proc
            except:
                time.sleep(1)
        proc.kill()
        return None, None
    except:
        return None, None


def _try_localrun(port):
    """尝试 localhost.run（基于 SSH，无需安装任何东西）"""
    import subprocess
    try:
        proc = subprocess.Popen(
            ['ssh', '-o', 'StrictHostKeyChecking=no',
             '-o', 'ServerAliveInterval=30',
             '-R', f'80:localhost:{port}',
             'nokey@localhost.run'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0,
        )

        url = None
        start = time.time()
        while time.time() - start < 15:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            print(f"  [tunnel] {line}")
            if 'loca.lt' in line and 'https://' in line:
                for word in line.split():
                    if word.startswith('https://') and 'loca.lt' in word:
                        url = word.rstrip(',.!;')
                        break
            if url:
                break

        if url:
            return url, proc
        else:
            proc.kill()
            return None, None
    except FileNotFoundError:
        return None, None
    except Exception as e:
        print(f"  [tunnel] localhost.run error: {e}")
        return None, None


# ═══════════════════════════════════════════════════════════════
#  QR 码生成
# ═══════════════════════════════════════════════════════════════

def generate_qr_base64(url):
    """生成 QR 码，返回 base64 编码的 PNG 图片数据"""
    qr = qrcode.QRCode(
        version=4,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=3,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


@app.route('/api/qrcode')
def api_qrcode():
    """返回当前服务器的 QR 码（base64 + 可用地址列表）"""
    qr_mode = request.args.get('mode', 'lan')  # lan | local | tunnel
    global tunnel_url

    if qr_mode == 'local':
        url = "http://localhost:5000"
    elif qr_mode == 'tunnel':
        if tunnel_url:
            url = tunnel_url
        else:
            return jsonify({"error": "公网隧道未启动", "urls": get_lan_ips()}), 400
    else:
        all_ips = get_lan_ips()
        selected_ip = request.args.get('ip', '')
        if selected_ip:
            url = f"http://{selected_ip}:5000"
        else:
            url = f"http://{all_ips[0]}:5000" if all_ips else "http://localhost:5000"

    b64 = generate_qr_base64(url)
    return jsonify({
        "url": url,
        "qr_base64": f"data:image/png;base64,{b64}",
    })


@app.route('/api/ips')
def api_ips():
    """返回所有可用的局域网 IP 地址"""
    ips = get_lan_ips()
    global tunnel_url
    return jsonify({
        "ips": ips,
        "tunnel_url": tunnel_url,
        "tunnel_running": tunnel_url is not None,
        "tunnel_type": tunnel_type,
    })


@app.route('/api/tunnel/start', methods=['POST'])
def api_tunnel_start():
    """启动公网隧道（自动选择 ngrok 或 localhost.run）"""
    global tunnel_process, tunnel_url, tunnel_type
    if tunnel_url:
        return jsonify({"status": "ok", "url": tunnel_url, "type": tunnel_type})

    url, ttype = start_tunnel(5000)
    if url:
        return jsonify({"status": "ok", "url": url, "type": ttype})
    else:
        return jsonify({
            "status": "error",
            "message": "无法建立公网隧道。请安装 ngrok (https://ngrok.com/download) 或检查 SSH 是否可用。"
        })


@app.route('/api/tunnel/stop', methods=['POST'])
def api_tunnel_stop():
    """停止公网隧道"""
    stop_tunnel()
    return jsonify({"status": "ok"})


# ═══════════════════════════════════════════════════════════════
#  启动
# ═══════════════════════════════════════════════════════════════

def print_qr_to_terminal(url):
    """在终端中打印 QR 码（使用 ASCII 块字符）"""
    qr = qrcode.QRCode(version=4, error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=2, border=1)
    qr.add_data(url)
    qr.make(fit=True)
    # 终端打印
    matrix = qr.get_matrix()
    lines = []
    for row in matrix:
        line = ''.join('  ' if cell else '██' for cell in row)
        lines.append(line)
    width = len(lines[0]) if lines else 0
    border_line = '██' * (width // 2 + 1)
    print("  " + border_line)
    for line in lines:
        print("  █" + line + "█")
    print("  " + border_line)
    print(f"  📱 扫码访问：{url}")


if __name__ == '__main__':
    all_ips = get_lan_ips()

    print()
    print("=" * 55)
    print("  🚀 智能问答 Web 服务已启动")
    print()
    print(f"  📍 本地：  http://localhost:5000")
    for ip in all_ips:
        print(f"  📡 局域网：http://{ip}:5000")
    print()
    # 为第一个 IP 打印 QR 码
    if all_ips:
        print_qr_to_terminal(f"http://{all_ips[0]}:5000")
    print()
    print("  💡 其他设备无法访问？")
    print("     1. 右键以管理员运行 firewall_setup.bat")
    print("     2. 确保手机连的 WiFi 和电脑相同")
    print("     3. 打开网页 → 点击「📱 扫码」→ 选择正确 IP")
    print("     4. 或者装 ngrok：https://ngrok.com/download")
    print()
    print("  按 Ctrl+C 停止服务")
    print("=" * 55)
    print()

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
