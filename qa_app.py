#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能问答系统 v2 — 本地检索 + DeepSeek AI 增强
=================================================
用法：
  1. 设置环境变量 DEEPSEEK_API_KEY（或在首次运行时输入）
  2. python qa_app.py
  3. 输入问题，AI 结合资料给出智能回答

模式：
  🔥 AI 模式  — 检索资料 → DeepSeek 生成回答（默认）
  📋 本地模式 — 仅展示 TF-IDF 检索结果（输入 /local 切换）

数据源：新员工入职指引-20260112版.pdf
"""

import sys
import os
import re
import json
from pathlib import Path

# ── UTF-8 编码（解决 Windows 管道重定向中文乱码） ──
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stdin.encoding != 'utf-8':
    sys.stdin.reconfigure(encoding='utf-8')

import jieba
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ═══════════════════════════════════════════════════════════════
#  配置
# ═══════════════════════════════════════════════════════════════

PDF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '新员工入职指引-20260112版.pdf')
TOP_K = 4                 # 每次检索返回的段落数

# DeepSeek 配置
DEEPSEEK_API_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-chat"          # 也可用 deepseek-reasoner
CONFIG_FILE = Path.home() / ".qa_app_config.json"


def load_api_key():
    """从环境变量或配置文件读取 API Key"""
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key and CONFIG_FILE.exists():
        try:
            cfg = json.loads(CONFIG_FILE.read_text(encoding='utf-8'))
            key = cfg.get("deepseek_api_key", "")
        except Exception:
            pass
    return key


def save_api_key(key):
    """保存 API Key 到配置文件"""
    cfg = {"deepseek_api_key": key}
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False), encoding='utf-8')
    print(f"  🔑 API Key 已保存至 {CONFIG_FILE}")


# ═══════════════════════════════════════════════════════════════
#  一、加载 & 解析 PDF
# ═══════════════════════════════════════════════════════════════

def load_pdf(path):
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        text = re.sub(r'欢迎加入神州信息大家庭！.*?开放共赢\s*\d+\s*/\s*\d*', '', text)
        text = re.sub(r'\d+\s*/\s*\d*', '', text)
        text = text.strip()
        pages.append((i + 1, text))
    return pages


# ═══════════════════════════════════════════════════════════════
#  二、智能分块
# ═══════════════════════════════════════════════════════════════

def split_into_chunks(pages):
    chunks = []
    for page_num, text in pages:
        lines = text.split('\n')
        buf = ""
        for line in lines:
            line = line.strip()
            if not line:
                continue
            is_num_title = bool(
                re.match(r'^[\d一二三四五六七八九十]+[、．\.\-\—]\s*\S', line)
            )
            if is_num_title and len(buf) > 50:
                chunks.append((page_num, buf.strip()))
                buf = line
            else:
                buf = buf + " " + line if buf else line
        if buf.strip():
            chunks.append((page_num, buf.strip()))
    return chunks


# ═══════════════════════════════════════════════════════════════
#  三、分词
# ═══════════════════════════════════════════════════════════════

def tokenize(text):
    words = jieba.lcut(text)
    tokens = []
    for w in words:
        w = w.strip().lower()
        if len(w) < 2:
            continue
        if re.match(r'^[\s\.\,\:\;\?\!\(\)\[\]\{\}\-\+\\/@#\$%\^&\*\"\'=《》【】、，。！？：；""''（）]+$', w):
            continue
        tokens.append(w)
    chars = list(text.replace(' ', '').replace('\n', '').lower())
    bigrams = [''.join(chars[i:i + 2]) for i in range(len(chars) - 1)]
    bigrams = [b for b in bigrams if len(b) == 2]
    return " ".join(tokens) + " " + " ".join(bigrams)


# ═══════════════════════════════════════════════════════════════
#  四、搜索引擎
# ═══════════════════════════════════════════════════════════════

class QASearch:
    """TF-IDF + 关键词混合检索引擎"""

    def __init__(self, chunks):
        self.chunks = chunks
        self.texts = [t for _, t in chunks]

        print("  🔤 分词中...")
        self.tokenized_texts = [tokenize(t) for t in self.texts]

        print("  📐 构建 TF-IDF 索引...")
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), max_features=8000, token_pattern=r'(?u)\S+',
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.tokenized_texts)

        print("  📑 构建关键词索引...")
        self.tokenized_words = [set(jieba.lcut(t)) for t in self.texts]

        print(f"  ✅ 就绪！共 {len(chunks)} 个段落，词典 {self.tfidf_matrix.shape[1]} 维\n")

    def _keyword_overlap(self, query, text_idx):
        q_words = set(jieba.lcut(query))
        q_words = {w for w in q_words if len(w.strip()) >= 2}
        d_words = self.tokenized_words[text_idx]
        if not q_words:
            return 0.0
        return len(q_words & d_words) / len(q_words)

    def search(self, query, top_k=TOP_K):
        if not query.strip():
            return []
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
#  五、DeepSeek AI 回答
# ═══════════════════════════════════════════════════════════════

def ask_deepseek(api_key, query, context_chunks):
    """
    调用 DeepSeek API，基于检索到的资料生成智能回答。
    返回 (回答文本, 是否成功)
    """
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url=DEEPSEEK_API_URL,
    )

    # ── 构建上下文 ──
    context_parts = []
    for i, (page_num, text, _) in enumerate(context_chunks, 1):
        # 截取关键内容（太长会超出 token 限制）
        trimmed = text[:800]
        if len(text) > 800:
            trimmed += "…（后略）"
        context_parts.append(f"[参考资料 {i}]（第{page_num}页）\n{trimmed}")

    context_str = "\n\n".join(context_parts)

    system_prompt = """你是一名专业的入职问答助手，基于《神州信息新员工入职指南》回答新员工的问题。

## 核心原则
1. 直接给出答案：把资料中的具体信息（网址、APP名称、联系电话、操作步骤等）直接写出来，不要引导用户去查资料
2. 严格依据资料：仅使用下方提供的参考资料来回答问题，不要编造信息
3. 如实告知：如果资料中找不到相关信息，请诚实回答「指南中未找到相关信息」
4. 清晰简洁：用中文回答，分点列出关键信息，避免冗长
5. 纯文本输出：禁止使用任何 Markdown 标记符号，包括 ** * # - ` [] () > 等，不要用星号加粗，仅用纯文本和换行

## 错误示例（禁止这样回答）
- "请参考指南中的财务相关章节" 应直接给出具体系统名称和提交路径
- "具体系统名称和入口请参考指南" 应直接说明在什么APP的什么位置
- "根据参考资料 1" 不要标注来源编号，直接把信息说出来
- "**打卡工具**" 或 "*注意事项*" 不要用任何 Markdown 格式标记

## 正确示例
- 报销卡信息采集路径：内网-财务-报销系统-一卡通账号变更
- 企业微信无法登录时，请联系信息化管理部邢伟松：15801231466
- 打卡方式：
  手机端：神州E家、企业微信、纷享销客
  闸机：工卡刷卡

## 参考资料
{context_str}"""

    user_prompt = f"问题：{query}"

    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=2048,
            stream=False,
        )
        answer = response.choices[0].message.content.strip()
        return answer, True

    except Exception as e:
        return f"❌ API 调用失败：{e}", False


# ═══════════════════════════════════════════════════════════════
#  六、交互界面
# ═══════════════════════════════════════════════════════════════

def print_ai_answer(answer, sources, query):
    """展示 AI 回答 + 资料来源"""
    print(f"\n  🤖 AI 回答 ———{'—' * 30}")
    print()
    # 逐段展示（避免一行太长）
    for para in answer.split('\n'):
        print(f"     {para}")
    print()
    print(f"  {'—' * 40}")
    print("  📚 参考资料：")
    for i, (page_num, text, score) in enumerate(sources, 1):
        snip = text[:80].replace('\n', ' ')
        print(f"     [{i}] 第{page_num}页（相关度 {score*100:.0f}%）| {snip}…")
    print()


def print_local_results(results):
    """展示纯本地检索结果"""
    if not results:
        print("\n  ❌ 未找到匹配结果")
        print("  💡 试试换用关键词：考勤 | ITCODE | VPN | 企业微信 | HRBP | 报销\n")
        return

    print(f"\n  📋 本地检索结果（共 {len(results)} 条）：\n")
    for i, (page_num, text, score) in enumerate(results, 1):
        bar = "▓" * max(1, int(score * 18)) + "░" * (18 - max(1, int(score * 18)))
        print(f"  [{i}] 📄 第{page_num}页  相关度 {score*100:3.0f}% {bar}")
        print(f"  {'─' * 50}")
        display = text[:500]
        if len(text) > 500:
            display += "…（余下内容已省略）"
        print(f"     {display}")
        print()


HEADER = """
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
"""


# ═══════════════════════════════════════════════════════════════
#  七、入口
# ═══════════════════════════════════════════════════════════════

def main():
    # 抑制警告
    import logging
    logging.getLogger('jieba').setLevel(logging.ERROR)
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    # ── 初始化 ──
    print("\n  📂 正在加载 PDF…")
    pages = load_pdf(PDF_PATH)
    print(f"  ✅ {len(pages)} 页")

    print("  ✂️  正在切分段落…")
    chunks = split_into_chunks(pages)
    print(f"  ✅ {len(chunks)} 个段落")

    engine = QASearch(chunks)

    # ── API Key ──
    api_key = load_api_key()
    ai_mode = bool(api_key)

    if ai_mode:
        print("  🔥 AI 模式已就绪（DeepSeek API）")
    else:
        print("  📋 本地模式（未设置 API Key，使用纯本地检索）")
        print("  💡 输入 /key 设置 DeepSeek API Key 开启 AI 模式")

    print(HEADER)

    # ── 问答循环 ──
    while True:
        try:
            raw = input("\n  ❓ 请输入 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n  👋 再见！\n")
            break

        if not raw:
            continue

        # ── 命令处理 ──
        if raw.lower() in ("exit", "quit", "q", "退出"):
            print("  👋 再见！\n")
            break

        if raw.lower() == "/local":
            ai_mode = False
            print("  📋 已切换至本地模式（仅展示检索结果）")
            continue

        if raw.lower() == "/ai":
            if not api_key:
                print("  ❌ 请先设置 API Key：输入 /key <你的 DeepSeek API Key>")
            else:
                ai_mode = True
                print("  🔥 已切换至 AI 模式（检索 + DeepSeek 回答）")
            continue

        if raw.lower().startswith("/key"):
            parts = raw.split(maxsplit=1)
            if len(parts) < 2:
                print("  ❌ 用法：/key <你的 DeepSeek API Key>")
                continue
            api_key = parts[1].strip()
            save_api_key(api_key)
            ai_mode = True
            print("  ✅ API Key 已设置，已切换至 AI 模式")
            continue

        if raw.lower() == "/model":
            if ai_mode and api_key:
                print(f"  🤖 当前模型：{DEEPSEEK_MODEL}")
                print(f"  🔗 API 地址：{DEEPSEEK_API_URL}")
            else:
                print("  📋 当前为本地模式")
            continue

        # ── 搜索 ──
        results = engine.search(raw)

        # ── AI 模式 ──
        if ai_mode and api_key and results:
            print(f"\n  🔍 已检索到 {len(results)} 条相关资料，正在请求 DeepSeek…")
            answer, ok = ask_deepseek(api_key, raw, results)
            if ok:
                print_ai_answer(answer, results, raw)
                continue
            else:
                # API 失败，降级到本地结果
                print(f"  ⚠️  API 失败，显示本地检索结果：{answer}")

        # ── 本地模式 ──
        print_local_results(results)


if __name__ == "__main__":
    main()
