# -*- coding: utf-8 -*-
"""抓取 runoob.com 的 LangChain 教程，转为本地 Markdown。

仅用于个人离线学习，请勿二次发布。

用法:
    python scrape_runoob_langchain.py            # 增量抓取（已存在则跳过）
    python scrape_runoob_langchain.py --force    # 全部重抓
"""

import argparse
import pathlib
import re
import sys
import time

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as to_md

BASE = "https://www.runoob.com"
OVERVIEW = f"{BASE}/langchain/"
OUT_DIR = pathlib.Path(r"D:\Codes\My_Agent\docs\langchain")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}

# 正文容器候选，按优先级尝试
CONTENT_SELECTORS = [
    "div.article-body",
    "div#content",
    "#content",
    "div.content",
    "article",
]

# 需要从正文里剔除的噪音
NOISE_SELECTORS = (
    "script, style, noscript, iframe, form, "
    ".ad, .adsbygoogle, .ad-wrapper, .share, .share-box, "
    ".prev-next, .pager, .sidebar, .footer, .comment, .recommend"
)

SLEEP_SECONDS = 1.2
TIMEOUT = 25


def fetch(url: str) -> str:
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            if not r.encoding or r.encoding.lower() == "iso-8859-1":
                r.encoding = r.apparent_encoding or "utf-8"
            return r.text
        except Exception as e:
            if attempt == 2:
                raise
            print(f"    重试 {attempt + 1}/2 ({type(e).__name__}: {e})", flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def clean_title(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r'[\\/:*?"<>|]', "-", text)          # Windows 非法文件名字符
    return text[:80] or "untitled"


def collect_links() -> list[tuple[str, str]]:
    """从总览页收集章节链接，保持侧边栏顺序并去重。"""
    soup = BeautifulSoup(fetch(OVERVIEW), "html.parser")
    links: list[tuple[str, str]] = []
    seen: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href.endswith(".html"):
            continue
        if href.startswith("http"):
            url = href
        elif href.startswith("/"):
            url = BASE + href
        else:
            url = f"{BASE}/langchain/{href.lstrip('./')}"

        if "/langchain/" not in url:
            continue
        if url.rstrip("/") == OVERVIEW.rstrip("/"):
            continue
        if url in seen:
            continue

        seen.add(url)
        links.append((url, a.get_text(strip=True)))

    return links


def extract(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")

    node = None
    for sel in CONTENT_SELECTORS:
        node = soup.select_one(sel)
        if node is not None:
            break
    if node is None:
        node = soup.body or soup

    # 标题优先取正文里的 h1，页面第一个 h1 可能是站点 slogan
    title = ""
    inner_h1 = node.find("h1")
    if inner_h1:
        title = inner_h1.get_text(strip=True)
    if not title:
        page_h1 = soup.find("h1")
        title = page_h1.get_text(strip=True) if page_h1 else ""

    for bad in node.select(NOISE_SELECTORS):
        bad.decompose()

    # 代码块保留语言标记
    for pre in node.find_all("pre"):
        code = pre.find("code")
        lang = ""
        if code and code.get("class"):
            classes = [c for c in code["class"] if c not in ("hljs", "language-")]
            for c in classes:
                if c.startswith("language-"):
                    lang = c[9:]
                    break
        pre["data-lang"] = lang or ""

    body = to_md(str(node), heading_style="ATX", bullets="-")
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    if not title:
        first_line = next((l for l in body.splitlines() if l.startswith("#")), "untitled")
        title = first_line.lstrip("# ").strip()

    return clean_title(title), body


def fix_titles() -> int:
    """离线修正标题：从已下载文件正文的第一个 h1 取真实标题。"""
    fixed = 0
    rows: list[str] = []

    for path in sorted(OUT_DIR.glob("[0-9][0-9][0-9]-*.md")):
        text = path.read_text(encoding="utf-8")
        parts = text.split("\n---\n\n", 1)
        if len(parts) != 2:
            rows.append(f"- [{path.stem}]({path.name})")
            continue

        head, body = parts
        url_match = re.search(r"> 来源: (\S+)", head)
        url = url_match.group(1) if url_match else ""

        m = re.search(r"^# (.+)$", body, re.M)
        if not m:
            rows.append(f"- [{path.stem}]({path.name})")
            continue

        title = m.group(1).strip()
        new_text = f"# {title}\n\n> 来源: {url}\n\n---\n\n{body}"
        if new_text != text:
            path.write_text(new_text, encoding="utf-8")
            fixed += 1

        rows.append(f"- [{title}]({path.name})")

    (OUT_DIR / "00-index.md").write_text(
        "# LangChain 教程目录（runoob.com）\n\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    print(f"标题修正完成: {fixed} 个文件有变化，索引已重建")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="已存在也重新抓取")
    parser.add_argument("--titles-only", action="store_true", help="只离线修正标题和索引")
    args = parser.parse_args()

    if args.titles_only:
        return fix_titles()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"读取目录: {OVERVIEW}")
    links = collect_links()
    print(f"发现 {len(links)} 个章节\n")

    if not links:
        print("没抓到链接，页面结构可能变了。", file=sys.stderr)
        return 1

    index_rows: list[str] = []
    ok = skipped = failed = 0

    for i, (url, _text) in enumerate(links, start=1):
        prefix = f"{i:03d}"
        slug = url.rsplit("/", 1)[-1].removesuffix(".html")
        target = OUT_DIR / f"{prefix}-{slug}.md"

        if target.exists() and not args.force:
            print(f"[{i}/{len(links)}] 跳过（已存在） {target.name}")
            index_rows.append(f"- [{target.stem}]({target.name})")
            skipped += 1
            continue

        print(f"[{i}/{len(links)}] {url}")
        try:
            title, body = extract(fetch(url))
            header = f"# {title}\n\n> 来源: {url}\n\n---\n\n"
            target.write_text(header + body + "\n", encoding="utf-8")
            index_rows.append(f"- [{title}]({target.name})")
            ok += 1
            print(f"    ✓ {target.name}  ({len(body)} 字符)")
        except Exception as e:
            index_rows.append(f"- [抓取失败]({url})")
            failed += 1
            print(f"    ✗ 失败: {type(e).__name__}: {e}")

        time.sleep(SLEEP_SECONDS)

    (OUT_DIR / "00-index.md").write_text(
        "# LangChain 教程目录（runoob.com）\n\n" + "\n".join(index_rows) + "\n",
        encoding="utf-8",
    )

    print(f"\n完成: 成功 {ok} / 跳过 {skipped} / 失败 {failed}")
    print(f"输出目录: {OUT_DIR}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
