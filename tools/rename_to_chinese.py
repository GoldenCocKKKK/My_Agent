# -*- coding: utf-8 -*-
"""把教程文件名改成中文标题（保留数字序号以便排序），并重建索引。

用法: python tools/rename_to_chinese.py
"""

import pathlib
import re

OUT_DIR = pathlib.Path(r"D:\Codes\My_Agent\docs\langchain")


def clean_title(title: str) -> str:
    """清理 Markdown 转义符与 Windows 非法字符。"""
    title = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|])", r"\1", title)  # 反转义
    title = re.sub(r'[\\/:*?"<>|]', "-", title)                   # 非法字符替换
    title = re.sub(r"\s+", " ", title).strip()
    return title[:90]


def main():
    rows = []
    changed = 0

    files = sorted(
        p for p in OUT_DIR.glob("???-*.md")
        if re.match(r"^\d{3}-", p.name)
    )

    for path in files:
        text = path.read_text(encoding="utf-8")

        m = re.search(r"^# (.+)$", text, re.M)
        if not m:
            print(f"跳过（无标题）: {path.name}")
            continue

        title = clean_title(m.group(1))
        prefix = path.name[:3]                     # 保留 001 / 002 ... 序号
        new_name = f"{prefix}-{title}.md"
        new_path = OUT_DIR / new_name

        if new_path != path:
            if new_path.exists():
                print(f"冲突，跳过: {new_name}")
                continue
            path.rename(new_path)
            changed += 1

        print(f"{path.name}  ->  {new_name}")
        rows.append((title, new_name))

    index = "# LangChain 教程目录（runoob.com）\n\n" + "\n".join(
        f"- [{title}](<{name}>)" for title, name in rows   # 尖括号包裹，兼容 () 空格
    ) + "\n"
    (OUT_DIR / "00-index.md").write_text(index, encoding="utf-8")

    print(f"\n重命名 {changed} 个文件，索引已重建（共 {len(rows)} 篇）")


if __name__ == "__main__":
    main()
