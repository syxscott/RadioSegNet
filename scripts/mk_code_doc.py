# -*- coding: utf-8 -*-
"""生成 docs/代码结构.md：目录结构 + 数据流 + 每个文件的完整源码。

    conda run -n dev python scripts/mk_code_doc.py

**为什么要脚本化**：v4 之前这份文档是手工拼的，改一次代码就要手工同步，
结果 50 个文件的清单和行数全是旧的。现在从源码扫，改完代码重跑一次即可。

**排除规则**（否则文档会指数膨胀）：
  * `docs/代码结构.md` 自己 —— 它就在 docs/ 下，扫进去会自我复制
  * `dataset/` `data/` `backups/` `assets/` —— .gitignore 排除，且体积大
  * `scripts/legacy/` —— 343 个 D:\\tmp 历史过程脚本，不属于交付代码
  * `.git/` `__pycache__/` `*.pyc` `.minimax/`
"""
import io, os, re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "docs", "代码结构.md")
SELF = os.path.abspath(OUT)

SKIP_DIRS = {".git", "__pycache__", "dataset", "data", "backups", "assets",
             "results", "logs", "results_v6", "logs_v6",
             "legacy", ".minimax", ".idea", ".vscode", "node_modules",
             # v6：ruff 的缓存目录（无后缀二进制 + CACHEDIR.TAG），
             # 旧版没排除，重跑会把乱码嵌进 docs/代码结构.md
             ".ruff_cache", ".pytest_cache", ".mypy_cache"}
SKIP_EXT = {".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip",
            ".npz", ".npy", ".pt", ".pth", ".xlsx", ".xls", ".docx", ".ttf"}
TEXT_EXT = {".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml", ".csv",
            ".gitignore", ".license", ""}


def collect():
    """返回排序后的相对路径列表。"""
    out = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for fn in sorted(files):
            p = os.path.join(root, fn)
            if os.path.abspath(p) == SELF:
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext in SKIP_EXT:
                continue
            rel = os.path.relpath(p, REPO).replace("\\", "/")
            out.append(rel)
    # 顶层文件在前，然后 docs/，然后 scripts/
    def key(rel):
        top = {"README.md": 0, "LICENSE": 1, ".gitignore": 2}
        if rel in top:
            return (0, top[rel], rel)
        if rel.startswith("docs/"):
            return (1, 0, rel)
        return (2, 0, rel)
    return sorted(out, key=key)


def read_text(rel):
    p = os.path.join(REPO, rel.replace("/", os.sep))
    with io.open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def summarize(rel, text):
    """文件清单里的「作用」列：Python 取 docstring 首行，shell 取 shebang 后的注释。"""
    if rel.endswith(".py"):
        m = re.match(r"\s*(?:#.*?\n)*\s*(?:[rubf]{0,2})?(\"\"\"|''')(.*?)(?:\"\"\"|''')",
                     text, re.S)
        if m:
            first = m.group(2).strip().splitlines()
            return first[0].strip() if first else "—"
        return "—"
    if rel.endswith(".sh"):
        for line in text.splitlines()[1:]:
            s = line.strip()
            if s.startswith("#"):
                return s.lstrip("# ").strip()
            if s:
                break
        return "—"
    return "—"


def fence_lang(rel):
    if rel.endswith(".py"):
        return "python"
    if rel.endswith(".sh"):
        return "bash"
    if rel.endswith(".json"):
        return "json"
    if rel.endswith((".yaml", ".yml")):
        return "yaml"
    return "text"


def main():
    rels = collect()
    rows, blocks = [], []
    for rel in rels:
        text = read_text(rel)
        n = text.count("\n") + (0 if text.endswith("\n") else 1)
        rows.append("| `%s` | %d | %s |" % (rel, n, summarize(rel, text).replace("|", "\\|")))
        blocks.append("---\n\n### `%s`\n\n```%s\n%s\n```\n" % (
            rel, fence_lang(rel), text.rstrip("\n")))

    n_py = sum(1 for r in rels if r.endswith(".py"))
    n_sh = sum(1 for r in rels if r.endswith(".sh"))
    n_md = sum(1 for r in rels if r.endswith((".md", ".txt")))
    n_exp = sum(1 for r in rels if r.startswith("scripts/experiments/"))
    n_pipe = sum(1 for r in rels if r.startswith("scripts/pipeline/"))
    n_audit = sum(1 for r in rels if r.startswith("scripts/audit/"))
    total_lines = sum(int(r.split("|")[2].strip()) for r in rows)

    L = []
    A = L.append
    A("# RadioSegNet 代码结构（含源码）\n")
    A("本文件由 `scripts/mk_code_doc.py` 从源码自动扫描生成（**不要手工编辑**，改代码后重跑该脚本）。\n")
    A("## 1. 目录总览\n")
    A("```")
    A("RadioSegNet/")
    A("├── README.md                 项目说明（不含数据集的原因、怎么跑）")
    A("├── LICENSE                   MIT（代码）；数据集不随仓库分发")
    A("├── .gitignore                排除 dataset/ data/ backups/ assets/")
    A("├── scripts/")
    A("│   ├── mk_code_doc.py        生成本文档（扫源码 -> docs/代码结构.md）")
    A("│   ├── experiments/          基线实验（%d 个文件，含 common.py）" % n_exp)
    A("│   ├── pipeline/             标注管线与数据集构建（%d 个文件）" % n_pipe)
    A("│   ├── audit/                %d 个审计/诊断脚本" % n_audit)
    A("│   ├── legacy/               343 个 D:\\tmp 历史过程脚本（已 gitignore，不在本文件）")
    A("│   └── run_all_audit.py      批量实跑全部审计")
    A("└── docs/                     %d 份文档（手册 / 论证 / 报告 / 本文件）" % n_md)
    A("```\n")
    A("**不在仓库里**（`.gitignore` 排除）：`dataset/`（33 MB，图版受版权限制）、")
    A("`data/`（489 MB 过程数据）、`backups/`（33 MB）、`assets/`（8 MB 图）。\n")
    A("## 2. 数据流\n")
    A("```")
    A("三批管线产出 (data/production/*/coco_full.json)")
    A("        │")
    A("        ▼")
    A("build_dataset.py  ──►  ann_norm.py（1-per-specimen 合并 / 边界统一重算 / task_group）")
    A("        │")
    A("        ▼")
    A("dataset/annotations.json + images/ + metadata.csv + splits.json + labels.yaml")
    A("        │")
    A("        ▼")
    A("rsdata.prepare()  ──►  letterbox 到 256×256 + 补零掩膜，缓存到 data/experiments/cache/")
    A("        │")
    A("        ├──► run.py      单头三任务（seg / boundary / attr），多种子")
    A("        ├──► run_mt.py   按 task_group 拆头的多任务分割")
    A("        └──► adapt.py    少样本域适应（ft_pool / ft_eval 按标本号切分）")
    A("        │")
    A("        ▼")
    A("results/*.json  ──►  summarize.py  ──►  report.md")
    A("```\n")
    A("## 3. 文件清单\n")
    A("| 文件 | 行数 | 作用 |")
    A("|---|---:|---|")
    L.extend(rows)
    A("")
    A("合计 **%d 个文件 / %d 行**（Python %d / shell %d / 文档 %d）。\n" % (
        len(rels), total_lines, n_py, n_sh, n_md))
    A("## 4. 源码\n")
    L.extend(blocks)

    txt = "\n".join(L) + "\n"
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print("wrote %s  (%d files, %d lines, %.1f KB)" % (
        OUT, len(rels), total_lines, len(txt.encode("utf-8")) / 1024.0))


if __name__ == "__main__":
    main()
