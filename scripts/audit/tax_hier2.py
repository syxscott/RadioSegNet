# -*- coding: utf-8 -*-
"""全篇扫描 Order/Family/Genus 层级"""
import fitz, re, collections, json
import os
PDF = r"D:\文档\编程项目\田力肖异凡的论文\二叠纪放射虫生物地层划分及古生态的统计学研究_肖异凡.pdf"
doc = fitz.open(PDF)
ORD = re.compile(r"^Order\s+([A-Z][A-Za-z]+)")
FAM = re.compile(r"^Family\s+([A-Z][A-Za-z]+)")
GEN = re.compile(r"^Genus\s+([A-Z][A-Za-z]+)")
cur_o = cur_f = None
m = {}
for pg in range(len(doc)):
    t = doc[pg].get_text()
    for line in t.splitlines():
        s = line.strip()
        mo = ORD.match(s); mf = FAM.match(s); mg = GEN.match(s)
        if mo:
            cur_o = mo.group(1); cur_f = None
        elif mf:
            cur_f = mf.group(1)
        elif mg and cur_f:
            g = mg.group(1)
            if g not in m:
                m[g] = dict(order=cur_o, family=cur_f, page=pg+1)
print("属数:", len(m))
byfam = collections.defaultdict(list)
for g, v in m.items():
    byfam[(v["order"], v["family"])].append(g)
for (o, f), gs in sorted(byfam.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
    print(f"  Order {str(o):<22} Family {str(f):<26} : {', '.join(sorted(gs))}")
PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
json.dump(m, open(os.path.join(PROJ, "data", "interim", "thesis_taxonomy.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# 本批图版出现的属 vs 论文分类
T = json.load(open(os.path.join(PROJ, "data", "interim", "xy_taxon.json")))
taxa = set()
for k, v in T.items():
    for pk, pv in v.items():
        taxa.add(pv.get("taxon", ""))
print("\n本批 606 面板的属（含论文分类归属）：")
import re as _re
rows = collections.Counter()
for t in sorted(taxa):
    if not t: continue
    g = t.split()[0].rstrip("?")
    info = m.get(g)
    rows[(info["order"] if info else "?", info["family"] if info else "?")] += 1
for k, v in rows.most_common():
    print("   ", k, v)
missing = sorted({t.split()[0].rstrip("?") for t in taxa if t and t.split()[0].rstrip("?") not in m})
print("\n论文分类章未收录的属:", missing)
