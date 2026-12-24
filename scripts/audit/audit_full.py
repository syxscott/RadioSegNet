# -*- coding: utf-8 -*-
"""RadioSegNet —— 逐面板全量审计（不抽样）

对 x2017(22) + xy2022(606) 共 628 个面板，逐个检查：
  A 类 schema 基数      B 类 landmark 门控      C 类几何完整性
  D 类包含关系          E 类派生量复算          F 类 not_applicable 一致性
  G 类掩膜覆盖          H 类比例尺/文字侵入      I 类 pore 语义
输出 audit_full.json + 人读报告。
"""
import os, sys, json, math, collections
import numpy as np
import cv2
from PIL import Image

PROJ = r"D:\文档\硕士\学习\RadioSegNet"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))

CATS = ["shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine", "aperture",
        "ignore_region", "shell_boundary", "transverse_band", "constriction", "pore",
        "surface_hollow", "caveal_rib", "pseudothorax", "posterior_waist",
        "pseudoabdomen", "basal_skirt"]
CORE = ["shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine", "aperture",
        "ignore_region"]
CONICAL_ONLY = ["apical_portion", "ventral_wing", "dorsal_wing", "aperture",
                "transverse_band", "constriction", "caveal_rib", "pseudothorax",
                "posterior_waist", "pseudoabdomen", "basal_skirt"]
# schema 的基数：shell/apical_portion "1 per specimen"，翼 0-1，aperture 0-2。
# transverse_band 写的是 "0-7+"（开放式），不设硬上限。
CARD = {"shell": 1, "apical_portion": 1, "ventral_wing": 1, "dorsal_wing": 1,
        "aperture": 2}


def rle_decode(rle):
    h, w = rle["size"]
    f = np.zeros(h * w, np.uint8)
    p = 0; v = 0
    for c in rle["counts"]:
        if v:
            f[p:p + c] = 1
        p += c; v ^= 1
    return f.reshape((h, w), order="F")


def decode(a, H, W):
    seg = a["segmentation"]
    if isinstance(seg, dict):
        return rle_decode(seg)
    m = np.zeros((H, W), np.uint8)
    for poly in seg:
        pts = np.round(np.array(poly, float).reshape(-1, 2)).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    return m


def ang(a, b, c):
    v1 = np.array(a, float) - np.array(b, float)
    v2 = np.array(c, float) - np.array(b, float)
    cs = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    return math.degrees(math.acos(max(-1.0, min(1.0, cs))))


def dist(a, b):
    return math.dist(a, b)


def audit(tag, d):
    coco = json.load(open(os.path.join(PROJ, "data", "production", d, "coco_full.json"), encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    byimg = collections.defaultdict(list)
    for a in coco["annotations"]:
        byimg[a["image_id"]].append(a)
    issues = []
    rows = []
    for img in coco["images"]:
        iid = img["id"]
        H, W = img["height"], img["width"]
        anns = byimg.get(iid, [])
        masks = {}
        inst = collections.defaultdict(list)
        bad_area = 0
        bad_bbox = 0
        for a in anns:
            nm = cat[a["category_id"]]
            m = decode(a, H, W)
            inst[nm].append((a, m))
            masks[nm] = np.maximum(masks.get(nm, np.zeros((H, W), np.uint8)), m)
            if abs(float(a["area"]) - float(m.sum())) > max(2.0, 0.02 * m.sum()):
                bad_area += 1
            ys, xs = np.nonzero(m)
            if len(ys):
                bx, by, bw, bh = cv2.boundingRect(m)
                ab = a["bbox"]
                if abs(ab[0] - bx) > 2 or abs(ab[1] - by) > 2 or \
                   abs(ab[2] - bw) > max(3, 0.05 * bw) or abs(ab[3] - bh) > max(3, 0.05 * bh):
                    bad_bbox += 1
        key = f"{img['plate']}_{img['panel']}"
        rec = dict(image_id=iid, key=key, morph=img["morphotype"],
                   taxon=img.get("taxon", ""), n_ann=len(anns),
                   per_class={k: len(v) for k, v in inst.items()})
        I = []
        # A 基数
        for cn, mx in CARD.items():
            n = len(inst.get(cn, []))
            if n > mx:
                I.append(f"A_card:{cn}={n}>{mx}")
        # B landmark 门控
        has_lm = "landmarks" in img
        if has_lm:
            st = img["attributes"]["specimen_state"]
            vw = img["attributes"]["view"]
            if st != "complete":
                I.append(f"B_lm_gate:state={st}")
            if vw != "lateral":
                I.append(f"B_lm_gate:view={vw}")
        else:
            # v6：旧版判据是 morphotype == "conical"，但 MT_ENUM 与实际数据里
            # 只有 albaillellaria / spumellaria / polycystinea / latentifistularia /
            # unclassified，"conical" 永不成立 —— 这条检查从来没生效过。
            # 正确判据：锥形类群（albaillellaria）的**完整**标本必须有 landmark。
            if (img["morphotype"] == "albaillellaria"
                    and img["attributes"].get("specimen_state") == "complete"):
                I.append("B_lm_missing:albaillellaria_complete_no_landmarks")
        # C 几何
        if bad_area:
            I.append(f"C_area_mismatch:{bad_area}")
        if bad_bbox:
            I.append(f"C_bbox_mismatch:{bad_bbox}")
        # D 包含关系
        sh = masks.get("shell")
        if sh is not None:
            bd = masks.get("shell_boundary")
            if bd is not None and int((bd & (1 - sh)).sum()) > 0:
                I.append(f"D_boundary_outside_shell:{int((bd & (1-sh)).sum())}")
        for bn in ("transverse_band", "constriction"):
            b = masks.get(bn)
            if b is not None:
                ys, xs = np.nonzero(b)
                if len(ys) and (ys.min() < 0 or ys.max() >= H):
                    I.append(f"D_{bn}_oob")
        lm = img.get("landmarks")
        if lm:
            for kk, vv in lm.items():
                if isinstance(vv, bool):
                    continue
                # P6（基部）允许落在图外：管线会另存 clamp 后的 P6_clamped 与
                # P6_clamped_flag。旧版把 P6 也当越界报错，touch_state 修复后
                # 新增 landmark 的 5 个面板（plate25_1 等）会误报。
                if kk == "P6":
                    continue
                x, y = vv
                if not (0 <= x < W and 0 <= y < H):
                    I.append(f"D_landmark_oob:{kk}")
            # P1 = 顶端部的顶 = **完整标本**的顶（不是 shell 的顶：
            # shell 不含顶端部，其顶在 V_main 处，用 shell 当参照会全部误报）
            spec = np.zeros((H, W), np.uint8)
            for cn in ("shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine"):
                if cn in masks:
                    spec = np.maximum(spec, masks[cn])
            ys, xs = np.nonzero(spec)
            if len(ys):
                y1s = ys.min(); ybs = ys.max()
                if abs(lm["P1"][1] - y1s) > max(4, 0.02 * H):
                    I.append(f"D_P1_not_top:dy={abs(lm['P1'][1]-y1s)}")
                if abs(max(lm["P4"][1], lm["P5"][1]) - ybs) > max(6, 0.04 * H):
                    I.append(f"D_P45_not_bottom:dy={abs(max(lm['P4'][1],lm['P5'][1])-ybs)}")
        # E 派生量复算
        dv = img.get("derived")
        if lm and dv:
            P = {k: lm[k] for k in ("P1", "P2", "P3", "P4", "P5", "P6")}
            a1 = ang(P["P2"], P["P1"], P["P3"])
            a2 = ang(P["P1"], P["P2"], P["P4"])
            a3 = ang(P["P1"], P["P3"], P["P5"])
            sl = a2 + a3 - a1
            hh = dist(P["P1"], P["P6"])
            ww = dist(P["P4"], P["P5"])
            for nm, calc in (("A1", a1), ("A2", a2), ("A3", a3), ("slimness", sl),
                             ("shell_height_px", hh), ("shell_width_px", ww)):
                if abs(float(dv[nm]) - calc) > max(0.05, 0.02 * abs(calc)):
                    I.append(f"E_derived:{nm} {dv[nm]}!={calc:.2f}")
            if not (0 <= a1 <= 180 and 0 <= a2 <= 180 and 0 <= a3 <= 180):
                I.append("E_angle_range")
            if ww <= 0 or hh <= 0:
                I.append("E_zero_length")
        # F not_applicable / morphotype / perforation 一致性
        MT_ENUM = ("albaillellaria", "latentifistularia", "polycystinea",
                   "spumellaria", "unclassified")
        if img["morphotype"] not in MT_ENUM:
            I.append(f"F_bad_morphotype:{img['morphotype']}")
        if img["morphotype"] != "albaillellaria":
            for cn in CONICAL_ONLY:
                if len(inst.get(cn, [])):
                    I.append(f"F_conical_class_on_{img['morphotype']}:{cn}")
            if "landmarks" in img:
                I.append("F_landmark_on_non_albaillellaria")
        else:
            if not len(inst.get("apical_portion", [])):
                I.append("F_albaillellaria_no_apical")
            na = img.get("not_applicable", {})
            for cn in CONICAL_ONLY:
                if cn in na and len(inst.get(cn, [])):
                    I.append(f"F_na_conflict:{cn}")
        # perforation / pore_status 一致性
        at = img.get("attributes", {})
        perf = at.get("perforation")
        pst = at.get("pore_status")
        if perf not in ("imperforate", "porous_distal", "perforate", "unknown"):
            I.append(f"F_bad_perforation:{perf}")
        if pst not in ("annotated", "imperforate_by_taxon", "absent",
                       "unresolved_at_resolution"):
            I.append(f"F_bad_pore_status:{pst}")
        npore = len(inst.get("pore", []))
        if pst == "annotated" and npore == 0:
            I.append("F_pore_status_annotated_but_0")
        if pst == "imperforate_by_taxon" and (npore > 0 or perf != "imperforate"):
            I.append(f"F_imperforate_but_pore:{npore}/{perf}")
        if pst == "absent" and npore > 0:
            I.append("F_absent_but_pore")
        # G 覆盖：shell 掩膜必须存在。
        # v6：旧版把 5 个核心类并起来再判断"并集非空"，等于只检查"有任一核心标注"，
        # 永远不会报覆盖缺口（真正的"标本像素未被任何标注覆盖"检查在 audit_cov.py，
        # 那里有面板前景掩膜 m）。
        _sh = masks.get("shell")
        if _sh is None or int(_sh.sum()) == 0:
            I.append("G_no_shell_mask")
        # H 核心重叠
        acc = np.zeros((H, W), np.int16)
        for cn in CORE:
            if cn in masks:
                acc += masks[cn]
        ov = int((acc > 1).sum())
        if ov:
            I.append(f"H_core_overlap:{ov}")
        # I pore 语义
        npore = len(inst.get("pore", []))
        if npore:
            rec["n_pore"] = npore
        rec["n_spine"] = len(inst.get("spine", []))
        rec["n_wing"] = len(inst.get("ventral_wing", [])) + len(inst.get("dorsal_wing", []))
        rec["issues"] = I
        rec["n_issues"] = len(I)
        rows.append(rec)
        for x in I:
            issues.append((key, x))
    return rows, issues


if __name__ == "__main__":
    allrows = {}
    allissues = []
    for tag, d in (("xiao2017", "xiao2017"), ("xy2022", "xy2022")):
        rows, issues = audit(tag, d)
        allrows[tag] = rows
        allissues += [(tag,) + t for t in issues]
        print(f"==== {tag}: {len(rows)} panels, {len(issues)} issue lines")
        cnt = collections.Counter(x.split(":")[0] for _, x in issues)
        for k, v in cnt.most_common():
            print(f"   {k:<42} {v}")
    json.dump(dict(rows=allrows,
                   issues=[list(t) for t in allissues]),
              open(os.path.join(PROJ, "data", "interim", "audit_full.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n---- issue details (first 60) ----")
    for t in allissues[:60]:
        print("  ", t)
