# -*- coding: utf-8 -*-
"""生成 dataset/ 图像元数据的两张显式输入表（唯一生产者）。

    conda run -n dev python scripts/pipeline/mk_metadata_table.py
    conda run -n dev python scripts/pipeline/mk_metadata_table.py --pdf "D:\\...\\Xiao 2021.pdf"

产出（都落在 data/interim/，属过程数据；build_dataset.py 读它们）：
    data/interim/dataset_metadata.json      逐字段的文献取值 + 每项的 *_source 出处
    data/interim/xiao2021_specimens.json    从 Xiao 2021 图版说明逐字解析的 88 个面板→标本号

本脚本是这两张表的**唯一生产者**：build_dataset.py 不含任何文献取值，
因此 --force 重建 dataset/ 不会丢元数据；改文献口径只需改本脚本再跑一次。

所有取值都可回溯到文献原文（图注 / 正文 / DOI 页），无一项为推断填充；
推断不出来的（如 xy2022 图版 22-32 的时代）留空，并在 *_source 里写明原因。
"""
import os, io, re, sys, json, argparse

PROJ = r"D:\文档\硕士\学习\RadioSegNet"
INTERIM = os.path.join(PROJ, "data", "interim")
DEFAULT_PDF = (r"D:\数据集\PDF_Radiolaria\X\Xiao Yifan et al 2021 New Permian radiolarians "
               r"from East Asia and ecology [Sci Rep].pdf")


# ------------------------------------------------------------------ A. 图注 → 标本号
def derive_x2021_specimens(pdf_path):
    """从 Figure S2-S5 图注逐字解析面板→标本号（图注是标本号的唯一权威来源）。"""
    import fitz
    doc = fitz.open(pdf_path)
    # Figure S2..S5 的图注分别在 PDF 第 17-20 页（1-based）
    pages = {2: 17, 3: 18, 4: 19, 5: 20}
    TOK = re.compile(r"(?<=[;,.)])([A-Z]),(?:(?:holotype|paratype),)?((?:13)?ST[\w\-]*_\w+)")
    cap = {}
    for fig_no, pno in pages.items():
        seg = doc[pno - 1].get_text("text")
        i = seg.find("Figure S%d." % fig_no)
        j = seg.find("Figure S%d." % (fig_no + 1))
        flat = re.sub(r"\s+", "", seg[i:j] if j > 0 else seg[i:])
        d = {}
        for m in TOK.finditer(flat):
            d[m.group(1)] = m.group(2)
        cap["S%d" % fig_no] = d
    return cap


# ------------------------------------------------------------------ B. 文献取值
def build_table():
    doc = {
        "note": (
            "build_dataset.py 的元数据显式输入表，由 scripts/pipeline/mk_metadata_table.py 生成。"
            "每一取值都可回溯到文献原文，无一项为推断填充。"
            "字段含义与来源见 dataset/README.md 的「图像元数据」一节。"
        ),
        "publication": {
            "xiao2017": {
                "publication_id": "10.4202/app.00367.2017",
                "publication_id_kind": "DOI",
                "reference": "Xiao Y., Suzuki N. 2017. Micro-XCT imaging of Permian radiolarians: "
                             "a new genus with bi-polar main spines. Acta Palaeontologica Polonica "
                             "62 (3): 647-656.",
                "sem_instrument": "Hitachi SU8010",
                "sem_instrument_source": "正文 Materials and methods：SEM (Hitachi SU8010 in State Key "
                                         "Laboratory of Biogeology and Environmental Geology, CUG Wuhan)",
                "other_instruments": {
                    "micro_xct": "SkyScan 1172 X-ray (same laboratory)",
                    "transmitted_light": "not specified in the paper",
                },
                "magnification": None,
                "magnification_note": "全文未给出放大倍数（SEM 图版只给比例尺）。",
            },
            "xiao2021": {
                "publication_id": "10.1038/s41598-021-86262-7",
                "publication_id_kind": "DOI",
                "reference": "Xiao Y., Suzuki N., Ito M., He W. 2021. New Permian radiolarians from "
                             "East Asia and their ecological implications. Scientific Reports 11: 6831.",
                "sem_instrument": "Hitachi SU8010",
                "sem_instrument_source": "正文 Methods：photographed under the scanning electron "
                                         "microscope (Hitachi SU8010 in State Key Laboratory of "
                                         "Bio-geology and Environmental Geology, CUG Wuhan)",
                "other_instruments": {},
                "magnification": None,
                "magnification_note": "全文未给出放大倍数（附图为 SEM 照片，只给比例尺）。",
            },
            "xy2022": {
                "publication_id": "CUG-PhD-2022-XiaoYifan",
                "publication_id_kind": "local identifier (thesis has no DOI)",
                "reference": "肖异凡 2022. 二叠纪放射虫生物地层划分及古生态的统计学研究. "
                             "中国地质大学（武汉）博士学位论文.",
                "sem_instrument": "Hitachi SU8010",
                "sem_instrument_source": "论文 3.2.1 材料和方法：扫描电子显微镜（SEM）（中国地质大学（武汉）"
                                         "生物地质与环境地质国家重点实验室 Hitachi SU8010）",
                "other_instruments": {"micro_xct": "SkyScan 1172 X 射线（同一实验室）"},
                "magnification": None,
                "magnification_note": "论文图版只给比例尺，未给出放大倍数。",
            },
        },
        "magnification_all": None,
        "xiao2017": {
            "scale_bar_in_raster": False,
            "scale_bar_in_raster_note": (
                "图注写明 Scale bars 100 um (Fig.1) / 50 um (Fig.2)，但位图栅格内没有任何比例尺条"
                "（原始嵌入图全图搜索矩形连通域 0 命中），因此 pixel_size 留空、不可用于 um 标定；"
                "scale_bar_length 填的是**图注声明值**。"
            ),
            "scale_bar_length_um": {"fig1": 100, "fig2": 50},
            "blocks": [
                {"plate": "fig1",
                 "panels": ["A", "B", "C", "D", "E", "F1", "F2", "F3", "G1", "G2", "G3",
                            "H1", "H2", "H3"],
                 "geological_age": "Changhsingian",
                 "locality": "Rencunping section, Hunan Province, South China"},
                {"plate": "fig2",
                 "panels": ["A1", "A2", "B1", "B2", "C", "D"],
                 "geological_age": "Changhsingian",
                 "locality": "Rencunping section, Hunan Province, South China"},
                {"plate": "fig2", "panels": ["E"],
                 "geological_age": "Changhsingian",
                 "locality": "Dongpan section, South China"},
                {"plate": "fig2", "panels": ["F"],
                 "geological_age": "late Capitanian",
                 "locality": "West Texas, USA"},
            ],
            "blocks_source": (
                "Fig.1 图注：from Changhsingian of the Rencunping section, South China. "
                "Fig.2 图注：from Changhsingian of the Rencunping section (A-D) and Dongpan (E), "
                "South China and upper Capitanian of West Texas, USA (F)."
            ),
        },
        "xiao2021": {
            "scale_bar_in_raster": True,
            "scale_bar_length_um": 100,
            "scale_bar_length_um_exceptions": {"S2_N": 50},
            "scale_bar_source": (
                "Figure S2 图注：Scale bar equals 100 um for all figures, except from N (50 um). "
                "Figure S3/S4/S5 图注：Scale bar equals 100 um for all figures."
            ),
            "geological_age": "Kungurian-Roadian",
            "geological_age_source": (
                "正文：Most samples were correlated with UAZ6 or UAZ7 ... UAZ6 and UAZ7 are also "
                "correlated with the Kungurian and Roadian, respectively. All the Longtanella "
                "specimens are found in UAZ6 or UAZ7."
            ),
            "locality": "Shiti section, Bancheng Formation, Guangxi Province, China",
            "locality_source": "Figure S2-S5 图注：Longtanella species from the Shiti section, "
                               "Bancheng Formation.",
        },
        "xy2022": {
            "scale_bar_in_raster": True,
            "specimen_corrections": {
                "plate09_7": {"from": "RL", "to": "RL64-4_157",
                              "source": "图版9 图注：7, RL<换行>64-4_157 —— 管线按空白切词把 RL 单独切出"},
                "plate25_18": {"from": "ST", "to": "ST1-4_064",
                               "source": "图版25 图注：18, ST 1-4_064 —— ST 后有空格，管线按空白切词只取到 ST"},
            },
            "specimen_corrections_note": (
                "两处均为**有据可查的修正**：以论文图版说明为准。修正前的占位串 RL / ST 不是合法标本号。"
            ),
            "plate_meta": {},
            "plate_meta_source": (
                "论文图版说明（图版1-6 仁村坪 / 图版7-18 克脚 / 图版19-21 肖家坝 / 图版22-32 石梯水库）"
                "与图版1-32 各自的比例尺声明；比例尺数值与 data/interim/xy_panels2.json 的逐面板 "
                "scale_um 完全一致。"
            ),
        },
    }

    LOC = {
        "plate01": ("Rencunping section, Sangzhi County, Hunan Province, China", 50),
        "plate02": ("Rencunping section, Sangzhi County, Hunan Province, China", 100),
        "plate03": ("Rencunping section, Sangzhi County, Hunan Province, China", 100),
        "plate04": ("Rencunping section, Sangzhi County, Hunan Province, China", 100),
        "plate05": ("Rencunping section, Sangzhi County, Hunan Province, China", 100),
        "plate06": ("Rencunping section, Sangzhi County, Hunan Province, China", 100),
        "plate19": ("Xiaojiaba section, Guangyuan City, Sichuan Province, China", 50),
        "plate20": ("Xiaojiaba section, Guangyuan City, Sichuan Province, China", 50),
        "plate21": ("Xiaojiaba section, Guangyuan City, Sichuan Province, China", 50),
    }
    for n in range(1, 33):
        pl = "plate%02d" % n
        if pl in LOC:
            loc, bar = LOC[pl]
        elif 7 <= n <= 18:
            loc, bar = "Kejiao section, Huishui County, Guizhou Province, China", 50
        else:
            loc, bar = ("Shiti Reservoir section, Bancheng, Guangxi Zhuang Autonomous Region, China",
                        100)
        age = "Late Permian" if n <= 21 else ""
        doc["xy2022"]["plate_meta"][pl] = {
            "geological_age": age,
            "locality": loc,
            "scale_bar_length_um": bar,
            "geological_age_source": (
                "图版说明：湖南桑植仁村坪剖面晚二叠世放射虫 / 贵州惠水克脚剖面晚二叠世放射虫 / "
                "四川广元肖家坝剖面晚二叠世放射虫"
            ) if n <= 21 else (
                "图版说明只写「广西板城石梯水库剖面放射虫」，**未注明时代**；"
                "论文 5.8.2 按构造片给出 UAZ 定年（Kungurian/Roadian），但图版未标注标本所属构造片，"
                "故不据以推断，留空。"
            ),
        }
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=DEFAULT_PDF,
                    help="Xiao et al. 2021 Sci Rep 的 PDF 路径（用于解析 Figure S2-S5 图注）")
    args = ap.parse_args()

    cap = derive_x2021_specimens(args.pdf)
    n = sum(len(v) for v in cap.values())
    if n != 88:
        print("!! 图注解析出的面板数 %d != 88，请检查 PDF 路径或图注页码" % n)
        return 1
    with io.open(os.path.join(INTERIM, "xiao2021_specimens.json"), "w",
                 encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(cap, ensure_ascii=False, indent=1))
    print("xiao2021_specimens.json: %d 面板 (%s)"
          % (n, ", ".join("%s=%d" % (k, len(v)) for k, v in sorted(cap.items()))))

    table = build_table()
    with io.open(os.path.join(INTERIM, "dataset_metadata.json"), "w",
                 encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(table, ensure_ascii=False, indent=1))
    print("dataset_metadata.json: %d 图版 × 元数据" % len(table["xy2022"]["plate_meta"]))
    print("下一步: conda run -n dev python scripts/pipeline/build_dataset.py --force")
    return 0


if __name__ == "__main__":
    sys.exit(main())
