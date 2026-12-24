# RadioSegNet

二叠纪放射虫（Radiolaria）**参考标注数据集**的标注管线、审计脚本与基线实验代码。

> ⚠️ **本仓库不包含数据集。** 三份来源文献（Xiao et al. 2017a、肖异凡 2022 博士论文、
> Xiao et al. 2021）的图版受版权约束，仅限内部研究使用，不得公开分发。
> 数据集目录 `dataset/` 与过程数据 `data/` 已被 `.gitignore` 排除。

---

## 这个仓库有什么

```
scripts/
├── mk_code_doc.py        生成 docs/代码结构.md（扫源码，改完代码重跑）
├── experiments/          基线实验（本轮的重点）
│   ├── common.py         公共层：编解码 / letterbox / 指标 / 数据集 / 聚合
│   ├── rsdata.py         数据准备：letterbox、三套划分、属性表
│   ├── rsmodel.py        模型：U-Net / MultiHeadUNet / AttrNet
│   ├── run.py            三任务训练（seg / boundary / attr），多种子
│   ├── run_mt.py         按 task_group 拆头的多任务分割
│   ├── adapt.py          少样本域适应（ft_pool / ft_eval 分离）
│   ├── diag.py           平凡解对照 + 线宽诊断
│   ├── attr_baseline.py  属性任务的多数类基线（不训练）
│   ├── summarize.py      结果汇总成 Markdown
│   ├── selfcheck.py      不训练的数据链自检
│   ├── preflight.py      服务器 GPU/256px/bf16/磁盘预检
│   ├── validate_results.py 15 组结果机器验收
│   ├── run_v6.sh         v6 正式 15 组一键队列（v5 对齐设置）
│   ├── run_all.sh        实验矩阵（统一默认设置，非 v5 口径）
│   ├── run_rest_v5.sh    v5 后 9 组的确切运行命令（3090）
│   └── setup_remote.sh   远端环境准备 + 预检 + 冒烟
├── pipeline/             标注管线与数据集构建
│   ├── build_dataset.py      三批 COCO 合并 → dataset/
│   ├── ann_norm.py           标注规范化（1-per-specimen / 边界统一重算 / task_group）
│   ├── mk_metadata_table.py  元数据输入表生成
│   ├── x2017_xy2022_full_annot.py
│   ├── xiao2021_full_annot.py
│   └── x2017_lib.py
├── audit/                21 个审计/诊断脚本
└── run_all_audit.py      批量实跑全部审计

docs/
├── RadioSegNet_标注手册_v1.md          标注口径（翼侧别、像素归属、验收线）
├── RadioSegNet_标注类别论证_v1.md      17 类的文献依据
├── Xiao2017-肖异凡2022图版_参考标注报告.md
├── Xiao2021_FigS2-S5_参考标注报告.md
├── 基线实验报告_20261223.md            v1（已被 v2 取代，保留作问题溯源）
├── 基线实验报告_v2_20261223.md         v2（规范化后数据集）
├── 基线实验报告_v5_20261223.md         v5（15 组完整结果，当前口径）
├── 外审意见回应_v5.md                  外审 34 条的逐条核实与处理
└── 代码结构.md                         仓库快照（内嵌 README/报告正文）
```

---

## 数据集是什么形态

- **711 个标本面板 / 9 975 条实例标注 / 17 个类别**（v6 重建：touch_state 修复后
  209 个面板从误标 partial 恢复 complete，翼标注 62/86 → 74/99）
- 三份文献合并，图像统一 8-bit 灰度 PNG
- 每图 **15 个元数据字段**（`publication_id` / `specimen_id` / `geological_age` / `pixel_size` / `duplicate_group` / `split` 等）
- **每个面板只有一个标本**（实例数恒为 1），所以 `seg` 任务是**逐像素多类语义分割**，不是实例分割

### 17 类不是一个层级

`annotations.json` 的 `categories[].task_group` 把它们分成 6 组：

| task_group | 类别 | 说明 |
|---|---|---|
| `core_instance` | `shell` `apical_portion` `ventral_wing` `dorsal_wing` `spine` `aperture` | 「1 per specimen」，本质是实例 |
| `region` | `pore` `surface_hollow` | 多实例小目标 |
| `zone` | `pseudothorax` `posterior_waist` `pseudoabdomen` `basal_skirt` | Ito 分区；`pseudothorax ⊂ apical_portion`，不互斥 |
| `boundary` | `shell_boundary` | `shell` 的派生表示（1 px 壳壁带） |
| `stuff` | `ignore_region` | 非标本材料，占 train 标注 40.2% |
| `line` | `transverse_band` `constriction` `caveal_rib` | 折线类 |

**不要把这 17 类塞进同一个分割头** —— 实测一个 17 类头只有 4 类 IoU > 0。

---

## 怎么跑

### 环境

只需要 `torch` / `numpy` / `opencv` / `PIL`（不需要 mmdet / detectron2 / pycocotools）。

### 数据链自检（不训练）

```bash
python scripts/experiments/selfcheck.py
```

### 单个实验

```bash
cd scripts/experiments
python run.py --task seg --split plateheldout --seeds 0,1,2 --epochs 60
python run.py --task boundary --split specimen --seeds 0,1,2 --epochs 60
python run_mt.py --split plateheldout --seeds 0,1,2 --epochs 60   # 按 task_group 拆头
python adapt.py --task seg --shots 0,4,8,16,32 --ft-lr 2e-4,1e-3 --ft-epochs 5,10
```

### 服务器一键跑 v6 15 组（推荐）

数据集不在 git 仓库里，必须单独上传。本地打包并上传（约 20 MB）：

```bash
tar -czf dataset_v6.tar.gz dataset
ssh SERVER 'mkdir -p /root/radioseg'
scp dataset_v6.tar.gz SERVER:/root/radioseg/
ssh SERVER 'mkdir -p /root/radioseg/exp'
scp -r scripts/experiments/. SERVER:/root/radioseg/exp/
```

服务器上：

```bash
cd /root/radioseg
tar -xzf dataset_v6.tar.gz
sha256sum dataset/annotations.json   # 仅标注文件：790d2c9e910162fb
cd exp
python3 -c 'import rsdata; print(rsdata.dataset_sha())'  # 完整身份：298d6d2f4945096b
bash setup_remote.sh                 # CUDA/bf16/256px 三模型预检 + 冒烟
JOBS=4 bash run_v6.sh                # 24GB；16GB 用 JOBS=3
```

`run_v6.sh` 固定 v5 的实际任务设置（run.py 40 epoch/BS16；boundary 5 seeds；
mt 30 epoch/BS12/2 seeds；adapt 40 epoch/BS16/2 seeds），输出到 `results_v6/`，
最后调用 `validate_results.py` 验收 15 组 + diag + 属性基线 + report。
`run_all.sh` 只是统一默认矩阵（60 epoch/3 seeds/BS12），**不是 v5 口径**。

### 自定义全矩阵

```bash
EPOCHS=60 SEEDS=0,1,2 JOBS=4 bash run_all.sh
```

### 审计

```bash
python scripts/run_all_audit.py
```

---

## 三套划分

| 划分 | train | val | test | 留出方式 |
|---|---|---|---|---|
| `literature` | 592 | 88 | 22 | 按文献隔离：train=xy2022 / val=xiao2021 / test=xiao2017 |
| `plateheldout` | 507 | 37 | 57 | xy2022 内部按**图版整体**留出 |
| `specimen` | 451 | 60 | 90 | xy2022 内部按**标本号**分组留出 |

`literature` 的 train 是 **592** 而不是 601：默认 `dedup=True`，剔掉了 9 个与
val/test **重复标本**（`duplicate_group`）的 xy2022 面板。不剔就是评估泄漏
（DUP003–007/009 跨 xiao2017↔xy2022，DUP010/011 跨 xiao2021↔xy2022）。
要还原成 601 加 `--no-dedup`。

**`plateheldout` 与 `specimen` 防的是不同维度的泄漏，不能简单说谁「最严格」**：
前者防「同一图版的成像风格」（同图版上的不同标本仍可能同批次拍摄），
后者防「同一标本的多张图」（同图版的成像风格仍然共享）。
要同时防住两者，得按 (图版, 标本) 二维分组，目前没有这个划分。

`literature` 的 test 只有 14 个独立标本、2 个物种，**没有统计功效**
（v2 实测 test mIoU 0.2697，比 val 的 0.0655 高 4 倍 —— 不能当结论）。

---

## 基线结果（v5，15 组已全部跑完）

**先看这个。** v2 的数字（`seg` plateheldout test 0.1140 等）是在旧指标口径 +
9 940 标注版本上跑的，**不能和 v5 直接比**（口径变更见报告 §4）。
15 组作业中 6 组跑在 RTX 4080 / torch 2.5.1、9 组跑在 RTX 3090 / torch 2.9.1；
**同一 split 内也跨了两段硬件**（plateheldout 的 sqrt/mt 在 4080，cwnone/cwmedian/boundary/attr 在 3090；
specimen 的 seg/boundary/attr 在 4080，mt 在 3090），跨作业对比含硬件与 PyTorch 主版本差异。

| 作业 | 划分 | 种子 | val | test |
|---|---|---:|---|---|
| `seg` mIoU (sqrt) | plateheldout | 3 | 0.3652 ± 0.0177 | 0.1971 ± 0.0014 |
| `seg` mIoU (none) | plateheldout | 3 | 0.2588 ± 0.0228 | 0.2328 ± 0.0089 |
| `seg` mIoU (median) | plateheldout | 3 | 0.2319 ± 0.0271 | 0.1478 ± 0.0041 |
| `seg` mIoU | specimen | 3 | 0.2898 ± 0.0035 | 0.2788 ± 0.0126 |
| `seg` mIoU | literature | 3 | 0.1771 ± 0.0117 | 0.7652 ± 0.0124 ⁽*⁾ |
| `boundary` bF1(tol=1) | literature | 5 | 0.7885 ± 0.0085 | 0.7928 ± 0.0533 |
| `boundary` bF1(tol=1) | plateheldout | 5 | 0.8231 ± 0.0074 | 0.8171 ± 0.0051 |
| `boundary` bF1(tol=1) | specimen | 5 | 0.8495 ± 0.0045 | 0.8596 ± 0.0076 |
| `mt` mIoU（6 头等权） | plateheldout | 2 | 0.2648 ± 0.0043 | 0.2596 ± 0.0004 |
| `mt` mIoU（6 头等权） | specimen | 2 | 0.2738 ± 0.0000 | 0.2725 ± 0.0008 |
| `attr` macroF1 | literature | 3 | 0.4296 ± 0.0724 ⁽**⁾ | 0.2641 ± 0.0327 ⁽**⁾ |
| `attr` macroF1 | plateheldout | 3 | 0.6574 ± 0.0070 | 0.5222 ± 0.0032 |
| `attr` macroF1 | specimen | 3 | 0.6577 ± 0.0214 | 0.5841 ± 0.0481 |
| `adapt` seg zero-shot | xy2022→xiao2021/xiao2017 | 2 | ft_eval 0.2176 | test 0.7844 |
| `adapt` boundary zero-shot | xy2022→xiao2021/xiao2017 | 2 | ft_eval bF1 0.7928 | test bF1 0.8615 |

⁽*⁾ literature 的 test（xiao2017，22 面板）core 6 类里 GT 只出现 `shell`/`spine`，
test mIoU 只在 2 类上平均，val 在 6 类上平均，**两列不可比**。
⁽**⁾ literature 的 val/test 有效属性集不同：val 有效 3 个（specimen_state/orientation_known/dorsal_side），
test 有效 2 个（specimen_state/pore_status），只有 specimen_state 重叠；退化属性（test 的 perforation/orientation_known）已排除。

完整报告：`docs/基线实验报告_v5_20261223.md`。

**v5 已知问题**：

1. `ventral_wing` / `dorsal_wing` **基本没学到** —— 5 组 seg 配置（plateheldout sqrt/none/median、specimen、literature）几乎全 0；
   仅 `cwmedian` 的 `ventral_wing` val 0.1420 ± 0.1537（极不稳定，test 0.0315）
2. `line` 头几乎为 0（plateheldout 0；specimen 0.0066 / 0.0107），`caveal_rib` 只占 0.0154% 像素
3. `region` 头偏低（plateheldout 0.0168 / 0.0428；specimen 0.1074 / 0.0917）
4. adapt 应分开读：**目标域 xiao2021（ft_eval）内微调有效**（seg 0.2176→0.2488，boundary 0.7928→0.8406），
   但**对未见第三域 xiao2017（test）发生灾难性遗忘**（seg 0.7844→0.6051，boundary 0.8615→0.59–0.67）；
   xiao2017 test 仅 22 面板，统计功效不足
5. 类别权重 val 选 `sqrt`、test 选 `none`（0.2328 vs 0.1971），但两组配置**不同硬件**（4080/torch 2.5 vs 3090/torch 2.9），
   差异同时含硬件因素，需同硬件补跑定论
6. 属性任务多数未超过多数类基线（基线 = **只用 train 定多数类**）：plateheldout `wing_side_verified`
   test 0.4146 = 基线 0.4146（塌到多数类）、`dorsal_side` 0.3696 vs 0.3684；literature 两个有效
   test 属性均低于基线（`specimen_state` 0.4585 vs 0.4762；`pore_status` 0.0698 vs 0.1026）；
   literature val 的 `preservation`/`dimorphism_type` 几乎全是词表外取值（见报告 §3.5/§5）

### 历史：v2 结果（9 940 标注，旧口径）

| 作业 | 划分 | val | test |
|---|---|---|---|
| `seg` + sqrt 加权 | plateheldout | 0.4237 ± 0.0273 | 0.1140 |
| `seg` | specimen | 0.1359 ± 0.0079 | 0.1303 |
| `boundary` F1(tol=2) | plateheldout | 0.9018 ± 0.0173 | 0.6631 |
| `boundary` F1(tol=2) | specimen | 0.6934 ± 0.0197 | 0.6856 |
| `attr` macroF1 | specimen | 0.3450 ± 0.0090 | 0.3385 |

**已知问题**（详见 `docs/基线实验报告_v2_20261223.md`）：

1. 17 类里只有 4 类 IoU > 0（`shell` / `spine` / `ignore_region` / `shell_boundary`）
2. 2 个种子不够 —— `spine` 的 val IoU 在两个种子上是 0.350 vs 0.024（相对标准差 87%）
3. 跨来源（`literature`）仍然崩 —— 128 dpi → 337 px → 533 px 的域偏移没被 letterbox 解决
4. 属性任务基本不可用 —— 6 个属性里 5 个失效
5. 边界 F1 用 tol=2 评估 1 px 带，**偏宽松**

---

## v3 修复（代码评审后）

代码评审指出 v2 有若干会**静默出错**的问题，已修：

| 问题 | 影响 | 修复 |
|---|---|---|
| **letterbox 补零区进了 loss 和指标** | 补零区占 **32.8%** 像素，黑边拉高背景 IoU、在边界任务里制造伪边缘 | `rsdata.prepare` 返回 `masks`，loss 用 `ignore_index=-1`、指标传 `valid=` |
| **`ignore_region` 当普通类参与 mIoU** | stuff 类占 train 标注 40.2%，主导指标 | 新增 `--ignore-stuff`，把它从 loss 与指标里 mask 掉 |
| **17 类用互斥 softmax，后写的类吞掉先写的** | `zone` 嵌套在 `core` 内部，小类被覆盖 | `run_mt.py` 按 `task_group` 拆 6 个头，各自独立 softmax |
| **`adapt` 的 ft_pool/ft_eval 随机按面板切** | `xiao2021` 的 `S2_M`/`S2_N` 是同一标本，会分到两边 = 泄漏 | 新增 `rsdata.split_ids_specimen_disjoint`，按**标本号**分组切 |
| **编解码/指标在 3 个文件里各写一份** | 改一处漏两处，横向对比静默失效 | 抽到 `common.py`（`decode_rle`/`encode_rle`/`boundary_f1`/`class_weights`/`SegDS`/`AttrDS`） |
| **工作目录强耦合** | 必须 `cd scripts/experiments` 才能跑 | `common.REPO_ROOT` 用 `Path(__file__)` 定位 |
| **属性可评估性只判 train** | test 退化成常量时 macroF1 失真 | `evaluable_attributes` 可传任意 id 集合；`attribute_degenerate` 检查 val/test |

### 关于 `--shots 0,4,8,16,32` 的样本数

抽的是 **`xiao2021`（88 面板）**，不是 `xiao2017`（22 面板）。
`xiao2021` 按标本号切成 `ft_pool`/`ft_eval` 两半（各约 44 面板），所以 32-shot 放得下。
`xiao2017` 只作最终 test，不参与微调。

### 关于 `plateheldout` 与 `specimen` 的「严格性」

两者防的是**不同维度**的泄漏，不能简单说谁更严格：

| 划分 | 防什么 | 不防什么 |
|---|---|---|
| `plateheldout` | 同一图版的成像风格（SEM 批次/底噪/对比度） | 同一标本跨图版出现 |
| `specimen` | 同一标本的多张图 | 同一图版上不同标本共享拍摄批次 |

`literature` 两者都防（不同文献），但 test 只有 14 个独立标本、2 个物种，没有统计功效。

---

## 许可

代码采用 MIT（见 `LICENSE`）。

**数据集不在本仓库内**，原因见文件开头。若你需要数据集用于研究，请联系作者。
