# Xiao et al. (2021) Fig. S2–S5 参考标注报告

**对象**：Xiao Yifan, Suzuki N., Ito T., He W. (2021) *New Permian radiolarians from East Asia and the quantitative reconstruction of their evolutionary and ecological significances*. Scientific Reports 11:6831.
**图版**：Supplement Figs S2–S5（Longtanella 属，Follicucullidae，Albaillellaria）
**产出目录**：`data/production/xiao2021/`
**日期**：2026-12-22

---

## 1. 这批图版是什么

| 图版 | 面板数 | 分类内容 | 比例尺 |
|---|---|---|---|
| S2 | 26（A–Z） | *L. lanceoliformis* sp. nov.（A–P）、*L. edamame* sp. nov.（Q–X）、*L. sp. 1*（Y,Z） | 100 µm（N 为 50 µm） |
| S3 | 23（A–W） | *L. sp. cf. L. edamame*（A–C）、*L. jingyi* sp. nov.（D–G）、*L. tokkuriformis* sp. nov.（H–O）、*L. turrita* sp. nov.（P–U）、*L. sp. 2*（V,W） | 100 µm |
| S4 | 23（A–W） | *L. kushidango* sp. nov.（A–N）、*Longtanella? sp. 3*（O,P）、*L. laxiflexus* sp. nov.（Q–U）、*L. sp. cf. L. laxiflexus*（V,W） | 100 µm |
| S5 | 16（A–P） | *L. follicucullinoides* sp. nov.（A–G）、*L. sp. 4*（H–J）、*L. sp. 5*（K–P） | 100 µm |

合计 **88 个标本**。全部为广西什提剖面 Bantou 组（Bancheng Formation）二叠纪放射虫。

---

## 2. 已完成的工作

### 2.1 自动层（88 个标本，全部）

| 产物 | 说明 | 置信度 |
|---|---|---|
| 面板切分 | 连通域 + 行聚类 + 比例尺/字母过滤，自动分配 A–Z | **四张图版全部目视核对**（S2 26、S3 23、S4 23、S5 16），字母与图版印刷字母一致 |
| 壳体轮廓 `test_outline` | 阈值 >20 → 连通域 → 外轮廓多边形（约 190–250 点/标本） | **高**（亮底黑背景，分割近乎精确） |
| 逐面板比例尺标定 | 每个面板的标尺独立测量（各面板放大倍数不同） | 中–高，见 §4 |
| 基部开口候选 | 内部孔洞检测 | 低（多数标本的开口在底缘、不构成闭合孔洞，故大多未检出） |

### 2.2 人工语义层（6 个代表性面板）

选取 6 个面板做完整语义标注，其中 **4 个是正模（holotype）**：S2_M、S3_L、S4_E、S5_F。

| 面板 | 分类单元 | 状态 | 标注的分区 |
|---|---|---|---|
| S2_A | *L. lanceoliformis* | 13ST9-1_012 | 顶端部 / 假腹节 / 基裙 / 翼 / 小孔×7 / 基口 |
| S2_M | *L. lanceoliformis* | **正模** ST1-2_i026 | 顶端部 / 假腹节 / 基裙 / 基口 |
| S2_R | *L. edamame* | 13ST6-1_250 | 前胸节 / 顶端部 / 假腹节 / 基裙 / 忽略区（风洞） |
| S3_L | *L. tokkuriformis* | **正模** ST1-3_i045 | 顶端部 / 后腰 / 假腹节 / 基裙 / 翼 / 基口 |
| S4_E | *L. kushidango* | **正模** ST9-1_i005 | 顶端部 / 前胸节 / 假腹节 / 基裙 |
| S5_F | *L. follicucullinoides* | **正模** ST1-2_i007 | 顶端部 / 前胸节 / 假腹节 / 基裙 / 翼 |

**分区边界的确定方式**：宽度剖面（每行前景像素数）+ 逐面板目视核对。边界落在**横向**，因此用"y 区间 ∩ 壳体掩膜"表达，比自由多边形更可控。

> ⚠️ **这 6 个面板的分区边界属于"操作性定义"，不是作者原始判定。** 尤其 `apical_cone` / `pseudothorax` 的分界（作者定义为"顶端部 = 从壳顶到第一个膨大部的近端"）在多个标本上存在歧义，需作者或领域专家复核后才能作为训练标签。

### 2.3 全图版语义分区（88 个标本，自动）

在 6 个面板的人工层之外，用**宽度剖面算法**把同一套分区推广到全部 88 个标本（`scripts/legacy/xiao2021_semantic_all.py`，可复现）。

| 产物 | 说明 | 置信度 |
|---|---|---|
| 横向分区 | 宽度剖面 + 峰谷检测，实现作者 Supplement 4 的定义 | 中（操作性定义） |
| 翼 `wing` | 主体外轮廓相对平滑基线的外凸 | 中–低 |
| 基口 `basal_aperture` | 底部 20% 内横截面的贯通空隙 | 低–中 |
| 忽略区 `ignore_region` | 壳体内部被包围的大空洞 | 中 |

**覆盖**：88 个面板中 **87 个完成分区**；`S2_N` 为特写（h/w = 1.33，非整壳），分区模型不适用，已单独标记 `closeup=true`。共 **557 条标注**。

**各类命中面板数**：

| 类 | 面板数 | 类 | 面板数 |
|---|---|---|---|
| `apical_cone` 顶端部 | 87 | `wing` 翼 | 59 |
| `pseudoabdomen` 假腹节 | 87 | `basal_aperture` 基口 | 42 |
| `basal_skirt` 基裙 | 87 | `posterior_waist` 后腰 | 40 |
| `pseudothorax` 前胸节 | 67 | `ignore_region` 忽略区 | 12 |

**算法要点**（全部可在脚本中复现）：

- 宽度剖面 `w(y)` → 平滑 → `find_peaks` 取峰谷；
- `V_main` = 上半部最显著缢缩；`pseudothorax` = 其之前最靠下的显著膨大；
- `posterior_waist` = 基裙上方缢缩，**未检出则不产出该类**（不伪造）；
- `wing` = 每行**最长连续段**（填洞后）左右缘相对平滑基线的外凸；阈值 `max(8, 0.04W)`、最小高度 `0.035H`、最小面积 `0.005×壳面积`、solidity ≥ 0.70；
- `basal_aperture` = 底部 20% 内、横截面分段之间的贯通空隙（≥ 行跨度 20%，且落在中央 80% 内）；
- `ignore_region` = `binary_fill_holes` 得到的、面积 ≥ `max(350 px, 0.35% 壳面积)` 的空洞；
- **像素互斥**：横向带与 wing / aperture / ignore 之间不重叠。已用脚本逐面板校验：**88 面板 overlap = 0，壳内覆盖率 100%**。

> ⚠️ 这一层是**算法生成的操作性定义**，不是作者判定。它的用途是（a）给 6 个面板的人工层提供可比的批量参照，（b）暴露标签集在批量数据上的真实歧义。**不能直接当训练标签用。**

---

### 2.4 全类别标注（17 类，88 个标本）

在 §2.3 的分区之外，按 `dataset/labels.yaml` **逐类补齐**（`scripts/pipeline/xiao2021_full_annot.py`，输出 `coco_full.json`）。17 类中 13 类来自标签集 v1，另 4 类（`pseudothorax` / `posterior_waist` / `pseudoabdomen` / `basal_skirt`）是 §2.3 的作者术语分区，**不在 v1 中**（见下表后的说明）。

**规模**：88 个面板（其中 `S2_N` 为特写，整套标签集不适用，0 条标注）→ **87 个面板产出标注，共 1217 条，17 个类别**。

| 组 | 类别 | 条数 | 说明 |
|---|---|---|---|
| core | `shell` 壳体 | 102 | 已按标签集要求**翼基部截断**，与 `apical_portion` / 翼 / 刺**像素级不重叠**（已校验 = 0） |
| core | `apical_portion` 顶端部 | 88 | 下界 = 上半部**最显著**缢缩 `V_main`（不是字面意义的「第一条横带」，见 §6 局限 5）；占壳高 15–60% |
| core | `ventral_wing` 腹翼 | 23 | 基数 0-1（同侧多连通域只保留最大一块）；侧别由算法推定，**未经 a-rod 验证** |
| core | `dorsal_wing` 背翼 | 51 | 基数 0-1；侧别同上 |
| core | `spine` 刺 | 2 | 这批标本刺不发育，**0–2 条是真实情况**（已逐面板核对） |
| core | `aperture` 主开口 | 57 | 掩膜层检出 65 个；另有 22 个真缺、8 个被阈值过滤，逐面板核实见 §6.3 |
| core | `ignore_region` 忽略区 | 22 | |
| aux | `transverse_band` 横带 | 106 | 宽度剖面谷值处的横向窄带（6 px 高矩形；见 §6 局限 3） |
| aux | `constriction` 缢缩 | 99 | 显著谷值处的横向窄带（6 px 高矩形） |
| aux | `pore` 小孔 | 227 | 小、圆、深的暗斑；**可能是孔，也可能是表面纹理/保存伪影**。椭圆超出裁剪边界的候选一律丢弃（见 §6 局限 1） |
| aux | `surface_hollow` 壳面凹陷 | 27 | 较大暗斑 |
| aux | `caveal_rib` 壳肋 | 12 | 纵向长条亮线；Follicucullidae 上罕见，检出率低 |
| 分区 | `pseudothorax` / `posterior_waist` / `pseudoabdomen` / `basal_skirt` | 68 / 43 / 89 / 114 | 保留 §2.3 的作者术语分区；**嵌套在 core 类内部**（见下） |
| derived | `shell_boundary` | 87 | 壳体掩膜的 1–2 px 边界带（H2 边界头）；细带含内洞，以 RLE 导出 |

> ⚠️ **分区 4 类是嵌套在 core 类内部的，不是与 core 并列**：`pseudothorax` ⊂ `apical_portion`（1,449,292 px，67 个面板），`pseudoabdomen` / `basal_skirt` / `posterior_waist` ⊂ `shell`。原因是两套定义的下界不同——v1 的 `apical_portion` 下界是「第一条横带」，而作者的 `pseudothorax` 是「第一个膨大部」，前者包含了后者。**因此这 4 类不能与 core 类一起当作互斥分割来训练**，只能作为「core 类内部的子区域」单独使用（例如只训 `pseudothorax` 头，或只训 core 头）。
>
> ⚠️ **导出格式规则**（`coco_full.json`）：
> - **不含内洞的掩膜** → COCO 多边形（未简化的外轮廓，`eps=0`），一个连通域一条标注；
> - **含内洞的掩膜** → COCO **RLE**（未压缩，列优先）。COCO 的多边形是**并集**，表达不了洞；若强行用外轮廓多边形，`shell_boundary` 这种 1–2 px 细带会被填成整块壳体（修复前 `shell_boundary` 的 `area` 与 `shell` 完全相同，就是这个问题）。
> - `area` 一律是**栅格化后的像素数**（不是 `cv2.contourArea`，后者穿过像素中心，会比像素数小 1–9%）。
> - 面积 < 60 px 的连通域在导出时丢弃：共 **134 个 / 1,729 px**（占壳面积 0.013%）。其中落在分区类上的部分会造成「分区未覆盖 `shell`」的残余缺口 **165 px**（其余丢弃发生在 `shell_boundary` 上，不影响覆盖率）。
>
> ⚠️ **17 类中有 4 类不在标签集 v1 里**：`pseudothorax` / `posterior_waist` / `pseudoabdomen` / `basal_skirt` 是 §2.3 的作者术语分区（Follicucullidae），**既不在 `radiosegnet_label_schema_v1.yaml` 也不在 `radiosegnet_label_definitions_v1.csv`**。它们与 core 类**并列输出**（不互斥），是 §7 建议新增的 Follicucullidae 分支类。其余 13 类（7 core + 5 aux + 1 derived）全部来自标签集 v1。

**landmarks P1–P6**：逐面板计算并写入 `coco_full.json` 的 `images[].landmarks`（87/88；P1 壳顶、P4/P5 腹/背基端、P2/P3 外公切线切点、P6 垂足）。

> ⚠️ **P6 的两种取值**：标签集 v1 只定义 P1–P6，其中 P6 = P1 在 **P4-P5 直线**上的垂足（Ito et al. 2018 原文是"line"而非"segment"）。这批 Longtanella 的基部很窄（`shell_width_px` 中位 75 px，最小 18 px）而壳长接近 1000 px，基线稍有倾斜就会把垂足推得很远：**55/87 个面板的 P6 落在 P4-P5 线段之外，其中 4 个（S3_B、S3_M、S3_W、S4_C）甚至落在图像边界之外**。因此 `images[].landmarks` 同时给出：
> - `P6`：**未截断**的垂足（定义忠实，`shell_height_px = dist(P1, P6)` 用它）；
> - `P6_clamped`：截断到 P4-P5 **线段**上的点（保证在图像内，可直接可视化）；
> - `P6_clamped_flag`：布尔，`true` 表示两者不同（55/87）。
>
> 需要"可测量的壳高"时用 `P6`；需要"图内可点的基点"时用 `P6_clamped`。**两者不可混用。**

**派生量**：`A1` / `A2` / `A3` / `slimness` / `shell_height_px` / `shell_width_px` / `apical_angle` / `shell_curvature`，逐面板写入 `images[].derived`。

**图像级属性 11 项**（写入 `images[].attributes`；`dorsal_side` / `dorsal_bulge` 两行已同步补入 `dataset/labels.yaml` 与 `dataset/labels.csv`）：

| 属性 | 取值分布 | 说明 |
|---|---|---|
| `view` | `lateral` 87 / `unknown` 1 | `S2_N` 为特写，视角不可判 |
| `illumination` | `SEM` 88 | 内部骨骼不可见（见下） |
| `scale_bar_present` | `true` 88 | 每面板独立标尺 |
| `pixel_size_um` | 0.0380–0.3190 | 逐面板标定；`S2_N` 记为不确定（见 §4） |
| `specimen_state` | `complete` 87 / `partial` 1 | |
| `preservation` | `good` 88 | |
| `dimorphism_type` | `normal` 87 / `unknown` 1 | |
| `taxon` | `Longtanella` 88 | **受控词表（属级）** |
| `orientation_known` | `true` 81 / `false` 7 | 见下 |
| `dorsal_side` | `R` 49 / `L` 38 / `null` 1 | 弦偏差启发式，**未经 a-rod 验证** |
| `dorsal_bulge` | `true` 87 / `null` 1 | 本批标本背侧恒为外凸侧，该属性在此图版上无区分度 |

另有**自由文本** `images[].taxon`（属名 + 种名 + 标本号 + 正模/副模标记），**88/88 已填**，逐条取自图版说明 p17–p20 原文。
其中 **87/88 与图版说明逐字一致**；唯一不一致是 `S4_W`：`taxon` 尾串为 `13ST9-1_002`（**漏了 `i`**），
图版字形为 `13ST9-1_i002`（同组 `S4_V` 的 `taxon` 就带 `i`，属行尾断行处的切词疏漏）。
交付数据集的 `specimen_id` **以图版为准**取 `13ST9-1_i002`，`taxon` 作为上游标注内容未改；
`taxon_name` 已剥掉该尾串，不受影响。详见 `dataset/README.md`。

**登记为不适用**（写入 `coco_full.json` 的 `info.not_applicable`）：

- **内部骨骼 7 类**（`h_frame` / `internal_rod` / `stapia_outer` / `stapia_inner` / `columella` / `trabecula` / `patagium`）：门控条件 `illumination == transmitted_light`，而 Fig. S2–S5 是 SEM / 反射光图版，**内部骨骼不可见**。登记为 `not_applicable`，不是「标了 0 条」。
- **excluded 4 类**：`pore_opening` / `spine_projection` / `ogane_suzuki_discoid_terms` / `taxon_as_instance_class`，标签集 v1 设计中排除。

> ⚠️ **背/腹侧别未经 a-rod 验证。** `ventral_wing` / `dorsal_wing` 的分配用的是「D-side = 强烈外凸侧」（Xiao Supplement 4）的**弦偏差启发式**：先扣除翼，再比较两侧边缘相对弦的外凸量。这批图版上看不到 a-rod，所以侧别是**算法推测**，必须由专家复核。7 个面板（S2_N、S2_O、S3_S、S4_A、S4_K、S5_D、S5_F）两侧凸度接近，已标 `orientation_known=false`；其中 `S2_N` 是特写，`dorsal_side = null`。

---

## 3. 重要发现：标签集需要按科扩展

这是本次标注最有价值的产出。Xiao et al. 的 Supplement 4 给出了他们自己的术语表，与我们在论证文档里用的 **Albaillellidae（Albaillella 属）** 术语体系**不是一套**。

### 3.1 作者术语表（Supplement 4 原文摘录）

**整体形态（Overall view）**

| 缩写 | 术语 | 定义 |
|---|---|---|
| BA | Basal aperture | Opening on the distal part of the test |
| BA | Band | Projected band structure on the test |
| AC | Apical cone | Conical part from the tip of the test to the proximal part of the first inflated part of the test |
| BS | Basal skirt | The distal and final culmen that differs in shape from other culmina |
| PW | Posterior waist | The waist above the distal skirt |
| PA | Pseudoabdomen | One of inflated pseudoabdominal part |
| CM | Culmen（复 culmina） | Part of the pseudoabdomen and apical cone; segment-like inflated portion recognized by bounding constricted parts |
| CN | Crenella（复 crenellae） | Constricted part of the pseudoabdomen, apical cone, and boundaries that forms a divider between culmina |
| PPA | Pre-pseudoabdomen | A culmen that specifies the part below the pseudothorax |
| AR | Annular ridge | A significant ridge like a ring in the pre-pseudoabdomen（**新术语**） |
| PS | Pseudosegment | Inflated or globular structure of pseudoabdomen |
| PX | Pseudothorax | The first inflated part of the test from its tip |
| SW | Segmental waist | One of waist on pseudoabdomen（**新术语**） |
| SL | Wing-shoulder | Peripheral part on a wing |
| SN | Sinus | A vertical concave on a lateral side of the test, generally along the dorsal side of the pseudoabdomen |
| WG | Wing | A wing extended from the lateral side of the test |

**初始骨杆与相关结构**

IR（initial skeletal rod）、a-rod / i-rod / b-rod、TF（triangular frame）、SY（symmetry plane）、CV（caveal ribs）。

**定向与相应结构**

D-side（dorsal side）、V-side（ventral side）、D-Wing、V-Wing、AS（apertural spine/flap）、D-spine/flap、V-spine/flap。

### 3.2 与我们现有标签集的差异

| 我们的标签集（基于 Albaillellidae） | Xiao et al.（Follicucullidae） | 处理建议 |
|---|---|---|
| `shell` | test（整体） | 保留，语义一致 |
| `apical_portion` | **apical cone (AC)** | 同名不同界：我们的下界是"第一条横带/深沟"，作者的是"第一个膨大部的近端"。**需按科分别定义** |
| — | **pseudothorax (PX)** | **新增**：第一个膨大部 |
| — | **pseudoabdomen (PA)** | **新增**：假腹节 |
| — | **culmen (CM) / crenella (CN)** | **新增**：节状膨大部 / 缢缩分界（可选辅助类） |
| — | **basal skirt (BS)** | **新增**：基裙 |
| — | **posterior waist (PW)** | **新增**：后腰 |
| — | **pre-pseudoabdomen (PPA)** | **新增**（可选） |
| — | **sinus (SN)** | **新增**（可选）：侧面纵向凹 |
| — | **wing-shoulder (SL)** | **新增**（可选）：翼的外周部 |
| `ventral_wing` / `dorsal_wing` | **V-Wing / D-Wing** | 保留，但**侧别判定规则必须换**（见 §3.3） |
| `spine` | AS / D-spine / V-spine | 保留，`position` 取值改为 apertural / dorsal / ventral |
| `transverse_band` | Band (BA) | 保留 |
| `pore` | —（作者未列） | 保留为辅助类 |
| — | **annular ridge (AR) / segmental waist (SW)** | 作者新造术语，暂不引入 |

### 3.3 背/腹判定规则的冲突（必须处理）

| 来源 | 定义 |
|---|---|
| 我们的手册 §2.3（据 Ito et al. 2018, *Albaillella*） | 腹侧 = 翼更发达、更长、更粗的一侧 |
| Xiao et al. Supplement 4（Follicucullidae + Albaillellidae） | **D-side = 强烈向外弯曲的一侧**（a-rod 所在侧）；**V-side = 相对平直的一侧** |

两者**不矛盾但也不等价**：Kuwahara & Sakamoto (1992) 说 *Albaillella* "upper part of shell is curved strongly to the ventral side"（向腹侧弯曲），即腹侧是曲线的**凹侧**；Xiao 说 D-side 是"强烈**向外**弯曲的一侧"，即**凸侧**。若"向外弯曲"指凸侧，则两说一致（腹=凹，背=凸）；若指弯曲方向，则相反。

**结论**：在 S2–S5 上**以作者定义为准**，并在标注说明里写明映射：

```
Xiao D-side  → dorsal_wing / dorsal spine
Xiao V-side  → ventral_wing / ventral spine
判定依据：D-side = 强烈外凸侧（a-rod 侧）；V-side = 相对平直侧
```

**注意**：本次 6 个面板的人工标注**没有**分配腹/背侧别（翼只标为 `wing`），因为仅凭图像无法可靠判定 a-rod 所在侧。这是有意的保守处理。（全类别层 §2.4 已按弦偏差启发式赋予 `dorsal_side`，但同样**未经 a-rod 验证**，两者不可混用。）

---

## 4. 比例尺标定

每个面板的标尺**独立测量**（各面板放大倍数不同，标尺像素长度从 262 到 659 px 不等）。

| 图版 | 标尺中位长度 | 换算 |
|---|---|---|
| S2 | 318 px / 100 µm | 0.3145 µm/px |
| S3 | 373 px / 100 µm | 0.2681 µm/px |
| S4 | 313.5 px / 100 µm | 0.3190 µm/px |
| S5 | 438.5 px / 100 µm | 0.2281 µm/px |

**S2_N 的标定存在矛盾，需人工确认**：

- 图注写 "Scale bar equals 100 µm for all figures, **except from N (50 µm)**"；
- 按 50 µm 标定 → 0.0759 µm/px → N 的壳体宽 32 µm；
- 但 N 与 M 是**同一标本**（ST1-2_i026，正模），M 按 100 µm 标定得宽 62 µm；
- 若 N 的标尺实为 100 µm → N 宽 64 µm，与 M 吻合。

**建议**：S2_N 的 `pixel_size_um` 暂记为**不确定**，同时给出 0.0759（按图注 50 µm）与 0.0380（按 100 µm）两个候选值，由人工裁定后再用于绝对测量。

---

## 5. 产出文件

```
data/production/xiao2021/
├── coco_full.json                       # ★★ COCO 格式：88 图 / 1217 条标注 / 17 类（标签集 v1 全覆盖）
├── coco_reference.json                  # COCO 格式：88 图 / 153 条标注 / 10 类（6 面板人工层，旧命名）
├── coco_semantic_all.json               # COCO 格式：88 图 / 557 条标注 / 8 类（全图版语义分区）
├── coco_auto.json                       # 仅自动层（壳体轮廓 + 基口候选）
├── summary_auto.json                    # 逐面板元数据（bbox / 比例尺 / 像素尺寸 / 估计壳高壳宽）
├── scale_report.json                    # 四张图版的标尺标定
├── manual_layer.json                    # 6 个面板的人工分区定义（可复现）
├── full_stats.json                      # ★ 逐面板全类别结果（分区/翼/刺/孔/landmarks/派生量）
├── semantic_stats.json                  # 逐面板分区结果（类集合 / 面积 / closeup 标记）
├── semantic_verify.json                 # 逐面板互斥性与覆盖率校验
├── figS2-S5_reference_annotation.png    # ★ 参考标注总图（6 面板并排）
├── S2/ S3/ S4/ S5/
│   ├── S*_overlay.png                   # 自动层叠加图（全部标本轮廓）
│   └── panels/                          # 逐标本裁剪 + 掩膜
├── manual/                              # 6 个面板的人工标注图（含图例）
├── grid/                                # 6 个面板的网格定位图（人工层用）
├── semantic/
│   ├── montage_S2_1/2.png … S5_1/2.png  # ★ 88 面板分区校验拼图（8 张）
│   ├── full_montage_S2.png … S5.png     # ★ 全类别标注校验拼图（4 张）
│   └── S2/ S3/ S4/ S5/                  # 逐标本裁剪 + 分区叠加图（含图例）
├── aperture_audit/                      # ★ aperture 未检出面板的核查证据图（§6.3）
│   ├── audit8_filtered_A.png / _B.png    # 8 个「检出后被阈值过滤」面板的基部 6 倍特写
│   ├── audit22_notdetected_1.png / _2.png# 22 个「真缺」面板的基部净图
│   ├── audit_positive_controls.png       # 正样本对照：已检出的基口形态
│   └── audit30_all_bases.png             # 30 个面板的基部缩略总览
└── full/
    └── S2/ S3/ S4/ S5/
        └── S*_X_full.png                # ★ 逐面板全类别标注图（17 类，含图例）
scripts/
├── pipeline/
│   ├── xiao2021_full_annot.py           # ★ 按 标签集 v1 全类补标（可复现）
│   ├── x2017_xy2022_full_annot.py       # 肖异凡2022 + Xiao2017 管线
│   ├── x2017_lib.py                     # 面板掩膜提取库
│   └── mk_annot_montage.py              # 摘要拼图
├── legacy/
│   ├── xiao2021_annotate.py             # 自动层流水线
│   ├── xiao2021_manual.py               # 人工层渲染
│   ├── xiao2021_semantic_all.py         # 全图版本的六分区（可复现）
│   └── tmp_20261223/                    # 343 个 D:\tmp 历史过程脚本归档（路径原样保留）
├── audit/                                # 21 个审计/诊断脚本，全部可复跑（含 verify_dataset_metadata.py）
│   └── repro_coco_hash.py                # ★ COCO 产物逐字节可复现性比对
└── run_all_audit.py                      # 批量实跑 scripts/audit/ 下全部脚本
```

> **最终交付数据集见根目录 `dataset/`**：三批文献合并后的 COCO（711 面板 / 9 950 标注 / 17 类，
> `images[]` 带 15 个元数据字段）+ 711 张 8-bit 灰度面板图 + 逐图元数据平表 `metadata.csv`
> + 去版本号的标签集 + 按文献隔离的划分，详见 `dataset/README.md`。
> 本批 88 个面板的 `specimen_id` 来自 `data/interim/xiao2021_specimens.json`（图版说明逐字解析）。
> 本报告描述的 `data/production/xiao2021/` 是管线产出与核查证据，属过程数据。

**`coco_full.json` 的 17 个类别**（`coco_reference.json` 的 10 类是 6 面板人工层的旧命名，两套不是同一套，勿混用；其中 id 14–17 的作者术语分区**不在标签集 v1 中**，见 §2.4）：

| id | 名称 | 组 | 条数 | 命中面板 | 说明 |
|---|---|---|---|---|---|
| 1 | `shell` | core | 102 | 87 | 翼基部截断，与 `apical_portion`/翼/刺像素级不重叠；一面板可含多个碎块 |
| 2 | `apical_portion` | core | 88 | 87 | 下界 = 上半部最显著缢缩 `V_main`（[0.12,0.65]H 内 prominence 最大者）；**包含 `pseudothorax` 的区域** |
| 3 | `ventral_wing` | core | 23 | 23 | 基数 0-1；侧别为启发式推测，**未经 a-rod 验证** |
| 4 | `dorsal_wing` | core | 51 | 51 | 基数 0-1；侧别同上 |
| 5 | `spine` | core | 2 | 2（均在 S4） | 这批标本刺不发育，0–2 条是真实情况 |
| 6 | `aperture` | core | 57 | 57 | 主开口；**每面板的检出状态另见 `images[].aperture_status`**（57 annotated / 8 filtered_small / 22 not_detected） |
| 7 | `ignore_region` | core | 22 | 12 | 被壳体包围的大空洞 |
| 8 | `shell_boundary` | derived | 87 | 87 | H2 边界头用，壳体掩膜的 1–2 px 边界带；**RLE 导出** |
| 9 | `transverse_band` | aux | 106 | 87 | 窄带（6 px 高矩形，COCO 合法多边形） |
| 10 | `constriction` | aux | 99 | 74 | 窄带（6 px 高矩形） |
| 11 | `pore` | aux | 227 | 62 | 点/椭圆；**可能是孔，也可能是表面纹理/保存伪影** |
| 12 | `surface_hollow` | aux | 27 | 22 | 点/椭圆 |
| 13 | `caveal_rib` | aux | 12 | 11 | 折线；Follicucullidae 上罕见 |
| 14 | `pseudothorax` | 分区 | 68 | 68 | 作者术语；**⊂ `apical_portion`** |
| 15 | `posterior_waist` | 分区 | 43 | 40 | 作者术语；⊂ `shell` |
| 16 | `pseudoabdomen` | 分区 | 89 | 87 | 作者术语；⊂ `shell` |
| 17 | `basal_skirt` | 分区 | 114 | 87 | 作者术语；⊂ `shell` |

**landmarks P1–P6**：逐面板计算并写入 `images[].landmarks`（87/88；`S2_N` 为特写，不产出）。P1 壳顶、P4/P5 腹/背基端、P2/P3 外公切线切点、P6 垂足；另含 `P6_clamped`（截断到 P4-P5 线段）与 `P6_clamped_flag`，见 §2.4。

**派生量**：`A1` / `A2` / `A3` / `slimness` / `shell_height_px` / `shell_width_px` / `apical_angle` / `shell_curvature`，逐面板写入 `images[].derived`（87/88）。范围：`shell_height_px` 839–1580、`shell_width_px` 18–465、`slimness` 191.0–313.8。

**图像级属性 11 项**：逐面板写入 `images[].attributes`，取值分布见 §2.4。

**登记为不适用**：内部骨骼 7 类（门控 `illumination == transmitted_light`）与 excluded 4 类，写入 `coco_full.json` 的 `info.not_applicable`。

---

## 6. 置信度与限制（必读）

| 层 | 覆盖 | 置信度 | 说明 |
|---|---|---|---|
| `test_outline` | 88/88 | **高** | 亮底黑背景，阈值分割近乎精确；四张图版的字母分配已全部目视核对 |
| 比例尺标定 | 88/88 | 中–高 | 逐面板测量；S2_N 有矛盾（见 §4） |
| 语义分区（人工） | 6/88 | **低–中** | 边界为操作性定义，**需作者复核** |
| 语义分区（自动） | 87/88 | **低–中** | 算法生成，已逐面板校验互斥性与覆盖率；**不能直接当训练标签** |
| 小孔（S2_A） | 1 面板 | **低** | 7 个暗点按"小孔"标注，但也可能是保存伪影或表面纹饰 |
| **全类别标注（core）** | 87/88 | **中** | `shell` / `apical_portion` / `aperture` / `ignore_region` 由掩膜直接导出，几何可靠；**边界未经专家复核** |
| **全类别标注（aux）** | 87/88 | **低** | `pore` / `surface_hollow` / `caveal_rib` 依赖灰度阈值，与表面纹理、保存伪影不可分 |
| **全类别标注（分区）** | 87/88 | **低–中** | 作者术语的横向带，边界为操作性定义 |
| **翼的侧别** | 87 赋值 / 7 未知 | **低** | `dorsal_side` 是**弦偏差启发式**（D-side = 强烈外凸侧，Xiao Supplement 4），**未经 a-rod 验证** |
| landmarks P1–P6 | 87/88 | 中 | 由掩膜极值 + 外公切线计算，非人工点选 |
| 派生量 A1–A3 / slimness | 87/88 | 中 | 由 landmarks 计算；`S2_N` 无标尺，绝对量不可用 |
| 图像级属性 | 88/88 | 高（除侧别） | 分类单元、成像方式、比例尺为事实性字段；`dorsal_side` 见上 |
| 内部骨骼 7 类 | 0 | — | SEM / 反射光图版不可见，**登记为 `not_applicable`，不是「标了 0 条」** |

### 6.1 本轮独立核查发现并修掉的问题

对 `coco_full.json` 做了一次独立复核（不依赖生成脚本的自述），发现 4 个真实缺陷，均已修复并重跑：

| # | 缺陷 | 证据 | 修复后 |
|---|---|---|---|
| 1 | **翼的基数违反标签集** | `ventral_wing` 在 9 个面板（S2_B、S2_G、S3_J、S3_K、S3_U、S4_B、S4_C、S5_F、S5_M）各有 **2 个连通域**，而 schema 基数是 `0-1`。S5_F 更严重：两块相距 1000 px（y=508 与 y=1512），显然不是同一结构 | 同侧只保留最大连通域 → `ventral_wing` 31 → **23** 条，每面板 1 条 |
| 2 | **导出的多边形填掉了内洞** | 用 `RETR_EXTERNAL` 取外轮廓，`shell_boundary`（1–2 px 细带）被填成**整块壳体**：`shell_boundary` 的 `area` 与 `shell` 完全相同（928/928、111663/111663、151556/151556） | 含内洞的掩膜改用 **RLE** 导出；`shell_boundary` 的 `area` 现在是 2272/2124/2374（真正的带面积） |
| 3 | **多边形简化造成假重叠** | `approxPolyDP(eps=2.0)` 让核心类在栅格化后重叠 **2038 px**（掩膜本身是 0 重叠） | 改用未简化轮廓（`eps=0`）→ 核心类栅格化重叠 **0** |
| 4 | **`area` 口径不一致** | 多边形用 `cv2.contourArea`（穿过像素中心，比像素数小 1–9%），RLE 用像素数 | 一律改为**栅格化像素数** |

**核查通过的部分**（掩膜级，非多边形级）：

- 核心 5 类（`shell` / `apical_portion` / `ventral_wing` / `dorsal_wing` / `spine`）**像素级互斥，重叠 = 0**；
- 核心 5 类**完全覆盖**标本掩膜，未覆盖像素 = 0；
- 分区 4 类**完全覆盖 `shell`**，缺口 = 0（导出后残余 165 px，来自 <60 px 连通域的丢弃）；
- **翼的左右侧别逐组件核对**：80 个翼连通域，标错 **0** 个；
- 88 个面板的种名 + 标本号 + 正模/副模标记，逐条对照图版说明 p17–p20 原文，**87/88 逐字一致**，
  唯一不一致 `S4_W`（`taxon` 尾串漏 `i`，见 §2.4）——交付时 `specimen_id` 以图版为准；
- bbox 越界 0、分割点越界 0、属性取值非法 0。

**仍然存在的定义性问题**（不是 bug，但必须知道）：

1. **`pseudothorax` ⊂ `apical_portion`**（1,449,292 px，67 个面板）。两套定义的下界不同：v1 的 `apical_portion` 下界是「第一条横带」，作者的 `pseudothorax` 是「第一个膨大部」，前者包含后者。**这 4 个分区类不能与 core 类一起当互斥分割训练。**
2. **`apical_portion` 占壳高 15–60%**，S5 各面板最大（S5_G 57.6%、S5_F 53.4%、S5_C 49.7%）。这是 v1 定义的直接后果，不是检测错误——`V_main` 确实落在真实缢缩上（S5_F 的谷值 prominence = 0.144）。
3. **`S5_F` 的 `orientation_known=false`，但仍被赋了 `ventral_wing`**。这与手册 §2.3「`orientation_known=false` 时不得分配腹/背翼」冲突；批量层按「例外」处理（手册已加该条款），但这 7 个面板的翼侧别**不可用于统计**。

### 6.2 流程复核（步骤顺序与依赖）

`process()` 的实际执行顺序是：

```
find_wings(m) → find_spines(m, 排除翼) → 翼再排除刺 → dorsal_side(m, 去翼)
→ 翼按左右分侧（基数 0-1）→ 宽度剖面 → V_main / P_th / PW
→ apical_portion → shell → aperture → ignore_region
→ transverse_band / constriction → 分区 4 类 → caveal_rib → 暗斑 → landmarks
```

逐项复核结果：

| 步骤 | 复核 | 结论 |
|---|---|---|
| 翼 → 刺 → 翼 的互斥顺序 | 交换顺序重算，逐面板比对 | **稳定**：87 个面板的翼/刺像素数完全一致，顺序不影响结果 |
| `closeup` 阈值 h/w < 1.5 | 看 h/w 分布 | **干净**：S2_N = 1.33，次小的是 S3_I = 1.65，中间没有边界样本 |
| 翼按左右分侧用**全局**中线 | 与逐行中线比对 | 80 个翼连通域**全部一致**；但全局中线对强弯曲标本是脆弱设计（本批未触发） |
| **宽度剖面含翼** | 含翼 / 去翼 各算一遍 | **发现缺陷**：翼会抬高 `ws.max()`，压低其它谷值的 prominence。S5_E 因此找不到 [0.12,0.65]H 内的谷，`V_main` 退回兜底值 `0.30H` |
| landmarks 用**含翼**掩膜 | 逐个检查 P4/P5 是否落在翼像素上 | **9 个面板命中**（S2_T P5、S3_O P4、S4_B P5、S4_N P5、S5_C P4、S5_E P5、S5_F P4、S5_L P5、S5_M P4） |

**已修**：宽度剖面改为 `width_profile(m & ~wing & ~spine)`。修正后 S5_E 的 `V_main` 从兜底值 330（壳高 30%）变为 682（62%），`transverse_band` 204→206、`constriction` 102→99、`pseudothorax` 67→68、`basal_skirt` 115→114，总标注 1318→**1317**。

> **2026-12-23 v1.2 更正（本条上文数字为历史修复记录，已被下列更正取代）**：
> 折线类原先导出为 `[[x0,y,x1,y]]`（2 顶点、共线、零面积），在 `pycocotools` 的 `frPoly` 下是
> **非法多边形**；且同一谷值会同时产出横带与缢缩两条（**重复计数**），折线长度又取自含翼掩膜
> 而**横穿背翼**。现已全部修正：导出为 6 px 高的窄带矩形（4 顶点非共线）、缢缩优先占行去重、
> 线长改取壳壁掩膜。结果：`transverse_band` 206→**106**、`constriction` 99→**99**、
> 总标注 1317→**1217**（另有 `pore`/`surface_hollow` 坐标改为整数，area 漂移 103 条→**0**）。
> 全批退化多边形（2 顶点共线）**305 条 → 0**，`area` 与解码像素不一致 **103 条 → 0**，
> tb/con 同行重复 **99 条 → 0**，横带/缢缩与翼重叠 **0**。

> ⚠️ **S5_E 是这次修正的代价**：修正前 `V_main` 落在壳高 30%（锥体与宽体之间的「肩」），视觉上更像顶端部/前胸节的分界；修正后落在 62%（宽体中部的一处浅缢缩）。**两者都不理想**——宽度剖面的谷值检测找不到 30% 处那个「肩」（它是斜率变化，不是局部极小），所以 v1 字面定义的「第一条横带」在这类标本上**无法用谷值检测实现**。这是方法本身的局限，不是参数问题。

> ⚠️ **P4/P5 落在翼上是定义歧义，未改**：标签集写 P4 = "Ventral end of the basal part of the shell body (**primary part of the ventral flap**)"——「壳体基部」暗示不含褶，「褶的主要部分」暗示含褶。当前实现用含翼掩膜，因此这 9 个面板的 P4/P5 落在褶上，`shell_width_px` 会偏大。**需要作者裁定**：若应以壳体为准，改成 `landmarks(m & ~wing, dor)` 即可。

**流程层面仍然缺失的环节**：

1. **没有人工复核闭环**。整条流水线是单算法、单次运行，没有任何人工修正或双人标注；`info.status` 已标 `PROVISIONAL`。
2. **没有 inter-annotator agreement**。标签集 `protocol.targets` 要求 core Dice ≥ 0.90、α ≥ 0.85，但这批数据无法计算（只有一份标注）。
3. **没有外部测试集**。88 个面板全部来自同一篇文献（Xiao 2021），按文献隔离的外部验证集尚未建立。
4. **比例尺仍是逐面板独立标定**，S2_N 的 50/100 µm 矛盾未解决（见 §4）。
5. **`aperture` 只在底部 20% 内、且要求横截面分成 ≥2 段**。若开口是底缘的单一大缺口（不形成分段间的空隙），检不出。**已逐面板核实**（见 §6.3）：掩膜层 **65/87** 检出，导出层 **57/87**；未检出的 22 个经目视核对为**真缺**（基部封闭或基口朝下不可见），另 8 个是**检出后被导出阈值过滤**、不是漏检。

### 6.3 `aperture` 未检出面板的逐一核实

`aperture`（主开口）在 87 个可标注面板中的分布，**掩膜层 65 个检出，导出层 57 个**，差 8 个。三层口径分开看：

| 层 | 数量 | 含义 |
|---|---|---|
| `aperture_status = annotated` | **57** | 正常导出，有 `aperture` 标注 |
| `aperture_status = filtered_small` | **8** | **掩膜层检出**，但连通域 < 60 px 被导出阈值过滤 |
| `aperture_status = not_detected` | **22** | **掩膜层就没有**，经目视核对为真缺 |
| `aperture_status = not_applicable` | 1（`S2_N`） | 特写，整套标签集不适用 |

这 4 个状态已逐面板写入 `coco_full.json` 的 `images[].aperture_status` 与 `images[].aperture_px`，**下游必须读这个字段，不能靠「有没有 `aperture` 标注」反推**——「未标」在 30 个面板里含义不同：8 个是检出后被过滤，22 个是真缺。

**那 8 个（掩膜层检出、被阈值过滤）**：S2_H、S2_I、S3_I、S3_Q、S4_B、S4_O、S5_L、S5_O。

- 掩膜面积 10–87 px；对应连通域的 `cv2.contourArea` 为 4–56 px；
- **已导出的 57 个 `aperture`，最小的 `contourArea` 是 64 px、中位 705 px**；
- 阈值 60 恰好落在这两组之间的**自然间隙**上（被过滤的最大 56 < 60 ≤ 保留的最小 64）；
- 目视核对（`data/production/xiao2021/aperture_audit/audit8_filtered_A.png`、`audit8_filtered_B.png`，底缘 6 倍放大、红色为检出区）：这 8 处红色区都是**底缘 1 行高的细线**——底缘的毛刺/缺口，不是真正的基部开口。

**结论：阈值过滤是对的，不是漏检。** 这 8 个面板的基部边缘有轻微缺口，但不具备可辨认的基口形态。

**那 22 个（掩膜层就没有）**：S2_B、S2_J、S2_K、S2_O、S2_P、S2_U、S3_C、S3_E、S3_M、S3_P、S3_R、S4_A、S4_G、S4_J、S4_K、S4_M、S4_S、S4_V、S5_B、S5_I、S5_J、S5_N。

目视核对（`data/production/xiao2021/aperture_audit/audit22_notdetected_1.png` / `audit22_notdetected_2.png`，按标本掩膜抠净非标本像素后渲染基部 220 px），三种情形：

1. **基部收尖、轮廓闭合**（S2_K、S3_P、S4_S、S5_J、S4_V、S2_J、S4_M 等）：底行宽度只有 2–13 px（占图宽 0.5–6%），底缘是一条完整的弧线，没有开口。Longtanella 的基部本身就很窄，基口在这个视角下**朝下、背向观察者**，不可见。
2. **基部边缘破损/凹陷**（S4_G、S2_O、S3_E、S5_N、S5_I 等）：底缘有不规则的锯齿与缺口，SEM 下常见于保存破损或基裙残缺，**缺口形状不规则、位置在两侧而非中央**，与基口不同。
3. **基部平截或渐宽收口**（S3_R、S2_P、S5_B、S3_C、S4_A、S4_J、S2_U、S3_M、S2_B、S4_K）：底部中央最大空隙 10–53 px（占壳宽 0.062–0.185），远小于已检出组的 50 px / 0.382 中位数，不构成开口。（空隙最小的 S5_N 2 px、S4_S 6 px、S2_O 5 px 归入上两类。）

**量化对照**（底部 10% 内中央 80% 范围的最大空隙）：

| 组 | 空隙像素中位 | 占壳宽比中位 | 底部 12% 内最大分段数中位 |
|---|---|---|---|
| 已检出（65） | 50 px | 0.382 | 4 |
| 未检出（22） | 10 px | 0.090 | 3 |

两组的底缘宽度没有差别（`botw/W` 中位 0.026 vs 0.022），差别在**中央是否有一段真正敞开的空腔**。已检出组的基口在图上是明确的黑色凹口（见 `data/production/xiao2021/aperture_audit/audit_positive_controls.png`：S5_M 18,824 px、S3_U 10,228 px、S3_J 9,338 px、S3_O 8,544 px 都是成片的开口），未检出的 22 个没有这种形态。

**逐面板核实表**（30 个面板，`掩膜 px` = 掩膜层检出面积；`contourArea` = 导出时用于 `>= 60 px` 判定的多边形面积；`中央空隙` = 底部 10% 内中央 80% 范围的最大横向空隙；`底行宽` = 标本最低一行的宽度）：

| 面板 | 掩膜 px | contourArea | 中央空隙 px（占壳宽） | 底行宽（占图宽） | 判定 | 形态 |
|---|---|---|---|---|---|---|
| S2_B | 0 | 0 | 10 px（0.090） | 5 px（0.025） | 真缺（掩膜层就没有） | 基部平截/收口 |
| S2_H | 58 | 28 | 29 px（0.558） | 3 px（0.014） | 检出后被阈值过滤 |  |
| S2_I | 54 | 34 | 18 px（0.360） | 6 px（0.024） | 检出后被阈值过滤 |  |
| S2_J | 0 | 0 | 0 px（0.000） | 13 px（0.060） | 真缺（掩膜层就没有） | 基部收尖闭合 |
| S2_K | 0 | 0 | 0 px（0.000） | 2 px（0.009） | 真缺（掩膜层就没有） | 基部收尖闭合 |
| S2_O | 0 | 0 | 5 px（0.024） | 5 px（0.013） | 真缺（掩膜层就没有） | 基部收尖闭合 |
| S2_P | 0 | 0 | 29 px（0.181） | 6 px（0.021） | 真缺（掩膜层就没有） | 基部平截/收口 |
| S2_U | 0 | 0 | 14 px（0.130） | 31 px（0.096） | 真缺（掩膜层就没有） | 基部平截/收口 |
| S3_C | 0 | 0 | 27 px（0.140） | 11 px（0.034） | 真缺（掩膜层就没有） | 基部平截/收口 |
| S3_E | 0 | 0 | 10 px（0.179） | 8 px（0.021） | 真缺（掩膜层就没有） | 基部边缘破损 |
| S3_I | 87 | 56 | 37 px（0.154） | 11 px（0.021） | 检出后被阈值过滤 |  |
| S3_M | 0 | 0 | 5 px（0.098） | 11 px（0.028） | 真缺（掩膜层就没有） | 基部平截/收口 |
| S3_P | 0 | 0 | 13 px（0.091） | 3 px（0.007） | 真缺（掩膜层就没有） | 基部收尖闭合 |
| S3_Q | 63 | 40 | 40 px（0.187） | 10 px（0.025） | 检出后被阈值过滤 |  |
| S3_R | 0 | 0 | 53 px（0.185） | 8 px（0.022） | 真缺（掩膜层就没有） | 基部平截/收口 |
| S4_A | 0 | 0 | 13 px（0.062） | 5 px（0.016） | 真缺（掩膜层就没有） | 基部平截/收口 |
| S4_B | 30 | 18 | 48 px（0.159） | 18 px（0.049） | 检出后被阈值过滤 |  |
| S4_G | 0 | 0 | 41 px（0.155） | 8 px（0.023） | 真缺（掩膜层就没有） | 基部边缘破损 |
| S4_J | 0 | 0 | 10 px（0.048） | 8 px（0.026） | 真缺（掩膜层就没有） | 基部平截/收口 |
| S4_K | 0 | 0 | 10 px（0.031） | 5 px（0.012） | 真缺（掩膜层就没有） | 基部平截/收口 |
| S4_M | 0 | 0 | 0 px（0.000） | 8 px（0.024） | 真缺（掩膜层就没有） | 基部收尖闭合 |
| S4_O | 72 | 35 | 36 px（0.281） | 6 px（0.020） | 检出后被阈值过滤 |  |
| S4_S | 0 | 0 | 6 px（0.037） | 3 px（0.011） | 真缺（掩膜层就没有） | 基部收尖闭合 |
| S4_V | 0 | 0 | 0 px（0.000） | 5 px（0.022） | 真缺（掩膜层就没有） | 基部收尖闭合 |
| S5_B | 0 | 0 | 37 px（0.116） | 13 px（0.035） | 真缺（掩膜层就没有） | 基部平截/收口 |
| S5_I | 0 | 0 | 16 px（0.151） | 14 px（0.028） | 真缺（掩膜层就没有） | 基部边缘破损 |
| S5_J | 0 | 0 | 0 px（0.000） | 2 px（0.005） | 真缺（掩膜层就没有） | 基部收尖闭合 |
| S5_L | 10 | 4 | 21 px（0.189） | 19 px（0.046） | 检出后被阈值过滤 |  |
| S5_N | 0 | 0 | 2 px（0.154） | 11 px（0.025） | 真缺（掩膜层就没有） | 基部边缘破损 |
| S5_O | 57 | 36 | 19 px（0.422） | 26 px（0.055） | 检出后被阈值过滤 |  |

> ⚠️ **口径说明**：这里的「真缺」指的是**在这张 SEM 侧视图上不可见**，不代表标本解剖学上没有基口。Follicucullidae 的基口（BA）定义在远端，Longtanella 的基部又窄又向下，在侧视投影里往往被壳壁自身遮挡。要区分「本来就没有」与「有但被挡」，需要**底视（apical/basal view）或透射光图版**，这批图版没有。

**全类别标注（§2.4）的已知局限**：

1. **`pore` 的假阳性无法排除。** 判据是「小（< max(6, 0.012H)）、圆（circ ≥ 0.45）、深（对比度 ≥ max(13, 0.72×99.9 分位)）」。Albaillellaria 普遍 imperforate，这 227 个暗斑**更可能是表面纹理或保存伪影**，不能当作穿孔证据。另外，**椭圆超出裁剪边界的候选一律丢弃**（裁剪边界处的暗斑不是可测结构）：这条过滤让 `pore` 从 237 降到 227（命中面板 66 → 62）。
2. **`caveal_rib` 检出率极低（12 条 / 11 面板）。** 判据是纵向长条亮线（长宽比 ≥ 3.0、面积 ≥ max(120, 0.0008×壳面积)）。Follicucullidae 上壳肋本身罕见，SEM 图上又易被表面颗粒噪声淹没。
3. **`transverse_band` / `constriction` 在 COCO 里落成"窄带"，不是开放折线，更不是面。**
   - 手册 §5.1/§5.4 把这两类定义为**折线**（沿脊线画、不闭合），但 COCO 的 polygon 必须是闭合、
     非共线、>=3 顶点的多边形，**表达不了开放折线**。因此本项目的约定是：折线 → 沿脊线的窄带
     （`band_h = max(2, round(H×0.006))` px 高的矩形，4 顶点非共线），本批 6 px 高。
     旧写法 `[[x0,y,x1,y]]`（2 顶点、共线、零面积）是**非法 COCO 多边形**，已于 2026-12-23 全部修正。
   - **语义局限（未消除）**：二者都取自**宽度剖面的谷值**，即"壳体横向缩颈处"，
     而**不是**手册 §5.1 意义上的"成组出现的壳面横向纹理带"（手册明确"单条皱褶不算横带，需成组"）。
     本项目**未加"成组"门控**，也**未**换用横向纹理带检测器 —— 在本图版分辨率下横向纹理带
     与噪声不可分（与 §6 局限 4 的 `caveal_rib` 同理），换一个未经验证的检测器只是把一种噪声换成另一种。
     **因此：`transverse_band` 的条数不能当作"壳面横带数"的可靠估计**，只能当作"显著缩颈处"的标记。
   - **重复计数已修**：缢缩（深谷）优先占行，横带只保留未被缢缩占用的行（修前 99/99 条 constriction
     全部与 transverse_band 同行，100% 重复）。
4. **`shell` 与 `apical_portion` 的分界依赖 `V_main`（上半部最显著缢缩）。** 缢缩不明显时，分界会漂移几个百分点壳高。
5. **`apical_portion` 的下界实现为「上半部最显著缢缩 `V_main`」，不是标签集 v1 字面写的「第一条横带」。** 逐面板比对：**70/87 个面板两者一致，17 个不一致**。不一致的原因是 `transverse_band` 用 prominence ≥ 0.030 取谷，而 `V_main` 用 prominence ≥ 0.07 且限制在 [0.12,0.65]H 内取最显著者。**没有改成字面规则**，因为字面规则会给出明显错误的结果：S5_A 的第一条带在 y=942（壳高 85%），按字面规则 `apical_portion` 会占壳高 85%。这是**对 v1 定义的有意偏离**，需要作者确认。
6. **`spine` 只有 2 条，且都在 S4。** 已逐面板核对：这批标本刺确实不发育，0–2 条是真实情况，不是漏检；但「突出部分长宽比 > 3.5」的判据对**短粗刺**不敏感。
7. **`dorsal_bulge` 恒为 `true`（87/87）。** 因为侧别就是按「外凸侧 = 背侧」定义的，该属性在此图版上**没有区分度**，不能用来验证侧别。
8. **`S2_N` 是特写（h/w = 1.33），整套标签集不适用**：0 条标注、无 landmarks、无派生量、`dorsal_side = null`；它的 `pixel_size_um` 仍记为不确定（见 §4）。

**自动语义分区的已知局限**（§2.3 那一层，与上面分开看）：

1. `S2_N` 是特写（h/w = 1.33），横向分区模型不适用，未产出任何类；
2. `wing` 依赖"外轮廓相对平滑基线的外凸"，对壳体表面的颗粒状起伏敏感；已用"填洞外轮廓 + 最小高度/面积 + solidity"三重过滤，但仍可能漏检平缓的翼、或把较大的表面凸起误判为翼；
3. `basal_aperture` 只认"底部 20% 内、横截面分段间的贯通空隙"。若基口被沉积物填满、或开口朝下不可见，则检不出；
4. `ignore_region` 只认**被壳体包围**的空洞（`binary_fill_holes`）。与外界连通的破损、缺口不会标出；阈值 `max(350 px, 0.35% 壳面积)`，更小的孔洞不标；
5. `posterior_waist` 只在检出缢缩时产出（40/87），未检出的标本不伪造该类；
6. 横向带的边界由宽度剖面的峰谷决定，与作者目视判定的边界可能相差几个百分点壳高。

**明确未完成**：

1. `culmen` / `crenella` / `sinus` / `wing-shoulder` / `annular ridge` / `pseudosegment` / `pre-pseudoabdomen` 等作者术语未标注（`sinus` / `wing-shoulder` 已在 §7 建议补入标签集）；
2. 绝对测量值（壳高/壳宽）仅由 landmarks / bbox 推算，未做透视校正；
3. 自动层与全类别标注**均未经作者或领域专家复核**；
4. 6 个面板的人工层与 87 个面板的自动层**不是同一套边界定义**，不能直接合并统计。

---

## 7. 对 RadioSegNet 标签集的三条修改建议

1. **增加"科条件"层**：Albaillellidae（Albaillella）与 Follicucullidae（Longtanella）的形态术语不同构。建议把 `apical_cone` / `pseudothorax` / `pseudoabdomen` / `basal_skirt` / `posterior_waist` 作为 **Follicucullidae 分支**的类，`apical_portion` / `cavea` / `stapia` 作为 **Albaillellidae 分支**的类，由 `taxon` 属性门控。

2. **背/腹判定规则改为双轨**：在标注手册中写明两种定义及其适用类群，并要求在 `orientation_known=false` 时**不分配侧别**。本次 6 面板人工层按此执行（翼只标 `wing`）；87 面板全类别层则按弦偏差启发式赋了 `dorsal_side` 并标出 7 个 `orientation_known=false` 的面板，**两者不可混用**。

3. **补入 `sinus` 与 `wing-shoulder` 为可选辅助类**：二者在 Follicucullidae 的种级鉴定中有用（Xiao et al. 用 sinus 区分种），但出现率低，宜作辅助类而非核心类。

---

## 8. 下一步建议

- 若要把这批图版用作训练数据：先由作者或领域专家复核 6 个面板的人工分区边界，再复核 87 个面板的全类别标注（重点：`pore` 的真假、`dorsal_side` 的侧别、`shell`/`apical_portion` 的分界）；
- 若要用作**标注手册的示例图版**：建议只发布 `test_outline` / `shell` 层（自动、可靠、无版权争议的自制叠加图），语义层作为"待复核示例"另附；
- 图版 S2–S5 来自已发表文献，**仅限内部使用，不得随数据集公开**。
