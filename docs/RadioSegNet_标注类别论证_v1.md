# RadioSegNet 标注类别论证

**版本** v1 · **项目** RadioSegNet · **日期** 2026-12-22
**语料** `D:\数据集\PDF_Radiolaria`（>1000 篇 PDF；本轮精读 15 篇、定向核对 4 篇，清单见附录 A）
**结论状态** 类别清单已可冻结用于试标；第 11 节列出的 4 项待定项需在正式标注前定稿。

---

## 0. 结论先行

RadioSegNet 需要：

| 层 | 数量 | 内容 |
|---|---|---|
| 核心实例类 | **7** | `shell`、`apical_portion`、`ventral_wing`、`dorsal_wing`、`spine`、`aperture`、`ignore_region` |
| 辅助实例类 | **5** | `transverse_band`、`surface_hollow`、`caveal_rib`、`constriction`、`pore` |
| 内部结构类（仅透射光/薄片） | **7** | `h_frame`、`internal_rod`、`stapia_outer`、`stapia_inner`、`columella`、`trabecula`、`patagium` |
| 图像级属性 | **16** | `view`、`specimen_state`、`preservation`、`dimorphism_type`、`illumination`、`scale_bar_present`、`pixel_size_um`、`taxon`、`orientation_known`、`dorsal_side`、`dorsal_bulge`（`dorsal_side` 为 v1 实现时补入，见 Xiao 2021 Fig. S2–S5 标注）、`morphotype`、`perforation`、`pore_status`（v1.2 新增）、`panel_split_status`、`annotation_valid`（v1.3 新增） |
| 测量 landmark | **6** | P1–P6（Ito et al. 2018 体系，兼容 Kuwahara 体系） |
| 派生量（自动生成，不人工标） | **6** | `shell_boundary`、`apical_angle`、`shell_curvature`、`slimness`、`shell_height_px`、`shell_width_px`（Ito 体系；实现键名带 `_px` 后缀，与 Kuwahara 的 W2 不是同一个量） |

**三条最关键的否定结论**（直接否掉上一版计划里的两个类）：

1. **不设 `pore_opening` 核心类。** Albaillellaria 壳体普遍 imperforate：Kuwahara & Sakamoto (1992) 的种级描述反复写 "Imperforate, slightly flattened conical shell having a ventral wing"；Aitchison (1993) 写 "Large imperforate, conical, non-crenulated, lamellar shell"，并明确 "Lamellar shell **rarely** with small pores developed on it"；Ito et al. (2018) 记录壳面多数 imperforate、孔少且多在翼基。把孔做成核心类，会让绝大多数图像退化为全负样本，同时把"翼基小孔 / 保存孔洞 / 电镜噪点"混为一谈，标签噪声极高。
2. **不设 `spine_projection`。** "projection" 是二维投影概念，端视的翼、侧视的杆、折断的棘残端在图上无法区分。文献里可稳定识别的是**棘本身**及其**位置**（apical / dorsal / ventral / apertural-marginal），因此用 `spine` 实例 + `position` 属性。
3. **不把 `wing` 与 `spine` 合并。** Won (1991) 的谱系论证正建立在"穿孔的翼状突起 → 棘状突起"的形态转变上（A. perforata perforata 的 "perforated outer stapia with two wing-like projections" → A. indensis 的 "spine-like projections"）。二者在系统学上不同源、形态上可分辨，合并会毁掉这个信号。

---

## 1. 论证方法

1. 从 `D:\数据集\PDF_Radiolaria` 按文件名与主题筛出 Albaillellaria 专文与放射虫形态学/测量学方法文，共 28 篇提取全文文本（`data/interim/rad_text/rad_00.txt`–`rad_27.txt`）。
2. 精读其中 15 篇的形态描述、种级诊断、测量方法与图版说明，逐条摘录术语与定义（不依赖机器翻译术语，俄文/日文文献仅作旁证）。
3. 把术语归并为"可被标注员在单张 SEM 图上稳定判定"的候选类别，再按四条判据筛除：
   - **可判定性**：是否能在不切开标本的前提下从表面 SEM 判定；
   - **出现率**：是否在同层位、同保存方式的大多数标本上出现；
   - **测量必要性**：是否为某个已发表测量量的边界所必需；
   - **系统学信息量**：是否承载分类/谱系信息（而非保存伪影）。
4. 对每条保留类别，回落到至少 2 篇独立文献的原文依据。

> **证据强度声明**：本论证是**定性**的。第 4 节的"频率"列是依据已读 15 篇文献中该类被提及的普遍程度给出的高/中/低判断，**不是**定量普查。正式标注前建议对 30–50 张真实图像做一次出现率抽检来校准（见第 9 节）。

---

## 2. 从文献到类别的五条硬约束

### 2.1 壳体是一个连续体，不是"壳 + 孔"

所有已读文献都把 Albaillellaria 的骨骼描述为**连续硅质壳壁**（cavea / lamellar shell / conical shell / outer stapia），而不是网格壳。Holdsworth (1969) 的 "lattice shell" 与 Kozur (1981) 的 "columellae/arches" 描述的是**透射光下**可见的内部构造，不是表面 SEM 的形貌。因此：

- 表面 SEM 任务里，壳体必须是**一个连通的实例**，不能按"节段/带"切碎；
- 内部构造（H-frame、columella、trabecula）**不得**作为表面 SEM 的核心类，否则标注员只能靠猜。

### 2.2 Albaillellaria 多数 imperforate → 孔不能做核心类

- Kuwahara & Sakamoto (1992)：多个种的描述以 "Imperforate, ... conical shell having a ventral wing" 开头。
- Aitchison (1993)："Large **imperforate**, conical, non-crenulated, lamellar shell"；"Lamellar shell **rarely** with small pores"。
- Ito et al. (2018)：壳面多数 imperforate，孔少且多在翼基。
- 例外确实存在：Won (1991) 的 *A. perforata perforata* 有 "perforated outer stapia"，而 *A. indensis* 的 "outer stapia is imperforated"；Kozur (1981) 记录背远端大孔与孔环。

结论：孔是**类群特异 + 局部 + 稀少**的结构 → 降为辅助类 `pore`，且必须带 `present/absent` 的显式负标签（否则模型无法学到"此处无孔"）。

### 2.3 翼与棘是两种不同结构

| 特征 | 翼 wing | 棘 spine |
|---|---|---|
| 形态 | 扁、宽、膜状/板状突起 | 细长、锥形/管状/刀片状 |
| 位置 | 壳壁基部两侧，腹侧更发达 | 顶端、背侧、腹侧、口缘 |
| 与壳壁关系 | 连续、宽基底 | 窄基底，常为杆的延伸 |
| 文献 | Kuwahara (1992) "ventral wing"；Sun & Xia (2003) "one ventral wing"；Guex et al. (2014) "a ventral wing protrudes from near the last transverse band" | Won (1991) dorsal/ventral spine、apical spine；Ito et al. (2018) ventral/dorsal spines；Aitchison (1993) "Five thorn-shaped rod extensions"；Kuwahara (1992) "small blade-like spines" |

且 Won (1991) 明确指出：背棘"straddles the boundary between cavea and outer stapia"，即**棘跨在壳壁分界上**——这进一步说明棘必须独立于壳体实例标注，否则无法表达它与壳的关系。

### 2.4 顶端部必须独立，因为它是测量基准

Ito et al. (2018) 的测量体系以顶端部为基准：P1 = 顶端部顶点；P2/P3 是平行于 P1–P4、P1–P5 的两条外公切线在腹/背侧的切点；P6 是 P1 向 P4–P5 作垂线的垂足。Kuwahara & Sakamoto (1992) 的 LA = "length of apical part from shell apex to the proximal part of wing"。

如果 `apical_portion` 不单独标注，P1–P3 与 LA 都无法从掩膜导出，只能靠人工点标——而人工点标的重复性远低于掩膜导出的边界。**因此 `apical_portion` 是核心类，不是可选类。**

### 2.5 内部骨骼只在透射光/薄片下可见

Kuwahara & Sakamoto (1992) 的 HS 定义是 "height of shell **excluding H-frame**"；Won (1991) 的 "inner stapia"、两根 "rods"、"trabeculae"；Holdsworth (1969) 的 H-frame / columellae / trabeculae；Aitchison (1993) 的 "Triangular frame with a.t. ... b.t. ... i.t."；Afanasieva (2007) 的 internal framework（hollow sphere / hemisphere / isometric polyhedron）与 "main spines are direct continuations of the rays of the internal framework"。

这些结构在表面 SEM 上不可见。若强行标注，标注员只能猜，且会把壳壁的皱褶误判为内部杆。→ 归入"内部结构类"，**仅在透射光/薄片图像上标注**，由 `illumination` 属性门控。

---

## 3. 标注类别总表

### 3.1 核心实例类（7）——必须标，进入主损失

| # | 标签 | 中文名 | 实例基数 | 定义 | 边界规则 |
|---|---|---|---|---|---|
| C1 | `shell` | 壳体/壳壁 | 1/标本 | 连续硅质壳壁，含 cavea 与 outer stapia，**不含**翼、棘、内部杆 | 沿壳壁外缘；与翼交界处按 7.3 规则切分 |
| C2 | `apical_portion` | 顶端部/顶锥 | 1/标本 | 壳顶至第一条横带（或翼基）之间的锥形段 | 下界 = 第一条横带/翼基连线；与 `shell` 不重叠（`shell` 为剩余部分） |
| C3 | `ventral_wing` | 腹翼 | 0–1 | 腹侧扁板状突起 | 宽基底处与壳壁分界；不含棘 |
| C4 | `dorsal_wing` | 背翼/背褶 | 0–1 | 背侧扁板状突起或背膨（dorsal bulge/flap） | 同上；背膨无独立边缘时按 7.3 记为"无背翼 + 表面属性" |
| C5 | `spine` | 棘 | 0–N | 细长突起（顶端棘、背棘、腹棘、口缘棘、管状棘、刀片状棘） | 基部窄、与壳壁/杆连续；**不参与壳体测量** |
| C6 | `aperture` | 主开口 | 0–2 | 壳基部/远端的主开口（basal aperture / pylome / 大型亚椭圆开口） | 开口内缘；含孔缘 |
| C7 | `ignore_region` | 忽略区 | 0–N | 胶结物、裂隙、污染、重叠标本、缺失区、比例尺、标尺文字 | 覆盖上述像素；不计入任何指标 |

**`spine` 的 `position` 属性**（必填，单选）：`apical` | `dorsal` | `ventral` | `lateral` | `apertural_marginal` | `unknown`。
**`spine` 的 `form` 属性**（可选）：`needle` | `blade` | `tube` | `thorn` | `rudimentary`。

### 3.2 辅助实例类（5）——出现才标，进入辅助损失

| # | 标签 | 中文名 | 标注类型 | 定义 | 文献依据 |
|---|---|---|---|---|---|
| A1 | `transverse_band` | 横带/环带 | **折线**（非多边形） | 壳面横向环带/沟 | Kuwahara (1992) "remarkable transverse bands"；Sun & Xia (2003) "5–7 conspicuous transverse bands"；Guex et al. (2014) "six narrow transverse bands"；Won (1991) "clear oblique bandings"；Takemura (1999) "rings and furrows" |
| A2 | `surface_hollow` | 壳面凹坑 | 点/椭圆 | 壳面小凹坑（dimple-like depression / hollow） | Kuwahara (1992) "Two or three dimple-like depressions on dorsal surface"；Sun & Xia (2003) "two rows of hollows"；Guex et al. (2014) "dimple-like holes" |
| A3 | `caveal_rib` | 壳肋 | 折线 | 壳面斜向肋 | Aitchison (1993) "Several pairs of caveal ribs, obliquely arranged"；Holdsworth (1969) caveal ribs |
| A4 | `constriction` | 缢缩/节 | 折线 | 壳壁横向缢缩或节 | Kozur (1981) segments/constrictions；Won (1991) "Segmentansatze"（节原基）；Holdsworth (1969) segments |
| A5 | `pore` | 小孔 | 点/椭圆 | 壳面小孔（**非**主开口） | Aitchison (1993) "rarely with small pores"；Ito et al. (2018) 孔少、多在翼基；Won (1991) *A. perforata* 穿孔 outer stapia；Kozur (1981) 背远端大孔与孔环 |

`pore` 必带 `pore_diameter_um`（可空）与 `present=false` 的显式负标签机制。

### 3.3 内部结构类（7）——仅 `illumination=transmitted_light` 时标注

`h_frame`、`internal_rod`、`stapia_outer`、`stapia_inner`、`columella`、`trabecula`、`patagium`。

依据：Kuwahara (1992) H-frame + internal rods；Won (1991) inner/outer stapia + rods + trabeculae；Holdsworth (1969) H-frame/columellae/trabeculae；Aitchison (1993) triangular frame (a.t./b.t./i.t.) + "Robust patagium"；Afanasieva (2007) internal framework 三型。

### 3.4 图像级属性（16）——多标签/单选混合

| 属性 | 取值 | 用途 |
|---|---|---|
| `view` | lateral / dorsal / ventral / apical / oblique / unknown | 域标签；跨视角泛化 |
| `specimen_state` | complete / partial / ambiguous | Ito (2018) 明确区分 well-preserved 与 partially broken |
| `preservation` | good / moderate / poor | Won (1991) 提到 "very poor state of preservation" 影响鉴定 |
| `dimorphism_type` | normal / swollen / unknown | Ito et al. (2018) 核心表型 |
| `illumination` | SEM / transmitted_light / optical / micro_xct | 门控内部结构类 |
| `scale_bar_present` | true / false | 测量可行性门控 |
| `pixel_size_um` | 浮点，µm/px | 绝对测量 |
| `taxon` | 受控词表，属级（Albaillella / Follicucullus / Longtanella / Neoalbaillella / Pseudoalbaillella / other） | 分层评估；种名+标本号另存自由文本字段 |
| `orientation_known` | true / false | 决定翼的腹/背归属是否可信 |
| `dorsal_side` | L / R / null | 背侧所在侧；由弦偏差启发式给出，**未经 a-rod 验证**；`orientation_known=false` 时置 null |
| `dorsal_bulge` | true / false | 背膨无独立边缘时的替代表达（对应待定项 #3） |
| `morphotype` | albaillellaria / latentifistularia / polycystinea / spumellaria / unclassified | v1.2 起按**目**分组（依肖异凡 2022 博士论文系统分类章），门控 Albaillellaria 专属类 |
| `perforation` | imperforate / porous_distal / perforate / unknown | v1.2 穿孔性；`imperforate`（目 Albaillellaria）不产 `pore`，改记 `pore_status` |
| `pore_status` | annotated / imperforate_by_taxon / absent / unresolved_at_resolution | v1.2 `pore` 的显式负标签；`unresolved_at_resolution` = 有点状暗斑但低于可分辨阈值 |
| `panel_split_status` | ok / verified_wrong_mask | v1.3 面板切分状态；`verified_wrong_mask` = 掩膜抓到的是非目标结构，该面板不得进入训练集 |
| `annotation_valid` | true / false | v1.3；`panel_split_status != ok` 时为 false，标注仅作存档 |

### 3.5 测量 landmark（6 个点，非分割）

P1–P6，定义**逐字采用** Ito et al. (2018)：

- **P1**：顶端部顶点；
- **P2 / P3**：平行于 P1–P4、P1–P5 的两条外公切线在腹侧/背侧的切点（**棘不参与切线**）；
- **P4**：壳体基部的腹端（= 腹褶原始部）；
- **P5**：壳体基部的背端（= 背褶原始部）；
- **P6**：P1 向 P4–P5 作垂线的垂足。

派生量：`A1` = ∠(P1–P2, P1–P3)；`A2` = ∠(P2–P1, P2–P4)；`A3` = ∠(P3–P1, P3–P5)；**`slimness` = A2 + A3 − A1**（越大越瘦，越小越膨大）；`shell_height_px` = |P1–P6|；`shell_width_px` = |P4–P5|。

**与 Kuwahara 体系的兼容规则**（必须写进手册，否则两套文献数据不可合并）：

| Kuwahara & Sakamoto (1992) | 对应 P 点/规则 |
|---|---|
| HS = height of shell excluding H-frame | = P1–P6 |
| LA = shell apex → 翼近端 | = P1–P2/P3 之间的横向分界（即 `apical_portion` 下界） |
| LW = 翼近端 → aperture | = `apical_portion` 下界 → `aperture` 中心 |
| W1 = 翼近端处壳宽 | = 在 LA 下界处的横向宽度 |
| W2 = 翼近端下方壳宽 | = 在 LA 下界略下方的横向宽度 |
| W3 = 近 aperture 处壳宽 | = 在 LW 末端处的横向宽度 |
| AA = 顶端部弯曲角 | = 顶端部中心线在 P1 处的切线偏角 |

> **风险提示**：Ito 的 `shell_width`（实现键名 `shell_width_px`） = P4–P5（腹端—背端），Kuwahara 的 W2 = "width of shell under proximal part of wing"。二者**不是同一个量**。合并数据时必须显式重命名，禁止混用 `width` 这一列名。

### 3.6 派生量（自动生成，不人工标注）

- `shell_boundary`：由 `shell` 掩膜轮廓生成（1–2 px 带），用于边界感知损失与 IoU 边界指标；
- `apical_angle`、`slimness`、`shell_height_px`、`shell_width_px`：由 P1–P6 计算；
- `shell_curvature`：由顶端部中心线拟合（对应 Kuwahara AA 与 Guex et al. 2014 的"increasing curvature"）。

### 3.7 明确排除

| 排除项 | 理由 |
|---|---|
| `pore_opening` 作为核心类 | 见 2.2；Albaillellaria 普遍 imperforate |
| `spine_projection` | 见 2.3；二维投影概念不可判定 |
| 把 wing/spine/apical_portion 塞进互斥 Softmax 单头 | 见 6；它们是不同层级（壳体分段 vs 突起），需多任务头 |
| Ogane & Suzuki (2006) 的盘状放射虫术语（disk / spongy framework / pore vesicle / margarita / palea / hoop / keel / radial spine） | 该文术语体系针对**盘状**放射虫，与 Albaillellaria 的锥形/管状壳不同构，直接套用会产生系统性错标 |
| 把 taxon 做成实例类 | 分类是图像级/标本级属性，不是像素级结构 |
| 把保存伪影（裂纹、气泡、镀膜剥落）做成语义类 | 归入 `ignore_region`，不单独建类 |

---

## 4. 逐类文献依据与出现频率

| 类别 | 关键原文依据 | 已读文献支持 | 频率 |
|---|---|---|---|
| `shell` | "Imperforate, slightly flattened conical shell having a ventral wing"（Kuwahara 1992）；"Large imperforate, conical, non-crenulated, lamellar shell"（Aitchison 1993）；"conical shell"（Sun & Xia 2003；Guex 2014） | Kuwahara 1992、Aitchison 1993、Sun & Xia 2003、Guex 2014、Ito 2018、Won 1991、Kozur 1981、Holdsworth 1969、Takemura 1999 | **高**（≈100%） |
| `apical_portion` | "apical portion"（Ito 2018，P1 定义）；"Apicalkegel"（Kozur 1981）；"apical cone"（Takemura 1999，"length of apical cone, 130–180 µm"）；LA（Kuwahara 1992） | Ito 2018、Kozur 1981、Takemura 1999、Kuwahara 1992、Guex 2014 | **高**（≈100%） |
| `ventral_wing` | "one ventral wing"（Sun & Xia 2003）；"a ventral wing protrudes from near the last transverse band"（Guex 2014）；"ventral wing"（Kuwahara 1992；Won 1991） | 上述 + Ito 2018 + Takemura 1999 | **高**（Albaillella 属几乎普遍；其他属不定） |
| `dorsal_wing` | "Posterior wing (a.p.) more strongly developed"（Aitchison 1993）；"dorsal flap"（Ito 2018；Takemura 1999）；"dorsal bulge"（Sun & Xia 2003；Guex 2014）；"dorsal cavea wing"（Won 1991） | Aitchison 1993、Ito 2018、Takemura 1999、Sun & Xia 2003、Guex 2014、Won 1991 | **中**（形态变异大，常退化） |
| `spine` | "dorsal spine ... straddles the boundary between cavea and outer stapia"（Won 1991）；"ventral and dorsal spines were not used to draw the external tangents"（Ito 2018）；"Five thorn-shaped rod extensions"、"Marginal spines around apertural margin"（Aitchison 1993）；"small blade-like spines"（Kuwahara 1992）；"dorsal/ventral side spines"（Kozur 1981） | 上述 + Takemura 1999 | **中–高**（存在但数量/发育度种间差异极大） |
| `aperture` | "Large, oblate basal aperture"（Aitchison 1993）；"small aperture under the ventral wing"（Kuwahara 1992）；"aperture"（Sun & Xia 2003）；"Two apertures present on the lower part"（Takemura 1999）；"pylome margin"（Won 1991） | 上述全部 | **高**（≈100%，但可能为 1 或 2 个） |
| `ignore_region` | Won (1991) "very poor state of preservation"；Ito (2018) partially broken specimens | — | **高**（实际标注必需） |
| `transverse_band` | "remarkable transverse bands"（Kuwahara 1992）；"5–7 conspicuous transverse bands"（Sun & Xia 2003）；"six narrow transverse bands"（Guex 2014）；"clear oblique bandings"（Won 1991）；"rings and furrows"（Takemura 1999） | 上述全部 | **中–高**（部分种平滑无带） |
| `surface_hollow` | "Two or three dimple-like depressions on dorsal surface"（Kuwahara 1992）；"two rows of hollows"（Sun & Xia 2003）；"dimple-like holes"（Guex 2014） | Kuwahara 1992、Sun & Xia 2003、Guex 2014 | **中** |
| `caveal_rib` | "Several pairs of caveal ribs, obliquely arranged"（Aitchison 1993）；caveal ribs（Holdsworth 1969） | Aitchison 1993、Holdsworth 1969 | **低–中**（常被壳面覆盖，"indistinct but traceable"） |
| `constriction` | segments/constrictions（Kozur 1981；Holdsworth 1969）；"Segmentansatze"（Won 1991） | Kozur 1981、Holdsworth 1969、Won 1991 | **低–中** |
| `pore` | "rarely with small pores"（Aitchison 1993）；孔少且多在翼基（Ito 2018）；perforated outer stapia（Won 1991）；背远端大孔与孔环（Kozur 1981） | Aitchison 1993、Ito 2018、Won 1991、Kozur 1981 | **低**（类群特异） |
| 内部结构 7 类 | H-frame/internal rods（Kuwahara 1992）；inner/outer stapia、rods、trabeculae（Won 1991）；H-frame/columellae/trabeculae（Holdsworth 1969）；triangular frame + patagium（Aitchison 1993）；internal framework 三型（Afanasieva 2007） | 上述全部 | 仅透射光 |

---

## 5. 为什么不是 `pore_opening` / `spine_projection`

### 5.1 `pore_opening`

三个独立理由：

1. **基率问题**：在 imperforate 类群里，该类的先验概率接近 0。以 1000 张图计，可能只有几十张有孔 → 模型学到的只能是"背景"，反而污染 `shell` 的边界。
2. **粒度问题**：`pore_opening` 把"主开口"和"小孔"混为一谈。Aitchison (1993) 的 "Large, oblate basal aperture" 与 "rarely with small pores" 是两个尺度差一个数量级的结构，在 100 µm 尺度图像上前者占几十个像素、后者占几个像素。
3. **文献不支持"opening"这一措辞**：Albaillellaria 文献用 aperture / pylome / pore，不用 opening。命名应与文献对齐，否则后续做文献-标注对齐（如从描述文本自动抽测量）时无法映射。

**替代方案**：`aperture`（核心）+ `pore`（辅助，带直径与显式负标签）。

### 5.2 `spine_projection`

1. **不可判定**：端视的棘是一个点/小圆，侧视的翼是一条带，折断的棘是一个残端。三者投影相似，标注员无法稳定区分。
2. **信息丢失**：投影丢失了"棘—壳"的拓扑关系，而 Won (1991) 的谱系论证恰恰依赖"背棘跨在 cavea 与 outer stapia 的分界上"这一关系。
3. **与测量冲突**：Ito et al. (2018) 明确"棘不参与外公切线"，即棘必须被识别并**排除**在壳体测量之外。若只标投影，无法可靠排除。

**替代方案**：`spine` 实例 + `position`/`form` 属性；测量时按 `position` 过滤。

---

## 6. 与 RadioSegNet 四个任务头的对应

| 任务头 | 输出 | 类别 | 损失 | 说明 |
|---|---|---|---|---|
| H1 实例分割（表面） | 掩膜 | C1–C7 + A1–A5 | Dice + CE（核心类加权）+ focal（`pore`/`dorsal_wing` 类别不平衡） | 主终点 |
| H2 边界感知 | 边缘带 | `shell_boundary`（派生） | boundary-aware loss（如 Dice on eroded/dilated 差集） | 形态测量精度直接依赖边界 |
| H3 测量 landmark | 6 个热图/坐标 | P1–P6 | Wing loss / 高斯热图 + 坐标回归 | 输出 HS/LA/LW/AA/slimness |
| H4 图像级属性 | 向量 | 9 个属性 | BCE（多标签）/ CE（单选） | 作为条件输入或辅助输出 |

**为什么不能塞进一个互斥 Softmax**：`apical_portion` 与 `shell` 是**同一壳体的两个分段**（空间互斥但语义同层），而 `spine`/`wing` 是**附着在壳体上的突起**（空间可重叠、语义不同层）。互斥头会强制模型在"这是壳还是棘"上做二选一，而正确标注是"棘覆盖在壳之上"。→ 必须多任务头 + 显式重叠规则。

**`ignore_region` 的处理**：所有指标计算时排除该区域；训练时可作为"不确定"标签参与，但需在损失中降权。

---

## 7. 标注手册规则（可操作）

### 7.1 通用

1. 一个标本 = 一个 `shell` 实例；碎片单独建实例并置 `specimen_state=partial`。
2. 标注顺序：`ignore_region` → `shell` → `apical_portion` → 翼 → 棘 → 开口 → 辅助类 → landmark → 属性。
3. 所有像素必须归属且仅归属一个核心类（`shell`/`apical_portion`/翼/棘/开口/`ignore_region`），保证掩膜可无歧义导出。
4. 辅助类（A1–A5）允许与核心类重叠（它们是壳面特征）。

### 7.2 视角

- `lateral`：可见腹翼全貌 + 壳轮廓；腹背分界清晰。
- `dorsal`/`ventral`：正视背/腹面，翼呈对称或单侧突出。
- `apical`：顶视，壳呈同心圆。
- 无法判定 → `unknown`，并置 `orientation_known=false`；此时**不标**腹/背翼的侧别（只标 `wing` 语义），避免错误标签。

### 7.3 翼/棘/壳的交接（最关键规则）

- **翼**：宽基底、与壳壁连续、扁板状 → 独立实例；`shell` 在翼基处截断，**不**把翼算进 `shell`（否则 HS/W2 会被翼拉长）。
- **棘**：窄基底、细长 → 独立实例；**不**算进 `shell`，**不**参与 P1–P6 切线（Ito 2018 明文）。
- **棘跨壳壁分界**（Won 1991）：棘仍独立；`shell`/`apical_portion` 的分界按壳壁自身的横带/折角走，**不**沿棘走。
- **背膨（dorsal bulge）无独立边缘**：不建 `dorsal_wing` 实例，改记图像级属性 `surface_ornament=dorsal_bulge`（可选扩展）或记 `surface_hollow` 的反义——**待定项 #3**。
- **折断的棘**：标 `spine` + `form=rudimentary`，并在 `specimen_state` 记 partial。

### 7.4 孔与开口的区分阈值

- 位于壳基部/远端、明显为主通道 → `aperture`。
- 其余壳面小孔 → `pore`，并记直径（µm）。
- **阈值建议**：孔径 > 壳体局部宽度的 1/10 且位于端部 → `aperture`；否则 `pore`。**待定项 #1**（需 30 张图校准）。
- 无法区分 → `aperture`（保守，因为主开口测量价值更高）。

### 7.5 测量 landmark 采集

1. 仅在 `specimen_state=complete` 且 `view=lateral` 的图像上采 P1–P6。
2. 采点前必须先完成 `shell`/`apical_portion`/翼 的掩膜（点由掩膜辅助定位，减少主观性）。
3. P2/P3 由切线自动生成（脚本），标注员只确认切点；**棘必须先在掩膜中排除**。
4. 每张图重复采点 2 次，计算 ICC；ICC < 0.9 的图退回重采。

### 7.6 尺度与校准

- 每图必须有比例尺或已知像素尺寸；否则 `scale_bar_present=false`，该图**不进入测量集**（但仍可进分割集）。
- `pixel_size_um` 必填（µm/px），来源：比例尺测量或电镜元数据。
- 同一标本多张图 → 取同一标定值，避免同标本品内尺度不一致。

### 7.7 一致性检验

| 对象 | 指标 | 目标 |
|---|---|---|
| 核心类边界 | 双标 Dice | ≥ 0.90 |
| 核心类存在/不存在 | Krippendorff's α | ≥ 0.85 |
| 辅助类 | Krippendorff's α | ≥ 0.70 |
| landmark | ICC(2,1) | ≥ 0.90 |
| 属性（view/preservation） | 加权 κ | ≥ 0.75 |

流程：双人独立标 10% → 计算一致性 → 仲裁 → 更新手册 → 再抽检 10%。

---

## 8. 类别不平衡与训练策略

已读文献显示的相对丰度（定性）：

| 类别 | 实例数/图 | 不平衡对策 |
|---|---|---|
| `shell` | 1 | — |
| `apical_portion` | 1 | 与 `shell` 联合采样 |
| `ventral_wing` | 0–1 | 存在时加权 |
| `dorsal_wing` | 0–1 | 存在时加权 + focal |
| `spine` | 0–6+ | 按实例数归一化损失；小目标用高分辨率分支 |
| `aperture` | 0–2 | 加权 |
| `pore` | 0–N（常为 0） | **必须**显式负标签；focal loss；否则模型恒预测 0 |
| `transverse_band` | 0–7 | 折线，按长度加权 |
| `surface_hollow` | 0–20+ | 点标注，按数量归一化 |

建议：核心类用 Dice+CE；长尾类（`pore`、`dorsal_wing`）用 focal + 分层采样（保证每个 batch 至少含 1 张正样本图）。

---

## 9. 工作量与排期

按单图标注时间估算（含 landmark 与属性）：

| 阶段 | 内容 | 单图耗时 | 建议图量 |
|---|---|---|---|
| P0 试标 | 核心 7 类，仅 lateral/complete | 4–6 min | 50 张（3 人双标 10%） |
| P1 一致性 | 手册修订 + 复标 | — | 50 张 |
| P2 主标注 | 核心 7 类 + 属性 | 6–8 min | 全部（建议 ≥ 800 张） |
| P3 辅助类 | + A1–A5 | +3–5 min | 全部 |
| P4 landmark | + P1–P6 | +3–4 min | 仅 complete/lateral（建议 ≥ 300 张） |
| P5 内部结构 | 仅透射光图 | 8–10 min | 若有透射光数据 |

**风险**：P4 的 landmark 是全程最耗时的部分，且收益集中在形态测量终点。建议 P4 只覆盖"有完整测量需求的文献子集"，而不是全部图像。

---

## 10. 与统计设计的衔接

1. **独立单位**：1 标本 = 1 观测；同一标本的多张图**不是**独立样本（避免伪重复）。跨文献测试集按文献隔离。
2. **landmark 的重复测量**：ICC 作为方法学终点报告，不进入形态学主终点。
3. **主终点预注册**：建议主终点 = 核心 7 类的边界 Dice（按文献分层的均值），而非总体 Dice（否则大类 `shell` 会主导）。
4. **报告**：每类报 Dice + 95% CI（按文献 cluster bootstrap），并报效应量；不只报 p 值。
5. **属性作为协变量**：`view`/`preservation`/`taxon` 作为分层变量，用于诊断域偏移。

---

## 11. 开放问题与待定项

| # | 待定项 | 选项 | 影响 | 建议 |
|---|---|---|---|---|
| 1 | 孔 vs 开口的直径阈值 | 1/10 局部宽度 / 固定 µm / 仅按位置 | `pore` 与 `aperture` 的边界 | 30 张图校准后定；先按位置 |
| 2 | `dorsal_wing` 是否涵盖 dorsal bulge | 涵盖 / 不涵盖（bulge 归属性） | 该类出现率与定义 | 不涵盖；bulge 归图像级属性 |
| 3 | 背膨/背隆起的表达 | 属性 / 实例 / 折线 | 形态测量中的背侧基准 | 属性 |
| 4 | 是否引入 `patagium` 为辅助类 | 是（Aitchison 1993 有"Robust patagium"）/ 否 | 仅影响 Pseudoalbaillella | 暂不引入，作为内部结构类保留 |
| 5 | 透射光数据是否存在 | 有 / 无 | 决定内部结构 7 类是否标 | 待确认数据源 |

---

## 附录 A 文献清单（本轮精读与核对）

| 文件 | 文献 | 用途 |
|---|---|---|
| rad_08 | Ito et al. 2018, *Island Arc* — A. sinuata 二型性 | **核心**：P1–P6、slimness、apical portion、翼/棘/褶 |
| rad_16 | Kuwahara & Sakamoto 1992 | **核心**：HS/LA/LW/W1/W2/W3/AA、imperforate、H-frame |
| rad_11 | Sun & Xia 2003 | **核心**：ventral wing、transverse bands、hollows、aperture |
| rad_12 | Aitchison 1993 | **核心**：lamellar imperforate shell、caveal ribs、marginal spines、测量缩写 |
| rad_17 | Won 1991 | **核心**：cavea/outer stapia/inner stapia、dorsal/ventral spine、perforated vs imperforate |
| rad_13 | Kozur 1981 | 三分结构、segments、pore ring、side spines |
| rad_18 | Holdsworth 1969 | H-frame、columellae、trabeculae、segments |
| rad_07 | Guex et al. 2014 | transverse bands、ventral wing、dorsal bulge、dimple-like holes、curvature |
| rad_15 | Takemura et al. 1999 | apical cone/pseudothorax/pseudoabdomen、two apertures、flaps、测量 |
| rad_20 | Afanasieva 2007 | internal framework 三型、radial spines、primary sphere |
| rad_19 | Afanasieva 2006 | 壳形成与形态 |
| rad_21 | Afanasieva & Amon 2013 | hollow structures |
| rad_03 | Ogane & Suzuki 2006 | **反例**：盘状放射虫术语，不适用 |
| rad_04 | Ogane 2004（日文） | 术语旁证 |
| rad_27 | Ogane 2013 | 综述旁证 |
| rad_23/24 | Riedel 1978/1990 | 形态测量方法 |
| rad_25 | Suzuki 2006 | 测量方法 |
| rad_26 | Ichikawa & Yao 1973 | SEM 技术 |
| rad_09 | Jin et al. 2006 | 形态测量 |
| rad_10 | Yamanaka 2001 | 二叠纪形态变化 |
| rad_22 | Nakamura 2018 | 旁证 |
| rad_05/06 | Panaseko & Rudenko 1987 | 形态字符（俄文，OCR 噪声大） |
| rad_14 | Rudenko 1991 | 生物地层（俄文） |
| rad_00–02 | 形質用語（日文） | 术语对照 |

## 附录 B 术语对照表

| 中文 | English | 其他语言 | 出处 |
|---|---|---|---|
| 壳体/壳壁 | shell, test, lamellar shell | 殻 | 全部 |
| 顶端部/顶锥 | apical portion, apical cone, Apicalkegel | 頂端 | Ito 2018; Kozur 1981; Takemura 1999 |
| 腔室（壳斗） | cavea | Höhle | Won 1991; Kozur 1981 |
| 外/内骨板 | outer / inner stapia | — | Won 1991 |
| 腹翼 | ventral wing | 腹翼 | Kuwahara 1992; Sun & Xia 2003; Guex 2014 |
| 背翼/背褶 | dorsal wing / dorsal flap / posterior wing (a.p.) | 背翼 | Aitchison 1993; Ito 2018 |
| 背膨 | dorsal bulge | — | Sun & Xia 2003; Guex 2014 |
| 棘 | spine | — | Won 1991; Ito 2018; Aitchison 1993 |
| 顶端棘 | apical spine | — | Won 1991 |
| 口缘棘 | marginal / apertural spine | — | Aitchison 1993 |
| 主开口 | aperture, basal aperture, pylome | — | Aitchison 1993; Won 1991 |
| 小孔 | pore, small pores | — | Aitchison 1993; Ito 2018 |
| 横带 | transverse band | — | Kuwahara 1992; Sun & Xia 2003; Guex 2014 |
| 凹坑 | dimple-like depression, hollow | — | Kuwahara 1992; Sun & Xia 2003 |
| 壳肋 | caveal rib | — | Aitchison 1993; Holdsworth 1969 |
| 缢缩/节 | constriction, segment, Segmentansatz | Segmentansatz | Kozur 1981; Won 1991 |
| H 骨架 | H-frame | — | Kuwahara 1992; Holdsworth 1969 |
| 内杆 | internal rod | — | Kuwahara 1992; Won 1991 |
| 骨针/辐杆 | spicule, radial ray | — | Afanasieva 2007 |
| 网骨/柱 | columella | — | Holdsworth 1969 |
|  Trabecula | trabecula | — | Holdsworth 1969; Won 1991 |
| 颊/垫 | patagium | — | Aitchison 1993 |
| 壳高 | HS, height of shell | — | Kuwahara 1992; Ito 2018 |
| 顶端长 | LA, length of apical part | — | Kuwahara 1992 |
| 翼后长 | LW, length from wing to aperture | — | Kuwahara 1992 |
| 壳宽 | W1/W2/W3, shell width | — | Kuwahara 1992; Ito 2018 |
| 弯曲角 | AA, bending angle of apical part | — | Kuwahara 1992 |
| 瘦度 | slimness = A2 + A3 − A1 | — | Ito 2018 |
