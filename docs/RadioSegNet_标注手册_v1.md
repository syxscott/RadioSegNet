# RadioSegNet 标注手册

| 项 | 内容 |
|---|---|
| 文档编号 | RSN-ANN-001 |
| 版本 | v1.0（试行） |
| 状态 | 待 P0 试标（50 张双标）后修订为 v1.1 |
| 适用对象 | Albaillellaria 亚目的表面 SEM 图像、透射光薄片图像 |
| 适用任务 | 实例分割、landmark 形态测量、图像级属性分类 |
| 配套文件 | `dataset/labels.yaml`（机器可读模式）、`dataset/labels.csv`（标签速查表）、`assets/label_schematic.svg`（布局示意） |
| 论证依据 | `docs/RadioSegNet_标注类别论证_v1.md`（15 篇精读文献） |

---

![RadioSegNet 标注布局示意](../assets/label_schematic.png)

*图 S1 标注布局示意（自制，可公开）。真实图版见附录 E。*

## 0. 文档控制

### 0.1 版本历史

| 版本 | 日期 | 变更 | 依据 |
|---|---|---|---|
| v0.9 | 2026-12-22 | 从论证文档第 7 节展开为可执行手册 | 论证 v1 |
| v1.0 | 2026-12-22 | 补入边界判定流程、仲裁决策表、错误库、导出规范 | — |
| v1.1 | 待定 | P0 试标后修订（阈值、歧义规则、错误库） | 双标一致性结果 |

### 0.2 术语与缩写

| 缩写 | 全称 | 说明 |
|---|---|---|
| HS | height of shell | 壳高，= P1–P6 |
| LA | length of apical part | 顶端部长度 |
| LW | length from wing to aperture | 翼近端至开口 |
| AA | bending angle of apical part | 顶端部弯曲角 |
| slimness | A2 + A3 − A1 | 瘦度，越大越瘦 |
| ICC | intraclass correlation coefficient | 组内相关系数，用于 landmark 重复性 |
| α | Krippendorff's alpha | 标注一致性 |
| 双标 | double annotation | 同一图由两人独立标注 |
| 仲裁 | adjudication | 分歧的第三人裁定 |

### 0.3 与其他文档的关系

- 上游：`docs/RadioSegNet_标注类别论证_v1.md` 决定**标什么**。
- 本手册决定**怎么标**。
- 下游：`dataset/labels.yaml` 决定**怎么存**。

三者冲突时，以 YAML 的字段名为准（机器可读优先），以本手册的判定规则为准（语义优先）。

### 0.4 生效条件

手册自 v1.0 起生效，但**仅覆盖第 2 节准入判定为"可标"的图像**。判定为"退回"的图像不得进入标注队列。

---

## 1. 五分钟速览

### 1.1 你要标什么

一句话：**把一张放射虫 SEM 图拆成"哪些像素属于哪个结构"，再点 6 个测量点，最后回答 10 个图像属性问题。**

三层产物：

1. **像素层**：7 个核心类的互斥掩膜 + 5 个辅助类的叠加标注；
2. **点层**：P1–P6 六个 landmark；
3. **图多层次**：10 个属性字段。

### 1.2 标注顺序（固定 10 步，不得跳步）

```
 1. ignore_region      ← 先排除不能用的像素，避免后面对它们反复纠结
 2. shell              ← 先定壳体连通域
 3. apical_portion     ← 用第一条横带/深沟切出顶端部（从 shell 中扣出）
 4. ventral_wing       ← 翼基处把 shell 截断
 5. dorsal_wing        ← 同上
 6. spine              ← 逐个棘建实例，填 position / form
 7. aperture           ← 主开口
 8. 辅助类 A1–A5       ← 覆盖在核心类之上
 9. landmark P1–P6     ← 必须先有掩膜再点
10. 图像级属性         ← 最后填
```

> **为什么顺序不能乱**：第 3 步若在第 2 步之前做，顶端部的边界就没有壳壁外缘可依附，会漂移；第 9 步若在第 3 步之前做，P2/P3 的切线会切到壳壁以外的像素，产生系统性偏差。

### 1.3 三条铁律

| # | 铁律 | 违反的后果 |
|---|---|---|
| 1 | **翼、棘、顶端部与 `shell` 像素互斥**（`apical_portion` 与 `shell` 互补，翼/棘从 `shell` 中扣除） | 壳高 HS、壳宽 W2 被翼拉长，测量终点失真 |
| 2 | **棘永远不参与测量**（不画进 shell，也不参与 P1–P6 的切线） | 违反 Ito et al. (2018) 明文规定，slimness 与 apical angle 系统性偏移 |
| 3 | **没有尺度就不进测量集**（`scale_bar_present=false` 或 `pixel_size_um` 缺失） | 产生无法解释的绝对测量值，污染形态学统计 |

### 1.4 什么情况必须停手提问

遇到以下任一情况，**停止标注**，在 `annotations.issues` 里记一条，交仲裁：

- 壳体被纵向切开，只能看到一半轮廓；
- 翼与棘无法区分（宽基底 vs 窄基底判据同时成立）；
- 同一结构被两条横带夹住，无法判断它属于顶端部还是壳体；
- 图像上有两个大小相近的开口，且都位于端部；
- 分辨率低于 2.1 节的门槛，或焦平面明显不在壳体表面。

---

## 2. 标注前检查（图像准入）

### 2.1 图像质量门

| 检查项 | 门槛 | 不满足时 |
|---|---|---|
| 壳体占画面比例 | ≥ 40% 画幅高度 | 退回（小目标分割精度不可控） |
| 分辨率 | 壳体最窄处 ≥ 60 px | 退回 |
| 焦平面 | 壳壁表面纹理可辨（能看见横带或壳面颗粒） | 退回 |
| 对比度 | 壳壁与背景可分（无需调窗即可勾边） | 允许调窗后标，记 `image_adjusted=true` |
| 眩光/过曝 | 壳体任意区域无连续过曝块 > 5% 面积 | 过曝区记入 `ignore_region` |
| 裁切 | 壳体完整在画面内（apex 与 aperture 均可见） | apex 缺失 → 只做分割，不做 landmark |

### 2.2 尺度与标定

`pixel_size_um` 的三个来源，按优先级：

1. **电镜元数据**（原始 .tif 的 `<scale>` 或伴随的 .txt / .dm3 信息）→ 最可靠；
2. **图内比例尺**：用已知长度（如 "100 µm"）量取像素数，换算；
3. **文献正文给出的标定**（如 Kuwahara & Sakamoto 1992 的 Plate 说明 "All figures × 225" 且正文给出比例尺长度）。

> **禁止**用"看起来差不多"估计像素尺寸。估错 10% 会让 HS 的种间差异（Ito 2018：正常型平均 264 µm vs 膨大型 220 µm，差约 17%）被完全淹没。

若三个来源都没有 → `scale_bar_present=false`、`pixel_size_um=null`，该图**只做分割，不进测量集**。

### 2.3 视角判定流程

```
Q1. 能看到腹翼的完整侧面轮廓吗？
    是 → lateral（腹侧向左或向右，由 Q2 决定）
    否 → Q2
Q2. 能看到背面的完整轮廓且翼呈对称/单侧突出吗？
    是 → dorsal
    否 → Q3
Q3. 能看到腹面的完整轮廓吗？
    是 → ventral
    否 → Q4
Q4. 壳体呈同心圆、可见顶端棘的端视吗？
    是 → apical
    否 → Q5
Q5. 介于两个视角之间？
    是 → oblique
    否 → unknown（并置 orientation_known=false）
```

**腹/背的判定**：腹侧 = 翼更发达、更长、更粗的一侧（Ito et al. 2018：腹翼"generally thicker and longer than the dorsal wing"）；背侧 = 常有背膨（dorsal bulge）或背褶的一侧。

> **重要**：若 `orientation_known=false`，**不得**给翼分配 `ventral_wing` / `dorsal_wing`，此时把翼标为待仲裁状态并记 issue。错误地把背翼标成腹翼，会直接污染"腹翼更发达"这一分类特征。
>
> **批量层的例外（须在 issues 中登记）**：算法批量标注时若两侧凸度接近，可保留弦偏差启发式的 `dorsal_side` 赋值，但必须同时置 `orientation_known=false`，并在 `info.caveat` 与 issues 中写明"侧别未经 a-rod 验证"。这类标签**只能用于方法学试验，不得进入训练集或统计**。

### 2.4 准入判定表

| 条件组合 | 判定 | 允许的任务 |
|---|---|---|
| 质量门全过 + 有尺度 + lateral + complete | **可标** | 分割 + landmark + 属性 |
| 质量门全过 + 无尺度 + lateral + complete | 可标（受限） | 分割 + 属性，**不做 landmark** |
| 质量门全过 + 有尺度 + oblique/unknown | 可标（受限） | 分割 + 属性，**不做 landmark** |
| 壳体破损（partial） | 可标（受限） | 分割 + 属性，landmark 仅标未缺失的点并记 `landmark_incomplete=true` |
| 质量门任一不过 | **退回** | 无 |
| 同一张图里有 ≥ 2 个标本 | 可标 | 每个标本独立实例，各自填属性（标本级属性按主标本填，另记 `multi_specimen=true`） |

---

## 3. 标注环境与命名

### 3.1 工具与类清单配置

在 CVAT / LabelMe / Label Studio 中建项目时，按下列顺序粘贴类清单（顺序即标注顺序）：

```
core:
  - shell
  - apical_portion
  - ventral_wing
  - dorsal_wing
  - spine
  - aperture
  - ignore_region
aux:
  - transverse_band
  - surface_hollow
  - caveal_rib
  - constriction
  - pore
internal:
  - h_frame
  - internal_rod
  - stapia_outer
  - stapia_inner
  - columella
  - trabecula
  - patagium
```

属性（作为标注的属性面板，不是类）：

- `spine`：`position`（apical / dorsal / ventral / lateral / apertural_marginal / unknown）、`form`（needle / blade / tube / thorn / rudimentary）
- `pore`：`pore_diameter_um`（数值，可空）

### 3.2 命名规范

| 对象 | 规范 | 示例 |
|---|---|---|
| 图像文件 | `{literature_id}_{specimen_id}_{view}_{seq}.{ext}` | `ITO2018_S012_LAT_01.tif` |
| 文献 ID | 作者姓 + 年份，多人取第一/第二作者 | `ITO2018`、`KUW1992`、`AIT1993`、`WON1991`、`SUN2003` |
| 标本 ID | `S` + 三位序号（同一文献内唯一） | `S012` |
| 视角 | `LAT` / `DOR` / `VEN` / `API` / `OBL` / `UNK` | `LAT` |
| 标注者 | 姓名缩写 | `ZX` |
| 标注阶段 | `anno1` / `anno2` / `adjudicated` | `anno1` |

> `literature_id` 与 `specimen_id` 是统计设计的核心：跨文献测试集按 `literature_id` 隔离，独立观测单位是 `specimen_id`（不是图像数）。命名不规范会直接破坏后续的分组交叉验证。

### 3.3 导出格式

导出为 **COCO JSON + 扩展字段**（兼容 LabelMe 与 Label Studio 的导入）：

```json
{
  "info": {"project": "RadioSegNet", "schema_version": "1.0", "exported_at": "..."},
  "categories": [
    {"id": 1, "name": "shell", "supercategory": "core"},
    {"id": 5, "name": "spine", "supercategory": "core",
     "attributes": ["position", "form"]}
  ],
  "images": [
    {
      "id": 1001,
      "file_name": "ITO2018_S012_LAT_01.tif",
      "width": 2048, "height": 2048,
      "literature_id": "ITO2018",
      "specimen_id": "S012",
      "pixel_size_um": 0.42,
      "scale_bar_present": true,
      "attributes": {
        "view": "lateral", "specimen_state": "complete",
        "preservation": "good", "dimorphism_type": "normal",
        "illumination": "SEM", "taxon": "Albaillella",
        "orientation_known": true, "dorsal_bulge": false
      }
    }
  ],
  "annotations": [
    {
      "id": 9001, "image_id": 1001, "category_id": 5,
      "segmentation": [[...]], "bbox": [x, y, w, h], "area": 1234, "iscrowd": 0,
      "attributes": {"position": "ventral", "form": "needle"},
      "annotator": "ZX", "stage": "anno1"
    }
  ],
  "landmarks": [
    {
      "image_id": 1001,
      "points": {"P1": [520, 190], "P2": [455, 402], "P3": [585, 398],
                 "P4": [368, 1010], "P5": [645, 1000], "P6": [506, 1006]},
      "method": "auto_tangent_confirmed",
      "incomplete": false,
      "repeat_of": null
    }
  ],
  "quality": [
    {"image_id": 1001, "core_dice_anno1_anno2": 0.94, "status": "accepted"}
  ]
}
```

**字段约束**：

- `segmentation` 用多边形（不是 RLE），便于人工复核边界；
- 核心类掩膜导出后必须满足：`sum(mask_shell) + sum(mask_apical_portion) + sum(wings) + sum(spines) + sum(aperture) + sum(ignore) == 图像有效区`（容差 ≤ 0.5% 像素）；
- `landmarks.method` 取值：`auto_tangent_confirmed`（自动切线 + 人工确认）/ `manual`（纯手工）/ `estimated`（部分缺失时的估计，需 `incomplete=true`）。

---

## 4. 核心类标注细则

> 图示：`../assets/label_schematic.svg` / `.png`（布局示意，见文首）；真实图版见附录 E。

### 4.1 C1 `shell` — 壳体/壳壁

**定义**：连续的硅质壳壁，含 cavea（壳斗）与 outer stapia，**不含**翼、棘、开口内部、任何内部杆。

**阳性判据**（满足即可）：

- 是一整片连续、有明确外缘的硅质壁；
- 与背景之间存在可分辨的亮度跃变（SEM）或折射率差（透射光）。

**阴性判据**（出现即不属于 shell）：

- 宽基底、扁板状 → 是翼（C3/C4）；
- 窄基底、细长 → 是棘（C5）；
- 开口内部的空腔 → 不属任何类（背景）；
- 内部可见的 H 形杆、柱状结构 → 属内部结构类（第 6 节），且仅在透射光下标。

**边界锚点**：

- 外缘：沿壳壁最外轮廓，**不**外扩到晕影；
- 与翼交界：在翼的**宽基底处**截断，翼不算进 shell；
- 与顶端部交界：见 4.2；
- 与开口交界：沿开口**内缘**收口。

**常见错误**：

| 错误 | 为什么错 | 正确做法 |
|---|---|---|
| 把腹翼算进 shell | HS/W2 被拉长，种间差异被抹平 | 翼基截断 |
| 沿壳壁的皱褶把 shell 切成几块 | Albaillellaria 是连续壳壁，皱褶不是分隔 | 整片连通 |
| 把透射光下的内部杆标成 shell | 内部杆不是壳壁 | 归入内部结构类 |
| 把晕影/荷电亮边算进 shell | 是成像伪影 | 沿真实外缘 |

**文献**：Kuwahara & Sakamoto (1992) "Imperforate, slightly flattened conical shell"；Aitchison (1993) "Large imperforate, conical, non-crenulated, lamellar shell"；Ito et al. (2018) "shell body"。

---

### 4.2 C2 `apical_portion` — 顶端部/顶锥

**定义**：壳顶至**第一条横带**（或**深沟**）之间的锥形段。Ito et al. (2018) 用 "apical portion"，Kozur (1981) 用 "Apicalkegel"，Takemura et al. (1999) 用 "apical cone"。

**阳性判据**：

- 位于壳顶，向下逐渐变宽；
- 下界处存在一条可辨识的**深水平沟**（Ito et al. 2018："A deep horizontal groove separates the apical portion and the shell body"）或第一条横带。

**边界锚点（关键）**：

```
若存在深沟 → 下界 = 深沟的最低点连线
若只有横带 → 下界 = 第一条横带的中心线
若两者都无（平滑壳面）→ 下界 = 翼基连线（腹翼与背翼基部的连线）
```

**与 shell 的关系**：**互补，不重叠**。导出时 `shell` = 壳体总面积 − `apical_portion`。

**为什么必须独立成类**：P1 是顶端部顶点；P2/P3 是外公切线的切点；LA（Kuwahara）= 顶端部长度。若顶端部不单独标注，这三个量只能靠人工目测，重复性无法保证。

**常见错误**：

| 错误 | 为什么错 | 正确做法 |
|---|---|---|
| 把顶端部下界画在翼尖 | 下界是沟/带，不是翼尖 | 沿深沟走 |
| 顶端部与 shell 重叠 | 导致像素重复计数 | 互补 |
| 把顶端部的短棘算进顶端部 | 棘是独立类 | 单独建 spine 实例 |
| 壳面平滑时随手画一条线 | 无依据 | 用翼基连线，并记 `apical_boundary_basis=wing_base` |

**文献**：Ito et al. (2018)（P1 定义、深沟）；Kozur (1981)；Takemura et al. (1999)（"length of apical cone, 130–180 µm"）；Kuwahara & Sakamoto (1992)（LA）。

---

### 4.3 C3 `ventral_wing` — 腹翼

**定义**：腹侧扁板状、宽基底突起。

**阳性判据**（三条全满足）：

1. 位于腹侧（由 2.3 节判定）；
2. 宽基底（基底宽度 > 长度的 1/3）；
3. 与壳壁连续、扁板状，不是细长锥形。

**边界锚点**：宽基底处与壳壁分界；翼的轮廓沿其外缘；**不含**从翼上长出的棘。

**常见错误**：

| 错误 | 为什么错 | 正确做法 |
|---|---|---|
| 把腹翼与腹棘合并 | 棘是杆的延伸，翼是壳壁的延伸，系统学上不同 | 分开建实例 |
| 腹背判反 | 直接污染"腹翼更发达"这一分类特征 | 用 2.3 节判定；不确定就置 orientation_known=false |
| 把翼膜上的横带画成翼的边界 | 横带是表面特征 | 横带单独标 A1 |
| 翼尖被裁切仍按完整翼标 | 影响翼长测量 | 记 `specimen_state=partial` 并标 `wing_truncated=true` |

**文献**：Kuwahara & Sakamoto (1992) "ventral wing"；Sun & Xia (2003) "one ventral wing"；Guex et al. (2014) "a ventral wing protrudes from near the last transverse band"；Ito et al. (2018)（腹翼"generally thicker and longer than the dorsal wing"）。

---

### 4.4 C4 `dorsal_wing` — 背翼/背褶

**定义**：背侧扁板状突起或褶（Aitchison 1993 的 "posterior wing (a.p.)"；Ito et al. 2018 与 Takemura et al. 1999 的 "dorsal flap"）。

**阳性判据**：

1. 位于背侧；
2. 有**可辨识的独立边缘**（能勾出闭合轮廓）；
3. 宽基底、扁板状。

**关键区分 —— 背翼 vs 背膨**：

| 特征 | `dorsal_wing` | 背膨（`dorsal_bulge=true`） |
|---|---|---|
| 独立边缘 | 有 | 无 |
| 与壳壁分界 | 清晰，可截断 | 渐变，不可截断 |
| 处理 | 独立实例 | 不建实例，只填图像级属性 |

> **待定项 #3**：若仲裁认为背膨也应建实例，本手册需升版。当前按"属性"处理。

**常见错误**：

| 错误 | 为什么错 | 正确做法 |
|---|---|---|
| 把背膨标成 dorsal_wing | 无独立边缘，掩膜边界是猜的 | 记属性 `dorsal_bulge=true` |
| 背翼缺失时强行标一个 | 该类是 0–1 可选 | 不标 |
| 把背侧的棘当背翼 | 窄基底 | 标 spine |

**文献**：Aitchison (1993) "Posterior wing (a.p.) more strongly developed"；Ito et al. (2018) "dorsal flap"；Sun & Xia (2003) "dorsal bulge"；Guex et al. (2014) "a dorsal bulge"；Won (1991) "dorsal cavea wing"。

---

### 4.5 C5 `spine` — 棘

**定义**：细长突起，包括顶端棘、背棘、腹棘、侧棘、口缘棘、管状棘、刀片状棘。

**阳性判据**：

1. 窄基底（基底宽度 ≤ 长度的 1/3）；
2. 细长，长径 ≥ 短径的 2 倍；
3. 与壳壁或内部杆连续。

**必填属性**：

- `position`：`apical`（顶端）/ `dorsal` / `ventral` / `lateral`（侧向，腹背不明）/ `apertural_marginal`（口缘）/ `unknown`；
- `form`（可选）：`needle` / `blade` / `tube` / `thorn` / `rudimentary`。

**边界锚点**：沿棘的外缘，基部收到与壳壁交界处；**不**把棘基部的壳壁算进棘。

**三条硬规则**：

1. 棘**不画进** `shell`；
2. 棘**不参与** P1–P6 的公切线计算（Ito et al. 2018 明文）；
3. 棘**跨**壳壁分界时（Won 1991：背棘"straddles the boundary between cavea and outer stapia"），`apical_portion`/`shell` 的分界仍按壳壁自身的横带/深沟走，**不沿棘走**。

**常见错误**：

| 错误 | 为什么错 | 正确做法 |
|---|---|---|
| 用 "spine_projection" 这类投影类 | 端视棘=点、侧视翼=带、断棘=残端，无法区分 | 用 spine + position |
| 把折断的棘残端漏标 | 影响棘计数 | 标 spine + `form=rudimentary` |
| 把棘画进 shell | 违反铁律 1 | 扣除 |
| 棘的位置填 unknown 却不说明 | 丢失信息 | 在 issues 里记原因（如视角不明） |
| 把壳面的短刺状纹饰当棘 | 纹饰与壳壁连续且短 | 若长度 < 壳宽 1/5，记为表面纹饰（辅助类），不建 spine |

**文献**：Won (1991)（dorsal/ventral spine、apical spine、跨分界）；Ito et al. (2018)（ventral/dorsal spines，且不参与切线）；Aitchison (1993)（"Five thorn-shaped rod extensions"、"Marginal spines around apertural margin"）；Kuwahara & Sakamoto (1992)（"small blade-like spines"）；Kozur (1981)（侧棘）。

---

### 4.6 C6 `aperture` — 主开口

**定义**：壳基部或远端的主开口（basal aperture / pylome / 大型亚椭圆开口）。

**阳性判据**：

1. 位于壳的端部（基部或近远端）；
2. 明显是壳体的**主通道**（尺度上远大于壳面小孔）；
3. 有明确的开口边缘。

**实例数**：0–2。Takemura et al. (1999) 的 *Follicucullus* 记录"Two apertures present on the lower part"，故允许 2 个。

**与 `pore` 的区分**：见 9.4 节判定流程。

**常见错误**：

| 错误 | 为什么错 | 正确做法 |
|---|---|---|
| 把翼基的小孔标成 aperture | 尺度差一个数量级 | 标 pore |
| 开口内腔填成 shell | 内腔是背景 | 留空 |
| 开口边缘外扩到壳壁 | 边界应沿内缘 | 沿内缘收口 |
| 两个开口只标一个 | 影响开口计数 | 分别建实例 |

**文献**：Aitchison (1993) "Large, oblate basal aperture"；Kuwahara & Sakamoto (1992) "small aperture under the ventral wing"；Sun & Xia (2003) "aperture"；Takemura et al. (1999)；Won (1991) "pylome margin"。

---

### 4.7 C7 `ignore_region` — 忽略区

**定义**：不能用于训练与评估的像素：胶结物、裂隙、污染、重叠标本、缺失区、比例尺、图内文字。

**为什么必须标**：

- 评估时若不排除，模型在胶结物上预测出的"壳"会被算作假阳性，Dice 被系统性压低；
- 标注员在忽略区内反复纠结会拖慢进度。

**优先级**：**最高**。先画，后续所有类都不得覆盖它。

**常见错误**：

| 错误 | 为什么错 | 正确做法 |
|---|---|---|
| 把比例尺留空不标 | 比例尺会被学成"壳" | 标 ignore_region |
| 把轻微噪点标成 ignore | 过度使用会丢失有效像素 | 只标明确不可用区域 |
| ignore 与 shell 重叠 | 破坏互斥 | 先画 ignore，shell 绕开 |

---

## 5. 辅助类标注细则

辅助类**允许与核心类重叠**（它们是壳面特征），进入辅助损失，不进主终点。

### 5.1 A1 `transverse_band` — 横带/环带

- **标注类型**：**折线**（不是多边形）。沿横带脊线画，不闭合。
- **COCO 表达约定（2026-12-23 补充）**：COCO 的 polygon 必须是**闭合、非共线、>=3 顶点**的多边形，
  **表达不了开放折线**。因此折线类（`transverse_band` / `caveal_rib` / `constriction`）在本项目里
  落成**沿脊线的窄带**：`band_h = max(2, round(H×0.006))` px 高的矩形多边形。
  **band_h ≥ 2 是硬要求**（1 px 高的矩形两行顶点相同，仍然共线，仍然是非法多边形）。
  直接写 `[[x0,y,x1,y]]` 会在 `pycocotools` 的 `frPoly` 下报错或产出空掩膜。
- **实例数**：0–7+（Sun & Xia 2003 记录"5–7 conspicuous transverse bands"；Guex et al. 2014 记录"six narrow transverse bands"）。
- **判定**：横向、近似平行于壳宽方向、成组出现。
- **常见错误**：把单条皱褶当横带（需成组）；把壳肋（斜向）当横带（方向不同）。
- **文献**：Kuwahara & Sakamoto (1992)；Sun & Xia (2003)；Guex et al. (2014)；Won (1991) "clear oblique bandings"；Takemura et al. (1999) "rings and furrows"。

### 5.2 A2 `surface_hollow` — 壳面凹坑

- **标注类型**：点或椭圆，中心对准凹坑。
- **实例数**：0–20+。
- **判定**：壳面小凹坑（dimple-like depression），直径通常 < 壳宽的 1/10。
- **常见错误**：把保存孔洞当凹坑（保存孔洞常伴裂纹，记 ignore 或记 issue）；把凹坑当 pore（凹坑不穿透壳壁）。
- **文献**：Kuwahara & Sakamoto (1992) "Two or three dimple-like depressions on dorsal surface"；Sun & Xia (2003) "two rows of hollows"；Guex et al. (2014) "dimple-like holes"。

### 5.3 A3 `caveal_rib` — 壳肋

- **标注类型**：折线，沿肋轴。
- **判定**：斜向（与横带方向明显不同）的壳面肋。
- **注意**：Aitchison (1993) 描述其"indistinct but traceable"，若实在不可辨 → 不标，记 `caveal_rib_visible=false`。
- **文献**：Aitchison (1993)；Holdsworth (1969)。

### 5.4 A4 `constriction` — 缢缩/节

- **标注类型**：折线。
- **判定**：壳壁横向缢缩、节边界。
- **文献**：Kozur (1981)（segments/constrictions）；Holdsworth (1969)；Won (1991) "Segmentansatze"。

### 5.5 A5 `pore` — 小孔

- **标注类型**：点或椭圆。
- **实例数**：0–N，**通常为 0**。
- **必填**：`pore_diameter_um`（可空）。
- **强制要求**：**必须支持显式负标签**。若一张图确定无孔，需在图级记录 `pore_present=false`，否则模型只能学到"恒预测 0"。
- **判定**：壳面小孔，**非**主开口。
- **文献**：Aitchison (1993) "rarely with small pores"；Ito et al. (2018)（孔少、多在翼基）；Won (1991)（*A. perforata* 穿孔 outer stapia）；Kozur (1981)（背远端大孔与孔环）。

---

## 6. 内部结构类（仅透射光）

**门控条件**：`illumination == transmitted_light`。表面 SEM 图像**一律不标**。

| 类 | 中文 | 依据 |
|---|---|---|
| `h_frame` | H 骨架 | Kuwahara & Sakamoto (1992)；Holdsworth (1969) |
| `internal_rod` | 内杆 | Kuwahara & Sakamoto (1992)；Won (1991) |
| `stapia_outer` | 外骨板 | Won (1991) |
| `stapia_inner` | 内骨板 | Won (1991) |
| `columella` | 网骨/柱 | Holdsworth (1969) |
| `trabecula` | 小梁 | Holdsworth (1969)；Won (1991) |
| `patagium` | 颊/垫 | Aitchison (1993) "Robust patagium" |

**规则**：

- 这些类与表面类**不在同一批图上**，因此不存在像素冲突；
- 若某张透射光图同时可见壳壁，壳壁仍按 C1 标注；
- HS 的定义是 "height of shell **excluding H-frame**"（Kuwahara & Sakamoto 1992），故测 HS 时必须排除 H-frame 像素。

---

## 7. Landmark 采集 SOP（P1–P6）

> 定义逐字采用 Ito et al. (2018) Figure 6。对照图版见附录 E 图版 P2。

### 7.1 采集前置条件（三条全满足才采）

1. `specimen_state == complete`（顶端与基部均可见）；
2. `view == lateral`；
3. `scale_bar_present == true` 且 `pixel_size_um` 已填。

任一不满足 → 该图**不做 landmark**，在图级记 `landmark_skipped_reason`。

### 7.2 采集流程（自动切线 + 人工确认）

```
步骤 1  确认掩膜已完成（shell / apical_portion / 翼 / 棘 均已标）
步骤 2  确认棘已从掩膜中排除（若棘被误并入 shell，先修掩膜）
步骤 3  脚本计算 P4：壳壁腹侧最外端的基部点
步骤 4  脚本计算 P5：壳壁背侧最外端的基部点
步骤 5  脚本计算 P1：顶端部最高点
步骤 6  脚本对 apical_portion 求两条外公切线：
          L1 平行于 P1–P4，切点 = P2
          L2 平行于 P1–P5，切点 = P3
步骤 7  脚本计算 P6：P1 向直线 P4–P5 作垂线的垂足
步骤 8  人工逐点确认/微调（允许 ±3 px 调整，超出需记 issue）
步骤 9  重复采集一次，计算 ICC
```

**为什么用脚本而不是纯手工**：Ito et al. (2018) 的定义本身就是几何构造（切线、垂足）。用脚本实现定义，比让人"目测切点"更接近原文献，重复性也更高。

### 7.3 逐点判定规则

| 点 | 定义（Ito et al. 2018 原文） | 判定要点 |
|---|---|---|
| P1 | Top of the apical portion | 顶端部最高点；若顶端棘存在，P1 在**棘的基部**，不在棘尖 |
| P2 | Ventral contact point of the external tangent parallel to P1–P4 | 切点落在壳壁外缘；棘不得介入 |
| P3 | Dorsal contact point of the external tangent parallel to P1–P5 | 同上 |
| P4 | Ventral end of the basal part of the shell body (primary part of the ventral flap) | 腹褶原始部的外端 |
| P5 | Dorsal end of the basal part of the shell body (primary part of the dorsal flap) | 背褶原始部的外端 |
| P6 | Foot of the perpendicular from P1 onto the line P4–P5 | 垂足；不要求落在 P4–P5 线段内（可在线段延长线上） |

### 7.4 派生量

```
A1 = ∠(P1–P2, P1–P3)
A2 = ∠(P2–P1, P2–P4)
A3 = ∠(P3–P1, P3–P5)
slimness      = A2 + A3 − A1      （越大越瘦，越小越膨大）
shell_height  = |P1 − P6|
shell_width   = |P4 − P5|
```

### 7.5 常见错误

| 错误 | 后果 | 正确做法 |
|---|---|---|
| P1 点在棘尖 | 壳高被棘拉长 | P1 在棘基部 |
| 切线穿过棘 | P2/P3 偏移，A2/A3 失真 | 先排除棘 |
| P6 取在 P4–P5 中点 | 壳高系统性偏小 | 取真实垂足 |
| 用顶端部下界当 P1 | 壳高偏小 | P1 在顶端部**顶点** |
| 壳体破损仍强行采点 | 测量无意义 | 记 `landmark_incomplete=true` 或跳过 |
| 混用 Ito 与 Kuwahara 的宽度定义 | 两套数据不可比 | 见 7.6 |

### 7.6 与 Kuwahara 体系的映射（必须显式重命名）

| Kuwahara & Sakamoto (1992) | 对应 | 备注 |
|---|---|---|
| HS = height of shell excluding H-frame | P1–P6 | 语义一致 |
| LA = apex → 翼近端 | `apical_portion` 下界 | 需单独导出 |
| LW = 翼近端 → aperture | `apical_portion` 下界 → `aperture` 中心 | 需单独导出 |
| W1 = 翼近端处壳宽 | 在 LA 下界处的横向宽度 | 需单独导出 |
| W2 = 翼近端下方壳宽 | 在 LA 下界略下方的横向宽度 | **≠ Ito 的 shell_width** |
| W3 = 近 aperture 处壳宽 | 在 LW 末端处的横向宽度 | 需单独导出 |
| AA = 顶端部弯曲角 | 顶端部中心线在 P1 处的切线偏角 | 需单独导出 |

> **Ito 的 `shell_width` = P4–P5；Kuwahara 的 W2 = "width of shell under proximal part of wing"。二者不是同一个量。** 合并数据时禁止共用 `width` 列名，必须写成 `shell_width_ito` 与 `w2_kuwahara`。

### 7.7 重复测量与 ICC

- 每张图重复采集 2 次（第二次由另一人做，或同一人间隔 24 小时）；
- 计算 ICC(2,1)，逐点报告；
- **ICC < 0.90 的图退回重采**，并重审 7.3 节规则。

---

## 8. 图像级属性编码

| # | 属性 | 类型 | 取值 | 判定要点 |
|---|---|---|---|---|
| AT1 | `view` | 单选 | lateral / dorsal / ventral / apical / oblique / unknown | 按 2.3 流程 |
| AT2 | `specimen_state` | 单选 | complete / partial / ambiguous | apex 与 aperture 均可见 = complete |
| AT3 | `preservation` | 有序 | good / moderate / poor | good = 壳壁连续、横带可辨；poor = 壳壁破碎或严重溶蚀 |
| AT4 | `dimorphism_type` | 单选 | normal / swollen / unknown | 按 slimness 判定：slimness 大 = normal，小 = swollen；**必须先有 slimness 才能填** |
| AT5 | `illumination` | 单选 | SEM / transmitted_light / optical | 决定内部结构类是否标注 |
| AT6 | `scale_bar_present` | 布尔 | true / false | 图内有无比例尺 |
| AT7 | `pixel_size_um` | 浮点 | µm/px | 来源按 2.2 优先级 |
| AT8 | `taxon` | 受控词表（属级） | Albaillella / Follicucullus / Longtanella / Neoalbaillella / Pseudoalbaillella / other | 不确定填 other 并记 issue；种名+标本号另存自由文本字段 |
| AT9 | `orientation_known` | 布尔 | true / false | false 时不得分配腹/背翼（批量层例外见 2.3 节） |
| AT10 | `dorsal_bulge` | 布尔 | true / false | 背膨无独立边缘时置 true |
| AT11 | `dorsal_side` | 单选 | L / R / null | 背侧所在侧；由弦偏差启发式给出，**未经 a-rod 验证**；`orientation_known=false` 时置 null |

**`dimorphism_type` 的判定阈值**（Ito et al. 2018 的实测范围）：

| 型 | slimness 范围（Ito 2018 实测） | 壳高范围 |
|---|---|---|
| normal | 247°–297°（平均 274°） | 197–360 µm（平均 264 µm） |
| swollen | 156°–236°（平均 199°） | 162–277 µm（平均 220 µm） |

> 这两个范围**只适用于 *Albaillella sinuata***，不能直接套到其他种。其他种按"同种内 slimness 双峰"的思路，用本数据集自身的分布定阈值。

---

## 9. 边界与重叠规则（6 条判定流程）

### 9.1 壳 vs 翼

```
待判像素属于突起吗？
  否 → shell
  是 → 基底宽度 > 长度 1/3 且扁板状？
          是 → 翼（腹侧→C3，背侧→C4）
          否 → 棘（C5）
```

### 9.2 翼 vs 棘

```
长径 / 短径 ≥ 2？
  否 → 翼
  是 → 基底宽度 ≤ 长度 1/3？
          是 → 棘
          否 → 宽基底棘（blade 型）→ 仍为棘，form=blade
```

### 9.3 壳 vs 顶端部

```
存在深水平沟？
  是 → 沟的最低点连线为下界
  否 → 存在横带？
          是 → 第一条横带中心线为下界
          否 → 翼基连线为下界，记 apical_boundary_basis=wing_base
```

### 9.4 开口 vs 孔（待定项 #1 的暂定规则）

```
Q1. 位于壳的端部（基部或近远端）？
    否 → pore
    是 → Q2
Q2. 直径 > 壳体局部宽度的 1/10？
    是 → aperture
    否 → Q3
Q3. 是壳体的唯一主通道？
    是 → aperture
    否 → pore
```

> **暂定规则**，P0 试标后用 30 张图校准。校准前若 Q2/Q3 冲突，取 `aperture`（保守，因主开口的测量价值更高）。

### 9.5 棘跨壳壁分界（Won 1991 情形）

```
棘的基部跨在 apical_portion 与 shell 的分界上？
  是 → 棘仍独立建实例；
       apical_portion / shell 的分界按壳壁自身的横带/深沟走，不沿棘走
```

### 9.6 忽略区优先级

```
ignore_region 优先级 = 最高
核心类（shell / apical_portion / 翼 / 棘 / aperture）像素互斥
辅助类（A1–A5）可与核心类重叠
landmark 点不得落在 ignore_region 内
```

---

## 10. 歧义仲裁决策表

| # | 歧义情形 | 仲裁规则 | 依据 |
|---|---|---|---|
| 1 | 翼与棘判据同时成立 | 取基底宽度更大者；若仍相等 → 记 issue，交领域专家 | 2.3 节 |
| 2 | 腹/背无法判定 | 置 `orientation_known=false`，翼不分配侧别（批量层例外：可保留启发式 `dorsal_side`，但必须置 `orientation_known=false` 并登记 issue） | 2.3 节 |
| 3 | 背膨 vs 背翼 | 有独立边缘 → 背翼；无 → 属性 | 4.4 节 |
| 4 | 两个开口大小相近 | 都标 aperture，分别建实例 | 4.6 节 |
| 5 | 横带与壳肋方向接近 | 成组且平行壳宽 → 横带；单条且斜向 → 壳肋 | 5.1/5.3 节 |
| 6 | 凹坑 vs 小孔 | 穿透壳壁 → 孔；不穿透 → 凹坑；无法判断 → 凹坑 | 5.2/5.5 节 |
| 7 | 壳体被胶结物覆盖 | 覆盖区标 ignore，壳壁按可见部分标，记 `shell_occluded=true` | 4.7 节 |
| 8 | 同一图两个标本 | 各自建实例；图级属性按主标本填，另记 `multi_specimen=true` | 2.4 节 |
| 9 | 顶端部无深沟也无横带 | 用翼基连线，记 `apical_boundary_basis=wing_base` | 4.2 节 |
| 10 | 棘极短（< 壳宽 1/5） | 不建 spine，记表面纹饰 | 4.5 节 |
| 11 | 图像过曝区覆盖壳壁 | 过曝区标 ignore，其余照常标 | 2.1 节 |
| 12 | 比例尺与图内文字重叠 | 都标 ignore | 4.7 节 |

---

## 11. 质量控制

### 11.1 双标与仲裁流程

```
1. 抽样：每个 literature_id 至少抽 10%，且覆盖该文献的全部 view 类型
2. 双标：anno1 与 anno2 独立标注，互不可见
3. 计算：核心类 Dice、辅助类 α、属性 κ
4. 分歧定位：Dice < 0.90 的图 → 逐类比对掩膜差集
5. 仲裁：第三人裁定，产出 adjudicated 版本
6. 手册修订：若分歧源于规则不清 → 修订本手册并升版
7. 再抽检：修订后重抽 10%，确认分歧率下降
```

### 11.2 一致性指标与阈值

| 对象 | 指标 | 目标 | 不达标处理 |
|---|---|---|---|
| 核心类边界 | 双标 Dice | ≥ 0.90 | 逐类分析差集，修订边界规则 |
| 核心类存在/不存在 | Krippendorff's α | ≥ 0.85 | 重写判据 |
| 辅助类 | Krippendorff's α | ≥ 0.70 | 考虑降级为可选或删除 |
| landmark | ICC(2,1) | ≥ 0.90 | 重审 7.3 节规则 |
| 属性（view/preservation） | 加权 κ | ≥ 0.75 | 细化 2.3 节流程 |

### 11.3 抽检与返工

| 阶段 | 抽检比例 | 返工阈值 |
|---|---|---|
| P0 试标 | 100% 双标 | 任一核心类 Dice < 0.90 |
| P2 主标注 | 10% 双标 | 单图核心类 Dice < 0.85 |
| P3 辅助类 | 10% 双标 | 辅助类 α < 0.70 |
| P4 landmark | 20% 重复测量 | ICC < 0.90 |

**批量返工规则**：若同一标注者的图中有 > 15% 低于阈值，该标注者的全部图退回重标，并复核其是否误解了某条规则。

### 11.4 质检清单（逐图勾选）

```
[ ] 壳体完整在画面内（或已记 specimen_state=partial）
[ ] ignore_region 已覆盖比例尺、文字、胶结物
[ ] shell / apical_portion / 翼 / 棘 / aperture 像素互斥
[ ] 棘未画进 shell
[ ] 翼基处 shell 已截断
[ ] apical_portion 与 shell 互补
[ ] aperture 与 pore 未混淆
[ ] 每个 spine 都填了 position
[ ] landmark 未落在 ignore_region 内
[ ] landmark 未包含棘
[ ] pixel_size_um 已填（或已记 scale_bar_present=false）
[ ] 10 个图像属性全部填写
[ ] literature_id / specimen_id 命名规范
```

---

## 12. 常见错误 Top 20

| # | 错误 | 为什么错 | 正确做法 |
|---|---|---|---|
| 1 | 把腹翼算进 shell | 拉长 HS/W2 | 翼基截断 |
| 2 | 把棘画进 shell | 违反铁律 1 | 扣除 |
| 3 | P1 点在棘尖 | 壳高被棘拉长 | P1 在棘基部 |
| 4 | 切线穿过棘 | P2/P3 偏移 | 先排除棘 |
| 5 | 腹背判反 | 污染"腹翼更发达"特征 | 用 2.3 节判定 |
| 6 | 把背膨标成 dorsal_wing | 无独立边缘 | 记属性 |
| 7 | 把翼基小孔标成 aperture | 尺度差一个数量级 | 标 pore |
| 8 | 用 spine_projection 类 | 投影不可判定 | 用 spine + position |
| 9 | 把内部杆标成 shell | 内部杆不是壳壁 | 归内部结构类 |
| 10 | 沿皱褶把 shell 切碎 | 连续壳壁 | 整片连通 |
| 11 | 比例尺留空不标 | 被学成"壳" | 标 ignore_region |
| 12 | ignore 与 shell 重叠 | 破坏互斥 | 先画 ignore |
| 13 | 混用 Ito 与 Kuwahara 的宽度 | 两套数据不可比 | 显式重命名 |
| 14 | 无尺度仍做 landmark | 绝对测量无意义 | 只做分割 |
| 15 | 把单条皱褶当横带 | 横带成组出现 | 需成组 |
| 16 | 把壳肋当横带 | 方向不同 | 斜向 = 壳肋 |
| 17 | 把保存孔洞当凹坑 | 保存孔洞伴裂纹 | 记 issue 或 ignore |
| 18 | P6 取 P4–P5 中点 | 壳高系统性偏小 | 取真实垂足 |
| 19 | 顶端部无沟时随手画线 | 无依据 | 用翼基连线并记录依据 |
| 20 | 命名不规范（缺 literature_id） | 破坏分组交叉验证 | 按 3.2 节命名 |

---

## 13. 进度与分工

### 13.1 阶段划分

| 阶段 | 内容 | 图量 | 单图耗时 | 产出 |
|---|---|---|---|---|
| P0 | 试标 + 双标 + 手册修订 | 50 | 6–8 min | 一致性基线、v1.1 手册 |
| P1 | 核心 7 类 + 属性 | ≥ 800 | 6–8 min | 分割训练集 |
| P2 | 辅助类 A1–A5 | ≥ 800 | +3–5 min | 辅助任务训练集 |
| P3 | landmark P1–P6 | ≥ 300（仅 complete/lateral） | +3–4 min | 测量任务训练集 |
| P4 | 内部结构（若数据存在） | 待定 | 8–10 min | 透射光任务训练集 |

### 13.2 分工建议

- **标注员**：按 `literature_id` 分工，避免同一文献被不同人标出系统性差异；
- **仲裁人**：领域专家（能读文献、能判断腹背与翼棘）；
- **质检人**：不与标注员重叠；
- **测量复核**：landmark 的第二次采集由不同人完成。

---

## 附录 A 一页速查卡（可打印）

```
┌─────────────────────────────────────────────────────────────┐
│  RadioSegNet 标注速查卡  v1.0                                │
├─────────────────────────────────────────────────────────────┤
│  顺序：ignore → shell → apical_portion → 腹翼 → 背翼        │
│        → 棘 → aperture → 辅助类 → P1–P6 → 属性              │
│                                                             │
│  铁律：① 翼/棘/顶端部 与 shell 互斥                        │
│        ② 棘不参与测量                                       │
│        ③ 无尺度不进测量集                                   │
│                                                             │
│  核心 7 类：shell | apical_portion | ventral_wing           │
│            dorsal_wing | spine | aperture | ignore_region   │
│  辅助 5 类：transverse_band | surface_hollow | caveal_rib   │
│            constriction | pore                              │
│                                                             │
│  P1 顶端部顶点（棘基部）                                    │
│  P2 平行 P1–P4 的切线在腹侧切点                             │
│  P3 平行 P1–P5 的切线在背侧切点                             │
│  P4 壳体基部腹端   P5 壳体基部背端                          │
│  P6 P1 向 P4–P5 作垂线的垂足                                │
│  slimness = A2 + A3 − A1                                    │
│                                                             │
│  停手条件：壳被纵切 / 翼棘难分 / 两个大开口 / 无焦点        │
└─────────────────────────────────────────────────────────────┘
```

---

## 附录 B 术语对照表

| 中文 | English | 其他语言 | 出处 |
|---|---|---|---|
| 壳体/壳壁 | shell, test, lamellar shell | 殻 | 全部 |
| 顶端部/顶锥 | apical portion, apical cone, Apicalkegel | 頂端 | Ito 2018; Kozur 1981; Takemura 1999 |
| 腔室（壳斗） | cavea | — | Won 1991; Kozur 1981 |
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
| 小梁 | trabecula | — | Holdsworth 1969; Won 1991 |
| 颊/垫 | patagium | — | Aitchison 1993 |
| 壳高 | HS, height of shell | — | Kuwahara 1992; Ito 2018 |
| 顶端长 | LA, length of apical part | — | Kuwahara 1992 |
| 翼后长 | LW, length from wing to aperture | — | Kuwahara 1992 |
| 壳宽 | W1/W2/W3, shell width | — | Kuwahara 1992; Ito 2018 |
| 弯曲角 | AA, bending angle of apical part | — | Kuwahara 1992 |
| 瘦度 | slimness = A2 + A3 − A1 | — | Ito 2018 |

---

## 附录 C 与 `radiosegnet_label_schema_v1.yaml` 的字段映射

| 手册对象 | YAML 路径 | 导出字段 |
|---|---|---|
| 核心类 | `core_classes[].id` | `categories[].name` |
| 辅助类 | `aux_classes[].id` | `categories[].name` |
| 内部结构类 | `internal_classes.items[].id` | `categories[].name` |
| 棘属性 | `core_classes[spine].attributes` | `annotations[].attributes` |
| 图像属性 | `attributes[].id` | `images[].attributes` |
| landmark | `landmarks.items[].id` | `landmarks[].points` |
| 派生量 | `landmarks.derived[].id` | 由脚本计算，不导出为标注 |
| 排除项 | `excluded[].id` | 不出现在导出中 |
| 一致性目标 | `protocol.targets` | `quality[]` |

---

## 附录 D 完整判定决策表

```
D1  像素是否属于 ignore_region？        是 → ignore_region（结束）
D2  是突起吗？                          否 → shell
D3  突起长径/短径 ≥ 2 且基底 ≤ 长度1/3？ 是 → spine（填 position/form）
D4  基底 > 长度1/3 且扁板状？            是 → 翼（腹→ventral_wing，背→dorsal_wing）
D5  位于壳端部且为主通道？               是 → aperture
D6  位于壳端部但尺度小？                 是 → pore（填直径）
D7  位于壳顶且下界为深沟/第一条横带？     是 → apical_portion
D8  以上皆否                              → shell

E1  采集 landmark 前置检查（complete + lateral + 有尺度）
E2  排除棘后的掩膜 → 计算 P4/P5/P1
E3  外公切线（平行 P1–P4 / P1–P5）→ P2/P3
E4  P1 向 P4–P5 作垂线 → P6
E5  人工确认（±3 px），超差记 issue
E6  重复采集 → ICC ≥ 0.90 通过
```

---

## 附录 E 图版索引

> 以下路径相对于本文件所在目录（`docs/`）。

**S1 · 标注布局示意**（自制，可公开）

`../assets/label_schematic.svg` / `.png`

![标注布局示意](../assets/label_schematic.png)

含 C1–C7、A1–A5、P1–P6 与外公切线，对照第 4–7 节。

**P1 · Kuwahara & Sakamoto (1992) Plate 2**

`../assets/plate_kuwahara1992_plate2_sem.png`

![Kuwahara 1992 Plate 2](../assets/plate_kuwahara1992_plate2_sem.png)

SEM 整壳 12 例。用途：翼、横带、壳壁连续性的直观样例。

**P2 · Ito et al. (2018) Figure 6** —— landmark SOP 的原始定义图

`../assets/fig_ito2018_p6.png`

![Ito 2018 Figure 6](../assets/fig_ito2018_p6.png)

P1–P6 几何模型 + 正常型（b）/膨大型（c）实例。对照第 7 节。

**P3 · Kuwahara & Sakamoto (1992) Fig. 3**

`../assets/fig_kuwahara1992_fig3_measurements.png`

![Kuwahara 1992 Fig 3](../assets/fig_kuwahara1992_fig3_measurements.png)

HS/LA/LW/W1/W2/W3/AA 示意。对照 7.6 节映射表。

**P4 · Kuwahara & Sakamoto (1992) Plate 3**

`../assets/plate_kuwahara1992_plate3_sem.png`

![Kuwahara 1992 Plate 3](../assets/plate_kuwahara1992_plate3_sem.png)

补充形态对照。

**P5 · Ito et al. (2018) 形态描述图版**

`../assets/fig_ito2018_p5.png`、`../assets/fig_ito2018_p7.png`

顶端部、翼、棘、横带的真实样例。

> **版权提示**：图版 P1–P5 来自已发表文献，仅用于内部标注培训与一致性校准，**不得**随数据集公开发布。对外发布时只保留 S1（自制示意图）。

---

## 附录 F 待修订项（v1.1 必须处理）

| # | 项 | 修订依据 |
|---|---|---|
| 1 | 孔 vs 开口的直径阈值（9.4 节） | P0 试标 30 张图校准 |
| 2 | 背膨是否建实例（4.4 节） | 仲裁结论 |
| 3 | 极短刺（< 壳宽 1/5）的归属（4.5 节） | P0 试标中的实际出现频率 |
| 4 | 背膨/背隆起的表达（8 节 AT10） | 仲裁结论 |
| 5 | 是否引入 `patagium` 为辅助类 | 是否有 Pseudoalbaillella 数据 |
| 6 | 透射光数据是否存在（第 6 节是否启用） | 数据源确认 |
| 7 | `dimorphism_type` 在其他种上的阈值（8 节） | 本数据集自身的 slimness 分布 |
| 8 | 双标一致性实测值回填（11.2 节） | P0 结果 |
