# Gate A 视觉方案与高清图生产约定

## 1. 已启动/已使用的插件与工具

- **绘图插件：** `diagram-design`（已安装并启用）。Gate A 用它定义的图表规则生成数据图样张；正式 2D 架构图与数据图沿用同一无障碍 SVG 契约、色板与字号体系。
- **3D 设计插件：** `cq-viewer`（已安装并启用，本轮已打开并处于运行状态）。建模引擎使用 `text-to-cad` 技能所依赖的 build123d / STEP 工作流。
- **已生成的 3D 资产：** `figures/source/architecture_concept.step`、`figures/source/architecture_concept.glb`、`figures/source/render_architecture.py`。
- **Gate A 已渲染样张：**
  - `figures/preview/prefill_sample.png`（4,000×2,400，600 dpi 元数据；native debug；P0 外推用斜线填充与 PROJECTED 标注）
  - `figures/preview/architecture_concept_white_model.png`（3,600×2,700；概念爆炸视图；图注与样张均写 conceptual / not to scale）

**兼容性说明（不影响视觉方案确认）：** 本地 OCP 8.0.1.1 与 `text-to-cad` 的 `cadgen` 快照加载器存在两处 API 不兼容（`TDF_LabelSequence` 与 `TopoDS.Face_s`）。因此 STEP/GLB 由 build123d 直接导出，Gate A 白模用同一几何的确定性正交渲染器输出；`cq-viewer` 已打开运行，正式版若其运行环境修复则切回 `cq-viewer` 快照，否则保留现渲染器并在图注中只声明“模型由参数化 CAD 几何生成”。两种路线都不改变分层、接口和视觉语义。

## 2. 色板与字体（待 Gate A 确认）

**打印友好色板（灰度安全）：**

| 角色 | 色值 | 用途 |
|---|---|---|
| paper | `#FCFCF8` | 图底 |
| ink | `#1F2933` | 标题、主文字 |
| muted | `#5B6776` | 轴标、次级文字 |
| grid | `#DFE3E8` | 网格与分隔线 |
| measured fill | `#D7DEE5` | 实测非焦点柱/块 |
| measured stroke | `#54606D` | 实测轮廓 |
| accent | `#C24E2A` | 单一焦点（P3c、C ABI 边界） |
| projected hatch | `#F4EFE8` + `#8A705C` 斜线 | 外推/推算基线，不得与实测同形 |
| tier | `#D8C7B4` | 3D 中的 Tier0–Tier3 块 |

**字体：** 2D 图用 Segoe UI / Helvetica Neue / Arial（正文）与 IBM Plex Mono / Consolas（数值与标签）；3D 渲染用 DejaVu Sans。正式图统一嵌入字体或转矢量，避免版面软件替换。

## 3. 六图规划

| 图 | 内容 | 生产工具 | 数据/证据 | 关键约束 |
|---|---|---|---|---|
| Fig. 1 | 3D 概念爆炸图：应用/服务 → MoonBit 控制面 → 统一 GPU 引擎 → C ABI stub → 驱动 → 硬件；侧边 Tier0–Tier3 | build123d + 正交渲染（或 cq-viewer 快照） | 架构文字来自源 §2.2；不引入新数字 | 图注必须写 “conceptual exploded view; not to scale; logical layers only”；ABI 层为唯一强调色 |
| Fig. 2 | 2D 分层架构与 99 个 extern "C" ABI 边界 | diagram-design 架构图 | E-ABI、E-PTX、E-CODE-MB、E-CODE-C | 不画成物理芯片布局；箭头表示调用/数据流 |
| Fig. 3 | 四级权重层级、GIDX 直连 GGUF、容量预算 | diagram-design 数据流/架构图 | E-BUDGET、E-GEMMA、E-MED、E-MINI、E-QWEN4、E-NAN | 区分“文件大小 / Tier0 / Tier1 预算 / 每 token 活跃字节” |
| Fig. 4 | 容量包络：模型文件 9.12–21.27 GB vs 8 GB 标称显存 / Tier0 / Tier1 | diagram-design 堆叠/对数坐标图 | E-RANGE、E-GPU、E-QWEN4、E-HY、E-MED、E-GEMMA、E-MINI | 对数轴需明确标 log；不得把文件大小画成显存占用 |
| Fig. 5 | 带宽锚点：Nanbeige effective bandwidth vs D2D 两说 vs NVMe 观测 | diagram-design 柱/区间图 | E-BW、E-D2D、E-NVME | 145–149 摘要区间与 147.4/137.9 点值并存；脚注解释 |
| Fig. 6 | MedGemma prefill 消融：64/512，双面板；P0 外推独立斜线/空心 | diagram-design 分组柱状图 | E-P64、E-P512、E-EXTRA、E-SPEED | P0 不参与实测加速比；标注 projected 与公式 |

## 4. 高清与版式规格

- 位图宽度 ≥4,000 px（按 6.5–6.7 in 印刷宽度约 600 dpi），或直接交付矢量 PDF/SVG；PNG 写入 600 dpi 元数据。
- 2D 图同时交付：`figures/figN_*.pdf`（矢量）、`figures/figN_*.png`（600 dpi）、`figures/source/figN_*.svg` 与 HTML（如适用）。
- 3D 图交付：`figures/fig1_architecture_3d.png`（≥4,000 px 宽）、`figures/source/architecture_concept.step`、`.glb`、`render_architecture.py`。
- 图内最小字号：按 6.5 in 印刷宽度不小于 7 pt；轴标与图例不小于 7 pt，主数值不小于 8 pt。
- 灰度检查：关闭彩色后仍能通过填充、轮廓、斜线与标签区分实测/焦点/外推。

## 5. 数据完整性

- 所有入图数值必须回指 `stage1_evidence_ledger.md` 的 E-ID。
- 图不新增源文档之外的性能数字；坐标轴上限、刻度是版式选择，不构成数据。
- 误差/区间：若源文档给出范围则画范围；只有一个值时在图注写 “single reported run”。
- 3D 图不包含任何量化比例、尺寸或物理含义；“not to scale” 为强制图注。

## 6. 待确认

请确认：六图顺序、3D 视角与配色、色板/字体、Fig. 1 的 “conceptual; not to scale” 图注、以及 Fig. 4 采用对数坐标是否可接受。确认后进入第 3 阶段文献池闭卷与正文撰写。
