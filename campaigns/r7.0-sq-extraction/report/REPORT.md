# R7.0 Report: measured SAXS curves, the form factor, and S(q) extraction
# R7.0 报告：实测 SAXS 曲线、形状因子 P(q) 与 S(q) 提取

Work done 2026-11-05, report written 2026-11-30. Branch `claude/charming-euler-ef92lh`.
Code: `campaigns/r7.0-sq-extraction/` (`sq_extraction.py`, `report/make_figures.py`), tests: `tests/test_r70_sq_extraction.py`.

工作完成于 2026-11-05，报告写于 2026-11-30。分支 `claude/charming-euler-ef92lh`。
代码：`campaigns/r7.0-sq-extraction/`（`sq_extraction.py`、`report/make_figures.py`），测试：`tests/test_r70_sq_extraction.py`。

---

## 1. Summary · 摘要

**English**

- Only the **data side** was examined: how S(q) is extracted from measured I(q). **No metric and no part of the BO pipeline was changed.**
- The form-factor file used today (`formfactors/sasmodels_sphere_fit.txt`) is a SasView sphere fit of **bare silica** (R = 134.21 Å, pd 0.100) that still carries SasView's **default background 0.001**. It does **not** match the particles of the Huat collection: in all 42 measured curves, the dispersed controls included, the form-factor minima and maxima sit 3–8 % higher in q.
- The collection contains its own reference: **17 unbridged samples (`bridge_00`) are dispersed (S ≈ 1)**. Their joint sphere fit gives R = 123.49 Å, pd = 0.127 (diameter 24.7 nm, the `d_si = 24.6` nm the simulation already uses). A sphere is not exact, so a measured correction r(q) from the same 17 curves is applied in q 0.015–0.075.
- With this divisor the fake features largely disappear. The RMS of the sample-averaged S around the first form-factor minimum (q 0.026–0.045) drops from 0.353 (current extraction) to 0.061. The high-q tail goes from 0.91–1.31 to 1.01–1.08. No curve has the second peak group above its first peak any more.
- Consequences for the metric:
  - The **height of the first peak is not fixed by the data**: it changes by a factor 1.3–1.7 between defensible divisors, while the peak positions do not move.
  - The band around the first form-factor minimum (q ≈ 0.026–0.045), which also holds the merge of the two detector distances, stays the least reliable part.
  - Dispersed controls also rise at low q (q < 0.012), so that region is not pure structure.
- A figure of the paper (panel A) shows the same sphere fit as the file. The plotted curve has no background, and it differs in shape in a way consistent with about 14 % Δq/q resolution smearing.

**中文**

- 这次只研究了**数据处理**这一侧，也就是怎样从实测 I(q) 得到 S(q)。**metric 和 BO 流程都没有改动。**
- 现在用的形状因子文件（`formfactors/sasmodels_sphere_fit.txt`）是 SasView 对**裸 silica** 的球模型拟合（R = 134.21 Å，pd 0.100），里面还带着 SasView 的**默认背景 0.001**。它和 Huat 这批样品的颗粒**对不上**：42 条实测曲线（包括分散的对照样品）的形状因子极小、极大位置，都比它高 3–8 %。
- 这批数据自带参照：**17 条没有 bridge 的样品（`bridge_00`）是分散的（S ≈ 1）**。对它们做联合球拟合，得到 R = 123.49 Å，pd = 0.127，直径 24.7 nm，正好是模拟里已经在用的 `d_si = 24.6 nm`。球模型不完全准确，所以在 q 0.015–0.075 内再乘一个从这 17 条曲线实测得到的修正 r(q)。
- 用这个 P(q) 去除后，假特征基本消失：
  - 样品平均 S 在第一个形状因子极小附近（q 0.026–0.045）偏离 1 的 RMS，从 0.353（现有提取）降到 0.061。
  - 高 q 尾部从 0.91–1.31 收拢到 1.01–1.08。
  - 不再有任何一条曲线出现"第二组峰高于第一峰"。
- 对 metric 的启示：
  - **第一峰的高度没有被数据唯一确定**：在几种合理的 P(q) 之间相差 1.3–1.7 倍，峰位不变。
  - 第一个形状因子极小附近（q ≈ 0.026–0.045）同时也是两段探测距离的拼接点，始终是最不可靠的一段。
  - 分散对照在低 q（q < 0.012）也会上翘，所以这一段不全是结构信息。
- 论文图（A 图）里的黑线和这个文件是同一个球拟合。图上那条线不带背景，形状上的差别和约 14 % Δq/q 的分辨率展宽一致。

---

## 2. Why this was done · 为什么做这项工作

**English**

The `shift_rmse` (align + RMSE) metric works on virtual (simulated) targets but fails on measured S(q). The problems seen on measured curves were:

1. the first peak is not the highest, so the second peak can be taken for the first, and a high second peak inflates the RMSE;
2. S(q) does not level off at 1 at high q;
3. two peaks merge into a trapezoid with a saddle;
4. RMSE cannot tell a dispersed (flat) simulated S(q) from one with the right peaks at the wrong height.

Measured S(q) here is computed as S = I(q) / P(q), so any error in P(q), in the background or in the normalization creates features that are not structure. Before designing a metric that is robust to "noise", we checked which of these features are real and which come from the extraction. Otherwise the metric would be tuned to reproduce artifacts.

**中文**

`shift_rmse`（对齐 + RMSE）在虚拟（模拟）target 上好用，到了实测 S(q) 上就出问题。实测曲线上看到的问题是：

1. 第一峰不是最高的，第二峰可能被当成第一峰，偏高的第二峰也会把 RMSE 抬高；
2. S(q) 在高 q 不归一到 1；
3. 两个峰合成一个带马鞍的梯形；
4. RMSE 分不清"分散（平的）模拟 S(q)"和"峰位对、峰高错"的模拟 S(q)。

这里的实测 S(q) 是用 S = I(q) / P(q) 算出来的，所以 P(q)、背景或归一化的任何误差，都会制造出不属于结构的特征。在设计一个对"噪声"稳健的 metric 之前，需要先弄清楚哪些特征是真的、哪些是提取过程造成的。否则 metric 就会被调成去复现这些假特征。

---

## 3. Tools · 使用的工具

| Tool · 工具 | Used for · 用途 |
|---|---|
| Python 3, NumPy, SciPy (`least_squares`, `savgol_filter`, `find_peaks`, `interp1d`) | fits, smoothing, peak search · 拟合、平滑、找峰 |
| Matplotlib | all figures · 所有图 |
| Pillow | digitizing the paper figure from its PNG · 从论文图 PNG 中取数 |
| pytest | 12 tests in `tests/test_r70_sq_extraction.py` · 12 个测试 |
| Repository code · 仓库已有代码 | `scattering.extract_exp_sq` (current extraction, for comparison · 现有提取，用于对比), `metrics.detect_first_peak` |
| New module · 新模块 `sq_extraction.py` | `load_iq`, `sphere_pd` (SasView sphere, Gaussian pd, 3σ / 35 points), `audit_formfactor`, `find_merge`, `implied_distance_mm`, `seam_ratio`, `iq4_extrema`, `fit_formfactor_joint` (shared R, pd; per-curve scale c and background B ≥ 0; optional fixed R, pd and correction), `empirical_correction`, `extract_sq` (S = (I − B)/(c P), σ_S), `mean_s_artifact`, `peak_fwhm`, `resolution_fwhm`, CLI |
| `report/make_figures.py` | figures 1–4 and `report/data/report_numbers.json` · 图 1–4 及数字核对文件 |
| Web search · 网络搜索 | Xenocs Xeuss 3.0 configuration and resolution · Xeuss 3.0 配置与分辨率 |

The work ran in a cloud container. SciPy, Matplotlib, Pillow and pytest were installed there. The GSD / MC-DFM / APDist imports of `scattering.py` and `metrics.py` are not used by the extraction path and are replaced by empty modules when missing, as in `tests/conftest.py`.

工作在云端容器里进行，容器里安装了 SciPy、Matplotlib、Pillow 和 pytest。`scattering.py` 和 `metrics.py` 中对 GSD / MC-DFM / APDist 的导入在提取路径上用不到；缺失时会像 `tests/conftest.py` 那样换成空模块。

---

## 4. Data · 测试的数据

| Data · 数据 | Where · 位置 | Content · 内容 |
|---|---|---|
| R4 measured I(q) · R4 实测 I(q) | `campaigns/r4-measured/data/` | 6 curves `[q, I, σ]`; byte-identical to the same files in the collection · 6 条，与数据集中同名文件逐字节相同 |
| Huat room-temperature collection · Huat 室温数据集 | `Experimental_Data/Huat/SAXS_data_rt_Collection/` (uploaded by the author on 2026-11-05 · 作者 2026-11-05 上传) | 42 I(q): C_anchor {20, 60, 100, 140} × NaCl {0, 10, 20, 30, 40} mM × bridge {0, 20} bp, plus bridge 40 and 80 bp at C100 / 10 mM |
| Other data · 其他数据 | `.../other data/` | three `_scaled` files = originals × 0.594 (σ not scaled); one `_sweep` = a second measurement of C100 / 10 mM / L20 · 三个 `_scaled` 是原数据 × 0.594（σ 未缩放）；`_sweep` 是 C100 / 10 mM / L20 的第二次测量 |
| Form-factor file · 形状因子文件 | `formfactors/sasmodels_sphere_fit.txt` (md5 `f7be827a…`, same as `Experimental_Data/sasmodels_sphere_fit.txt`) | SasView fit of bare silica at 2 mg/mL (confirmed by the author) · 2 mg/mL 裸 silica 的 SasView 拟合（作者确认） |
| Simulated S(q) · 模拟 S(q) | `campaigns/inverse/inverse-targets/*/cpu/target_sq.npy`; R3.2 / R5.1 grid figures | peak-width reference · 峰宽参照 |
| Paper figure · 论文图 | PNG supplied by the author; digitized line in `report/data/figA_black_line_digitized.csv` · 作者提供；取数结果存于该 CSV | panel A: bare silica and silica + DOPC bilayer with the sphere model · A 图：裸 silica、silica + DOPC 双层及球模型 |

The `10mM_Subset` / `10mM_Subset_trimmed` folders were not used, at the author's request.
按作者要求，没有使用 `10mM_Subset` / `10mM_Subset_trimmed` 文件夹。

---

## 5. Steps, results and findings · 步骤、结果与发现

### 5.1 The current extraction on the six R4 curves · 现有提取在 R4 六条曲线上的表现

**English**

The current extraction (`scattering.extract_exp_sq`) divides I(q) by the form-factor file, after scaling the file to the data in q 0.02–0.03 Å⁻¹ (`trim_tail = 200`).

- In 4 of 6 curves the group of peaks at q ≈ 0.026–0.031 is higher than the first peak (one is a tie, 1.53 vs 1.52).
- That group sits at the **same absolute q** in every sample, although q1 runs from 0.0105 (L80) to 0.0139. A structure peak would move with q1.
- It lies just below the first minimum of the file (q ≈ 0.033). There |d ln P / d ln q| is 8–12, against 1.6 at the first peak, so a 1 % size error gives an 8–12 % error in S there.
- The high-q level of S is 0.94–1.31.

**中文**

现有提取（`scattering.extract_exp_sq`）把形状因子文件在 q 0.02–0.03 Å⁻¹ 内缩放到数据上，再用 I(q) 去除（`trim_tail = 200`）。

- 6 条里有 4 条，q ≈ 0.026–0.031 的那组峰比第一峰高（其中一条打平，1.53 对 1.52）。
- 尽管 q1 从 0.0105（L80）变到 0.0139，这组峰在每个样品里都落在**同一个绝对 q** 上。如果是结构峰，它应该跟着 q1 移动。
- 它紧贴文件的第一个极小（q ≈ 0.033）。这里 |d ln P / d ln q| 达到 8–12，而第一峰处只有 1.6，所以 1 % 的尺寸误差在这里就造成 8–12 % 的 S 误差。
- 高 q 处的 S 在 0.94–1.31 之间。

![Figure 1](figures/fig1_current_extraction_r4.png)

*Figure 1. S(q) of the six R4 curves as the BO objective builds it today. Orange: merge of the two detector distances. Green dashed: first minimum of the form-factor file. Green curve: the file (log scale, right axis).*
*图 1：BO 目前使用的 R4 六条 S(q)。橙线：两段探测距离的拼接点；绿虚线：形状因子文件的第一个极小；绿色曲线：形状因子文件（对数坐标，右轴）。*

A regression of ln S on the two derivatives ∂ln P/∂ln R and ∂ln P/∂pd in q 0.033–0.050 explains 93–95 % of the variance in every curve. All six curves need the same mismatch: δ ln R ≈ −4.9 % to −6.7 %, δpd ≈ +0.03.

在 q 0.033–0.050 区间，把 ln S 对 ∂ln P/∂ln R 和 ∂ln P/∂pd 两个导数做回归，每条曲线都能解释 93–95 % 的方差。六条曲线需要的失配量都一样：δ ln R ≈ −4.9 % 至 −6.7 %，δpd ≈ +0.03。

### 5.2 The form-factor file · 形状因子文件

**English**

- The file is reproduced exactly (ln residual 1e-13) by `scale × sphere(R = 134.21 Å, Gaussian pd = 0.100, 3σ / 35 points) + 0.001`. The 0.001 is SasView's default background; it is 14 % of the divisor at q = 0.075 and 24 % at q = 0.090.
- Its q grid is the union of measured q grids: 167–184 points of each R4 file are in it.

**中文**

- 这个文件可以被 `scale × sphere(R = 134.21 Å，Gaussian pd = 0.100，3σ / 35 点) + 0.001` 完全复现（ln 残差 1e-13）。0.001 是 SasView 的默认背景值，它在 q = 0.075 处占除数的 14 %，在 q = 0.090 处占 24 %。
- 它的 q 网格是多套实测 q 网格的并集：每个 R4 文件都有 167–184 个 q 点在里面。

![Form-factor audit](../out/r4/ff_audit.png)

*Figure 2. Left: the file (points), the sphere without background (blue) and the background (red). Right: share of the background in the divisor.*
*图 2：左，文件（点）、去掉背景的球模型（蓝）、背景（红）；右，背景在除数中所占的比例。*

### 5.3 The measured I(q) · 实测 I(q)

**English**

- **Two detector distances are merged.** Below q_merge = 0.026–0.030 the q step is 1.70×10⁻⁴ Å⁻¹, above it 3.40×10⁻⁴. With 75 µm pixels (Eiger2 R 1M) and Cu Kα this means 1799 mm and 900 mm. σ/I drops by a factor 4–6 at the merge.
- The intensity ratio of the two segments at the merge **cannot be determined from merged data**. Line and quadratic fits on each side give 0.86–1.37 and differ by up to 0.4 for the same file, because structure and the form-factor minimum sit right there.
- **A flat background remains.** I·q⁴ rises above q ≈ 0.07. The fitted background B is 14–30 % of I at q = 0.075. Divided by P it grows roughly as q⁴, which is what `trim_tail = 200` had removed.
- **The measurement uncertainty is not used.** `datasets.load_exp_curve` keeps only `[q, I]` and drops σ. σ/I is about 1.5 % at the first peak and 4–8 % at q 0.06–0.075.

**中文**

- **两段探测距离的数据被拼在一起。** 在 q_merge = 0.026–0.030 以下 q 步长是 1.70×10⁻⁴ Å⁻¹，以上是 3.40×10⁻⁴。按 75 µm 像素（Eiger2 R 1M）和 Cu Kα 换算，对应 1799 mm 和 900 mm。σ/I 在拼接点下降 4–6 倍。
- 两段在拼接处的强度比**无法从合并后的数据确定**。两侧分别用直线和二次曲线拟合，得到 0.86–1.37，同一个文件两种方法相差可达 0.4，因为结构峰和形状因子极小正好都在这里。
- **残留一个平背景。** I·q⁴ 在 q ≈ 0.07 以上上翘。拟合出的背景 B 在 q = 0.075 处占 I 的 14–30 %。除以 P 之后它大约按 q⁴ 增长，这正是 `trim_tail = 200` 原本切掉的部分。
- **测量不确定度没有被使用。** `datasets.load_exp_curve` 只保留 `[q, I]`，丢掉了 σ。σ/I 在第一峰处约 1.5 %，在 q 0.06–0.075 处为 4–8 %。

![I(q) audit](../out/r4/iq_audit.png)

*Figure 3. Left: I·q⁴ of the six R4 curves; dotted lines mark the merges. Right: σ/I, with the jump at the merge.*
*图 3：左，R4 六条曲线的 I·q⁴，虚线标出拼接点；右，σ/I，可以看到拼接点处的跳变。*

### 5.4 First pass: refit on the R4 curves · 第一轮：在 R4 曲线上重新拟合

**English**

We fitted `c_k P(q; R, pd) + B_k` to the six curves above the first minimum, taking S = 1 there, with R and pd shared and c_k, B_k free per curve. The result was R = 128.1 Å, pd = 0.111. Depending on the window, R ranged over 127.8–132.4 Å; per-file fits gave 127.7–128.7 Å. After the refit:

- the second group no longer exceeds the first peak;
- the dip after the first minimum disappears;
- the tail becomes 1.12–1.14.

This pass was later superseded (section 5.8): the R it gives depends on the window and on the S = 1 assumption.

**中文**

在第一个极小以上的区间、假设那里 S = 1，用 `c_k P(q; R, pd) + B_k` 拟合六条曲线：R、pd 六条共用，c_k、B_k 每条各自拟合。结果是 R = 128.1 Å，pd = 0.111。随拟合窗口不同，R 在 127.8–132.4 Å 之间；逐条单独拟合得到 127.7–128.7 Å。重新拟合后：

- 第二组峰不再高于第一峰；
- 第一个极小之后的那个谷消失；
- 尾部变成 1.12–1.14。

这一轮的结果后来被第 5.8 节取代：它给出的 R 取决于拟合窗口和 S = 1 的假设。

![First pass](../out/r4/sq_compare.png)

*Figure 4. R4 curves: current extraction (grey) vs first-pass refit (red).*
*图 4：R4 曲线，现有提取（灰）与第一轮重新拟合（红）的对比。*

### 5.5 Instrument resolution (Xenocs Xeuss 3.0) · 仪器分辨率

**English**

No published Δq/q exists for this instrument, because it depends on the collimation and the detector distance. We estimated the FWHM from three contributions: the beam size on the detector, one pixel, and the Cu Kα doublet (beam sizes as in the Xeuss presets of facility manuals, roughly 0.3 / 0.7 / 1.4 mm).

For pinhole SAXS, Δq is roughly constant in q, not Δq/q. Broadening that grows with q comes from lattice strain.

**中文**

这台仪器没有公开的 Δq/q 数值，因为它取决于准直设置和探测距离。我们用三项贡献估算 FWHM：探测器上的束斑大小、一个像素、Cu Kα 双线（束斑尺寸取设备手册里 Xeuss 预设档位，约 0.3 / 0.7 / 1.4 mm）。

对针孔 SAXS，近似不变的是 Δq，而不是 Δq/q。随 q 增大的展宽来自晶格应变。

| Beam on detector · 探测器上束斑 | Δq FWHM at 1800 mm | Δq/q at q1 ≈ 0.0135 |
|---|---|---|
| 0.3 mm | 0.69×10⁻³ Å⁻¹ | ≈ 5 % |
| 0.7 mm | 1.59×10⁻³ Å⁻¹ | ≈ 12 % |
| 1.4 mm | 3.17×10⁻³ Å⁻¹ | ≈ 23 % |

At 900 mm (above the merge) Δq is about twice as large. For comparison:

- measured first-peak FWHM: 2.8–4.3×10⁻³ Å⁻¹, i.e. FWHM/q1 = 0.26–0.33;
- saved FCC simulation targets: FWHM/q1 = 0.04;
- HS fluid target: FWHM/q1 = 0.27.

The collimation actually used is unknown, so it is open whether the instrument makes up a small or a large part of the measured width.

900 mm 段（拼接点以上）的 Δq 大约是两倍。作为对比：

- 实测第一峰 FWHM 为 2.8–4.3×10⁻³ Å⁻¹，即 FWHM/q1 = 0.26–0.33；
- 仓库里的 FCC 模拟 target：FWHM/q1 = 0.04；
- HS 流体 target：FWHM/q1 = 0.27。

实际用的是哪一档准直不知道，所以仪器在实测峰宽里占小部分还是大部分，目前还无法判断。

### 5.6 The full collection: two configurations · 整批数据：两种测量配置

| Group · 组 | Files · 文件 | Detector distance · 探测距离 | q_max | σ/I at q = 0.05 |
|---|---|---|---|---|
| Merged · 拼接 | 20: every bridged sample at 10–40 mM (18, incl. L40 and L80) + 2 unbridged · 10–40 mM 的全部组装样品（18 条，含 L40、L80）+ 2 条未加 bridge | 1800 + 900 mm | 0.143–0.150 | 2–4 % |
| 900 mm only · 仅 900 mm | 20: 17 unbridged + bridged C20/C60/C100 at 0 mM · 17 条未加 bridge + 0 mM 的 C20/C60/C100 组装样品 | 900 mm | 0.16–0.20 | 13–17 %, I about 8× lower · 强度约低 8 倍 |
| Other · 其他 | `chol_020_nacl_40_bridge_00` (900 mm with one irregular step · 900 mm，带一个不规则台阶); `chol_140_nacl_00_bridge_20` (1800 mm only, q ≤ 0.116, σ/I 37 % at 0.05 · 只有 1800 mm，q ≤ 0.116，0.05 处 σ/I 37 %) | | | |

**English**

The form-factor extrema of every one of the 42 curves lie above those of the file. Ratios to the file model (min 1, max 2, min 2, max 3), medians:

- 17 dispersed samples: 1.069, 1.052, 1.073, 1.090;
- merged bridged samples: 1.047, 1.053, 1.027, 1.037.

The **dispersed controls show the shift too**, and they have no structure. So it is the reference that differs from these particles (another silica batch, the conditions of that measurement, or the coating), not structure.

A supported bilayer with or without a DNA layer moves single extrema by −4 % to +7 % in model calculations. But the second minimum moves by only −0.5 % to 0 % in every case tried, against about +7 % measured, so the coating alone does not explain the shift.

**中文**

42 条曲线的形状因子极值位置全部高于文件模型。与文件模型之比（第一极小、第二极大、第二极小、第三极大）的中位数：

- 17 条分散样品：1.069、1.052、1.073、1.090；
- 拼接组的组装样品：1.047、1.053、1.027、1.037。

**分散对照也有这个偏移**，而它们没有结构。所以是参照本身和这批颗粒不同（另一批 silica、那次测量的条件，或包覆层），而不是结构造成的。

在模型计算中，支撑脂双层（加或不加 DNA 层）会让单个极值移动 −4 % 到 +7 %。但在试过的所有情形里，第二极小只移动 −0.5 % 到 0 %，而实测移动了约 +7 %，所以单靠包覆层解释不了这个偏移。

### 5.7 Dispersed controls as the form-factor reference · 用分散对照作为形状因子参照

**English**

Each of the 20 unbridged samples was fitted on its own (sphere R, pd, c, B in q 0.015–0.16):

- **17 are dispersed**: S = 0.98–1.02 in q 0.012–0.03, χ²_red 1.1–1.75, R = 120.9–124.9 Å, pd = 0.121–0.142.
- **C20 at 20, 30, 40 mM are aggregated**: contact peaks near q 0.03, 0.045, 0.07, and χ²_red 9.5–14.7. They are left out of the reference.
- **All dispersed samples rise below q ≈ 0.012** (median S 1.57–1.95 in q 0.004–0.012). This low-q excess has nothing to do with bridging.

The joint fit of the 17 gives **R = 123.49 Å, pd = 0.127, χ²_red = 1.39**. The diameter, 24.7 nm, equals the `d_si = 24.6` nm used as the simulation length unit.

**中文**

20 条未加 bridge 的样品逐条单独拟合（球模型 R、pd、c、B，q 0.015–0.16）：

- **17 条是分散的**：q 0.012–0.03 内 S = 0.98–1.02，χ²_red 1.1–1.75，R = 120.9–124.9 Å，pd = 0.121–0.142。
- **C20 在 20、30、40 mM 的三条发生了聚集**：在 q 0.03、0.045、0.07 附近有接触峰，χ²_red 为 9.5–14.7。这三条不纳入参照。
- **所有分散样品在 q ≈ 0.012 以下都会上翘**（q 0.004–0.012 内 S 中位数 1.57–1.95）。这个低 q 多余信号与 bridge 无关。

17 条联合拟合得到 **R = 123.49 Å，pd = 0.127，χ²_red = 1.39**。直径 24.7 nm，与模拟长度单位 `d_si = 24.6` nm 一致。

![Dispersed controls](figures/fig2_dispersed_controls.png)

*Figure 5. The 20 unbridged samples, each divided by its own sphere fit. Blue: dispersed, used as reference. Red: aggregated, left out. Shaded: fit window.*
*图 5：20 条未加 bridge 的样品，各自除以自己的球拟合。蓝：分散，用作参照；红：聚集，排除；阴影：拟合窗口。*

### 5.8 The sphere model is not exact; the configurations agree · 球模型不精确，两种配置之间没有差异

**English**

With pd held at 0.127, the fitted R depends on the window but **not on the group** (R in Å):

**中文**

把 pd 固定在 0.127 后，拟合出的 R 随窗口变化，但**不随样品组变化**（R 单位 Å）：

| Window · 窗口 (Å⁻¹) | Dispersed (17) · 分散 | Bridged, 900 mm, 0 mM (3) · 组装 | Bridged, merged (18) · 组装（拼接） |
|---|---|---|---|
| 0.033–0.12 | 125.9 | 126.3 | 126.0 |
| 0.040–0.12 | 126.4 | 127.2 | 127.3 |
| 0.045–0.14 | 128.9 | 129.3 | 129.5 |

**English**

So the two configurations share the same q calibration, and a uniform Gaussian-polydisperse sphere does not describe the coated particles exactly. The noisy 900 mm data cannot show this (χ² ≈ 1). The merged data (σ/I 2–4 %) show it as a ±20 % residual in S around the first minimum.

**中文**

可见两种配置的 q 标定是一致的，而"均匀球 + Gaussian 多分散"并不能精确描述包覆颗粒。900 mm 的数据噪声大，看不出来（χ² ≈ 1）；拼接组的数据（σ/I 2–4 %）就把它暴露成第一个极小附近 S 的 ±20 % 残差。

### 5.9 Empirical correction and comparison of divisors · 经验修正与四种除数的比较

**English**

`empirical_correction` averages (I − B)/(c P_sphere) over the 17 dispersed samples (weights 1/σ²), smooths it over 15 points, and applies it in q 0.015–0.075 with a linear taper at both ends. Above q 0.075 the dispersed data are dominated by background. The correction reaches about +30 % near q 0.045, so the divisor becomes P = P_sphere × r(q).

To compare divisors we average S over the 25 non-reference samples on an absolute q grid. Structure peaks sit at different q in different samples and partly average out; a form-factor error sits at the same q in every sample and does not. The table gives the RMS of (mean S − 1) in q 0.026–0.045:

**中文**

`empirical_correction` 把 17 条分散样品的 (I − B)/(c P_sphere) 按 1/σ² 加权平均，做 15 点平滑，只在 q 0.015–0.075 内使用，两端线性渐变回 1。q 0.075 以上分散数据由背景主导，所以不用。修正在 q 0.045 附近最大约 +30 %，于是除数变成 P = P_sphere × r(q)。

为了比较不同的除数，把 25 条非参照样品的 S 在绝对 q 网格上取平均。结构峰在不同样品里位置不同，平均后会部分抵消；形状因子误差在每个样品里都在同一个 q，不会抵消。下表是 q 0.026–0.045 内 (平均 S − 1) 的 RMS：

| Divisor · 除数 | RMS, all 25 · 全部 25 条 | RMS, merged bridged 18 · 拼接组装 18 条 | Tail S, q 0.06–0.075 · 尾部 |
|---|---|---|---|
| Current extraction (file as is, scaled in 0.02–0.03) · 现有提取 | 0.353 | 0.358 | 0.91–1.31 |
| Sphere 134.21 Å / 0.100, no background · 文件的球、去掉背景 | 0.430 | 0.427 | 1.13–1.20 |
| Sphere 123.49 Å / 0.127 · 分散样品拟合的球 | 0.112 | 0.112 | 1.14–1.22 |
| **Sphere 123.49 Å / 0.127 × correction · 加经验修正** | **0.061** | **0.067** | **1.01–1.08** |

(The tail range leaves out `chol_140_nacl_00_bridge_20`. · 尾部范围不含 `chol_140_nacl_00_bridge_20`。)

![Divisor comparison](figures/fig3_divisor_comparison.png)

*Figure 6. Top: mean S over the 25 samples for the four divisors; the shaded band is where the artifact measure is taken. Bottom: the empirical correction, raw weighted mean with errors (grey) and the smoothed, tapered correction that is used (red).*
*图 6：上，四种除数下 25 条样品的平均 S，阴影为伪影指标的计算区间；下，经验修正，灰色为加权平均原始值及误差，红色为实际使用的平滑并截断后的修正。*

![Final S(q)](../out/samples/sq_compare.png)

*Figure 7. All 25 non-reference samples: current extraction (grey) vs new extraction with the corrected form factor (red).*
*图 7：全部 25 条非参照样品，现有提取（灰）与用修正后形状因子的新提取（红）。*

### 5.10 The first-peak height is not fixed by the data · 第一峰高度没有被数据唯一确定

**English**

The scale c is set above the first minimum, so any error in the shape of P between low and high q moves S at the first peak. Maximum of the first peak for the six 10 mM curves:

**中文**

整体 scale c 是在第一个极小以上的高 q 段确定的，所以 P 在低 q 和高 q 之间形状的任何误差，都会改变第一峰处的 S。10 mM 六条曲线的第一峰最大值：

| File · 文件 | Current · 现有 | Sphere 134.2 Å | Sphere 123.5 Å | With correction · 加修正 | max / min |
|---|---|---|---|---|---|
| chol_020_nacl_10_bridge_20 | 1.07 | 1.44 | 1.55 | 1.79 | 1.67 |
| chol_060_nacl_10_bridge_20 | 1.37 | 1.44 | 1.55 | 1.79 | 1.30 |
| chol_100_nacl_10_bridge_20 | 1.59 | 1.71 | 1.86 | 2.14 | 1.35 |
| chol_100_nacl_10_bridge_40 | 1.44 | 1.74 | 1.96 | 2.24 | 1.55 |
| chol_100_nacl_10_bridge_80 | 1.76 | 1.81 | 2.06 | 2.38 | 1.35 |
| chol_140_nacl_10_bridge_20 | 1.52 | 1.93 | 2.07 | 2.39 | 1.58 |

**English**

The height varies by a factor of 1.3–1.7 while the peak positions do not move. With the corrected divisor the first peaks (1.8–2.4) come closer to the simulated ones (about 2–3.5). Part of the "dispersed vs strong peak" confusion therefore came from the extraction itself.

**中文**

峰高相差 1.3–1.7 倍，而峰位不变。用修正后的除数，第一峰（1.8–2.4）更接近模拟值（约 2–3.5）。也就是说，"分散 vs 峰太强"的混淆有一部分本来就来自提取过程。

### 5.11 The paper figure vs the file · 论文图与形状因子文件的对比

**English**

The black "Sphere model" line of panel A was digitized from the PNG. Tick marks calibrate the axes: 1 px = 0.85 % in q and 0.015 decade in I. Near the first minimum (q ≈ 0.027–0.033) the line is hidden behind data markers. Results:

- **Same fit family.** Over q 0.0033–0.09 the file, with one scale factor, follows the line within 0.034 decade RMS (about 2 px).
- **Background.** The line has none: it keeps falling as q⁻⁴ to 5.5×10⁻⁶ at q = 0.4. With the file's 0.001 background it would level off near 6.6×10⁻⁴, 39 times higher at q = 0.3.
- **Shape.** The line's second minimum is shallower and about 3 % higher in q. Two models reproduce the line within half a pixel:
  - (a) the file's sphere plus 13.9 % FWHM Δq/q smearing (RMS 0.007 decade);
  - (b) a slightly different sphere, R = 130.9 Å, pd = 0.117 (RMS 0.008).

  Constant-Δq smearing fits worse (0.017). The figure alone cannot decide between (a) and (b). (a) is what SasView draws when the data carry dQ.
- **Bilayer.** In panel A bare silica and silica + DOPC overlap, so the bilayer barely changes P(q).
- **Comparison with Huat.** The Huat dispersed samples' second minimum is still about 4 % higher in q than the paper's line (ratios to the file: line 1.032, Huat 1.073). The difference to this collection is therefore not the bilayer.

**中文**

从 PNG 中提取了 A 图里黑色 "Sphere model" 线的数据，坐标轴用刻度标定：1 像素 = q 的 0.85 %、I 的 0.015 个数量级。第一个极小附近（q ≈ 0.027–0.033）的黑线被数据点挡住了。结果如下：

- **同一个拟合。** 在 q 0.0033–0.09 内，文件乘一个缩放系数后，与黑线的 RMS 偏差为 0.034 个数量级（约 2 个像素）。
- **背景。** 黑线不带背景：它一路按 q⁻⁴ 降到 q = 0.4 处的 5.5×10⁻⁶。如果带着文件的 0.001 背景，曲线会在约 6.6×10⁻⁴ 处变平，在 q = 0.3 处高出 39 倍。
- **形状。** 黑线的第二个极小更浅、位置高约 3 %。有两个模型都能把黑线复现到半个像素以内：
  - (a) 文件的球加 13.9 % FWHM 的 Δq/q 展宽（RMS 0.007）；
  - (b) 一个略不同的球，R = 130.9 Å，pd = 0.117（RMS 0.008）。

  用恒定 Δq 展宽拟合更差（0.017）。单靠这张图分不出 (a) 和 (b)。当数据带有 dQ 时，SasView 画出来的正是 (a) 这种展宽后的曲线。
- **双层。** A 图中裸 silica 与 silica + DOPC 两组数据重合，说明双层基本不改变 P(q)。
- **与 Huat 的比较。** Huat 分散样品的第二极小仍比论文黑线高约 4 %（与文件之比：黑线 1.032，Huat 1.073）。所以和这批数据的差异不是双层造成的。

![Paper figure vs file](figures/fig4_paper_figA_vs_file.png)

*Figure 8. Left: digitized line of panel A (black), the form-factor file (red, one scale factor) and the same sphere without background (blue dashed). Right: log10(line / model) for three models; the grey band is ±1 pixel.*
*图 8：左，A 图黑线取数（黑）、形状因子文件（红，乘一个缩放系数）、同一个球去掉背景（蓝虚线）；右，三种模型下 log10(黑线/模型)，灰带为 ±1 像素。*

---

## 6. Corrections to earlier statements · 对先前说法的更正

| Earlier statement · 先前的说法 | Now · 现在 |
|---|---|
| Seam intensity ratios 1.28 / 1.20 / 0.92 · 拼接比 1.28 / 1.20 / 0.92 | Method-dependent (0.86–1.37); cannot be determined from merged data · 取决于方法，合并数据定不了量 |
| "The particles are about 5 % smaller (R ≈ 128 Å)" · "颗粒小约 5 %（R ≈ 128 Å）" | Came from the window and the sphere model; the dispersed reference gives 123.5 Å with a correction · 来自拟合窗口和球模型；以分散参照为准：123.5 Å 加修正 |
| "The two configurations may differ in q calibration" · "两种配置的 q 标定可能不同" | Not supported: same R (≈ 126 Å) in the same window · 不成立：同一窗口下 R 相同 |
| "`d_si = 24.6` nm differs from the SAXS size" · "`d_si = 24.6` nm 与 SAXS 尺寸不符" | Withdrawn: coated particles give 24.7 nm · 撤回：包覆颗粒为 24.7 nm |
| "Instrument broadening is roughly constant Δq/q" · "仪器展宽近似恒定 Δq/q" | For pinhole SAXS Δq is roughly constant; q-proportional broadening comes from lattice strain · 针孔 SAXS 近似恒定的是 Δq；随 q 增大的展宽来自晶格应变 |

---

## 7. What this means for the metric (not implemented yet) · 对 metric 的启示（尚未实施）

**English**

1. **Amplitude as a nuisance (design B).** The first-peak height changes by a factor 1.3–1.7 with the extraction. A metric should fit the contrast or scale and compare shapes, positions and relative heights, and keep a separate, signed contrast term to tell dispersed from strongly ordered.
2. **Uncertainty weighting and a weak band (design A).** Use σ, which is currently dropped. Down-weight q ≈ 0.026–0.045 (first form-factor minimum and the merge of the two distances).
3. **Low q.** The rise below q ≈ 0.012 is present in dispersed controls, so it is not purely structure.
4. **Peak widths.** The measured FWHM/q1 is 0.26–0.33 against 0.04 for FCC simulation targets. Resolution or disorder matching (design D) is needed before comparing peak heights.
5. **Thresholds** tuned on simulations (`dispersed_delta`, a prominence relative to the global maximum) do not transfer to measured curves.

**中文**

1. **把幅度当作辅助参数拟合掉（方案 B）。** 第一峰高度随提取方式变化 1.3–1.7 倍。metric 应该把对比度/scale 拟合掉，只比较形状、峰位和相对峰高；另外保留一个带符号的对比度项，用来区分"分散"和"强有序"。
2. **按不确定度加权，并降低薄弱区间的权重（方案 A）。** 使用目前被丢掉的 σ；对 q ≈ 0.026–0.045（形状因子第一个极小加拼接点）降权。
3. **低 q。** q ≈ 0.012 以下的上翘在分散对照中同样存在，不全是结构信息。
4. **峰宽。** 实测 FWHM/q1 为 0.26–0.33，而 FCC 模拟 target 只有 0.04。比较峰高之前需要先做分辨率/无序匹配（方案 D）。
5. **阈值。** 在模拟数据上调好的阈值（`dispersed_delta`、按全局最大值定的 prominence）不能直接用到实测曲线上。

---

## 8. Open questions · 待确认的问题

1. Should the R4 / 10 mM targets be switched to the new S(q) (`out/samples/*_sq.npy`)? This is the author's decision.
   是否把 R4 / 10 mM 的 target 换成新提取的 S(q)（`out/samples/*_sq.npy`）？由作者决定。
2. Simulated S(q) from R4 evaluations, from dispersed to strongly ordered, are needed to test designs A + B.
   测试方案 A + B 需要 R4 各 evaluation 的模拟 S(q)，最好从分散到强有序都有。
3. The unmerged per-distance files and the collimation setting would settle the merge scale and the resolution.
   两段距离各自未合并的原始文件和准直档位，可以确定拼接比例和分辨率。
4. Is the paper's silica the same batch as the Huat samples, and how were they measured? In the SasView project, was dQ smearing on, and was the background left at 0.001?
   论文中的 silica 与 Huat 样品是否同一批、测量条件如何？SasView 项目里是否开了 dQ 展宽、背景是否保持在 0.001？

---

## 9. Reproduce · 复现

```bash
python -m pytest -q tests/test_r70_sq_extraction.py
```

```bash
D=Experimental_Data/Huat/SAXS_data_rt_Collection
REF=$(ls $D/*_bridge_00.npy | grep -v -E "chol_020_nacl_(20|30|40)_bridge_00")
SMP=$(ls $D/*.npy | grep -v -F "$REF")
python campaigns/r7.0-sq-extraction/sq_extraction.py --ff formfactors/sasmodels_sphere_fit.txt \
    --out campaigns/r7.0-sq-extraction/out/reference --fit-window 0.015 0.16 --no-scan --write-correction $REF
python campaigns/r7.0-sq-extraction/sq_extraction.py --ff formfactors/sasmodels_sphere_fit.txt \
    --out campaigns/r7.0-sq-extraction/out/samples --fix-ff 123.4908 0.12684 \
    --ff-correction campaigns/r7.0-sq-extraction/out/reference/ff_correction.npy --old-trim-tail 200 $SMP
```

```bash
python campaigns/r7.0-sq-extraction/sq_extraction.py --ff formfactors/sasmodels_sphere_fit.txt \
    --out campaigns/r7.0-sq-extraction/out/r4 --old-trim-tail 200 campaigns/r4-measured/data/*.npy
```

```bash
python campaigns/r7.0-sq-extraction/report/make_figures.py
```

Outputs · 输出: `out/reference/` (fit, `ff_correction.npy`), `out/samples/` (`*_sq.npy` = `[q, S, σ_S]`, `summary.csv`, `fit.json`, figures), `out/r4/` (first pass · 第一轮), `report/figures/`, `report/data/report_numbers.json` (the numbers behind figures 1, 5, 6 and 8 · 图 1、5、6、8 背后的数字).

Commits · 提交: `f549a0b`, `9f987b7`, `a18a82e`, `0baab07` (merge of the uploaded data · 合并上传的数据), `0e47822`, and the commit adding this report · 以及加入本报告的提交.
