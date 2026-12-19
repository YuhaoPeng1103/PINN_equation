# 方向 A 研究进展与 AI 交接

更新至 2026-12-18。当前论文的主线是**盒域上连续 Dirichlet 薛定谔算子的严格谱计数与双侧本征值包围**。旧的 1D/2D PINN 和有限差分研究保留在补充材料。此前的 CPC 无评审结案和 JCP 桌面拒稿对应旧稿。方向 A 新稿已做独立技术复核和同宽度资源实验，当前阶段是投稿前验证。

## 接手先看

| 文件 | 用途 |
|---|---|
| [正文 PDF，17 页](../paper/main.pdf) · [LaTeX](../paper/main.tex) | 当前稿，连续谱定理、三维谱簇、同宽度资源比较、谱切片与三维间断盒势 |
| [补充材料 PDF，44 页](../paper/supplement.pdf) · [LaTeX](../paper/supplement.tex) | 保留原研究，附录 B 给出稀疏惯性证明、基线和计时协议 |
| [连续谱原始结果](../runs/continuum_spectral/results.json) | 有限深阱、三重和分裂能级、早期单块对照 |
| [最新性能与认证数据](../runs/continuum_spectral/benchmark.json) | 每次运行的截断、端点、计数、耗时、峰值内存及硬件环境信息 |
| [独立技术审查](../tmp/gatekeeper-direction-a/review.md) · [同维度复验](../tmp/continuum-performance/replay.json) | 本机核验资料，若在新 checkout 看不到 `tmp/`，可按下文复算 |
| [工程日志](engineering-log.md) | 第 41–44 节记录旧稿投稿、方向 A 升级和新增基准 |

当前交接基于 `main` 的工作区，已记录 HEAD `584cfec`。关键源码、表格、PDF 和 JSON 有尚未提交或尚未跟踪的文件。换设备或交给只能访问远程仓库的 AI 时，需要传递当前工作区或另行保存快照。`paper/submission/` 留有旧稿材料，取最新版请从上表进入。

## 已证实的结果

- **连续双侧界。** 在共形张量正弦空间中消去正定尾块 $Q(H-t)Q$，用逐模动能权重给出有限 Schur 补的双侧界。若两侧经 Arb 验证的负惯性相同，得到连续算子在该移位以下的精确计数，并排除该移位属于谱。固定低阶指标的理论区间宽度上界为 $O(M^{-4})$，正文给出条件和证明。主元符号未决、尾块正定性未证或两侧数目不同的情况须按各自的保守状态处理。
- **间断有限深阱。** 在带 Dirichlet 壁的同一盒域，用 256 个模态包围基态，宽度约 $4.60\times10^{-4}$。独立分段解析匹配根落在区间内。三组已有神经样本的正弦重建获得角正弦上界 0.024。角界的对象是共形重建。
- **三维重数和分裂。** 对称非可分余弦势在 $M=8$ 的严格三重能级区间宽约 $8.23\times10^{-10}$。同维度保留 Schur 下界、换用 Ritz 上界时宽约 $8.24\times10^{-9}$。重数由反射扇区计数与置换对称性共同确定。破坏置换对称性后验证为双重态加单态。
- **无对称分块。** 全强度不对称势在 $M=20$ 的 8000 模态单块上，三个编号区间的最大宽度约 $4.00\times10^{-12}$，四个移位的精确计数为 $1,2,3,4$。实测 54.60 s、进程峰值驻留内存 321.0 MiB，含三个区间和四个移位的认证。另在 $M=16$ 的 4096 模态单块将不对称项缩小为 $1/128$，三相邻简单能级的最近认证间隙大于 $7.33\times10^{-6}$。两例都用同维 Zimmermann–Mertins 包围复算并检查交集。最大截止处约 $4\times10^{-12}$ 的观测宽度受两端提议余量影响，不能拿它估计理论收敛阶。

最大规模的算例在单位立方体上，动能为 $-\Delta/2$，边界为齐次 Dirichlet。记 $c_\alpha=\cos(2\pi\alpha)$，则势能为 $12(c_xc_y+c_xc_z+c_yc_z)+\cos(\pi x)+2\cos(\pi y)+3\cos(\pi z)$。逐个验证第 2–4 个能级，按 1 起数。全强度算例的计数移位为 25、31.19245、31.37362、40，基线另在 42 处验证计数为 4。近三重簇保持耦合项不变，只将最后三个余弦项同时乘以 1/128。

### 相同宽度上限的资源比较

每档都要求同一非对称势的 λ₂、λ₃、λ₄ 三个区间均达标。两种算法使用相同的无分块正弦空间和截断阶梯。时间为从 $M=6$ 开始直到首次达标的累积墙钟时间，基线计入验证逆 Ritz 移位处谱计数的成本。峰值为进程 RSS，含库导入。下表是 Intel Core i5-1340P、单 BLAS 线程、三次串行独立进程的中位数。`M` 是每轴截止，模态数为 $M^3$。

| 宽度上限 | Schur M | Schur 秒 | Schur MiB | Zimmermann–Mertins M | 基线秒 | 基线 MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1e−4 | 6 | 0.566 | 77.8 | 8 | 0.194 | 78.5 |
| 1e−6 | 8 | 2.052 | 81.9 | 8 | 0.194 | 78.5 |
| 1e−8 | 8 | 2.052 | 81.9 | 10 | 0.497 | 83.0 |
| 1e−10 | 10 | 3.570 | 88.9 | 12 | 1.086 | 92.6 |

Schur 在三档用较小截断，互补变分基线在四档的墙钟时间都更短。Schur 的额外输出是移位处的连续谱计数。Liu 的标准投影与尾部细化已另行对照。对复合投影公式，已证明在 $6\le N\le20$ 内第 4 能级的区间宽度至少约 0.447。这是公式在指定截止范围内的宽度下界。

- **十移位谱切片与分项计时（2026-12-18）。** 在全强度不对称立方体上对均匀网格 $t_j = 15, 20, \dots, 60$ 做十移位谱切片（`scripts/benchmark_spectral_slicing.py` → `runs/continuum_spectral/spectral_slicing.json`）。Schur 与 Zimmermann–Mertins 均在 $M=6$ 以 0 未决率完成全部十个移位，给出完全一致的累积计数 $0,0,1,1,4,4,7,7,9,10$（识别出 $(30,35]$ 与 $(40,45]$ 两个三重簇）。中位耗时 0.846 s vs 0.119 s；`reduced_inertia_with_timings` 分项计时显示 Schur 62.1% 耗时在 Python 循环的区间残差计算（`interval_residual`），稀疏求解（`sparse_solve`）仅占 15.1%。
- **第二势函数家族：三维间断盒势（2026-12-18）。** 在 `continuum_spectral.py` 新增 `step_box`（精确分段解析重叠积分 + 完整尾部 Gram 矩阵 $G = P V^2 P - (PVP)^2$），并由 `scripts/benchmark_step_box.py` → `runs/continuum_spectral/step_box_3d.json` 验证：(1) $(0,4)^3$ 可分离三维交叉阱（$M=10,12,14$）全数包含独立 1D 球算术匹配根 $3E_0 \approx -146.943144$，其余 7 个扇区在 $-146.0$ 处证空；(2) $(0,1)^3$ 非可分三维量子点+偏心势垒在 $M=6$（216 模）与 $M=8$（512 模）下，Schur 区间与 Zimmermann–Mertins 相交且宽度分别收紧 **20 倍**（0.504 vs 10.04）与 **34 倍**（0.179 vs 6.141），原因是间断势跳变使无权重 $L^2$ 残差衰减缓慢。

## 实现与复现

- [连续证书实现](../src/nnschrodinger/solver/continuum_spectral.py) 包含 `cosine_box`、`finite_well`、`count_bounds` 和直接区间惯性。浮点求解器只提出试探向量和移位，认证来自两侧区间主元。
- [加速惯性](../src/nnschrodinger/solver/verified_inertia.py) 的 `reduced_inertia` 用区间 Gershgorin 证正块，以浮点 LU 提出线性解，再用 Arb 残差和正块下界认证缩小后的补矩阵。不能证明符号时可返回未决。
- [连续谱驱动](../scripts/continuum_spectral.py) 生成 `results.json`。[性能驱动](../scripts/benchmark_continuum.py) 生成 `benchmark.json`，`_prove_beta` 用粗尺度标量尾部界验证 (N(42)=4)，`_lehmann_brackets` 用完整尾部残差形成互补小矩阵。
- [生成表格](../paper/make_tables.py) 读取上述结果。稿件数字变更应回到脚本或数据，重生成 TeX，再编译正文和补充材料。依据 [复现 README](../paper/README.md)。

验证环境为 Windows 11、Python 3.11.7、NumPy 2.2.6、SciPy 1.15.3、python-flint 0.9.0、psutil 5.9.0，Arb 工作精度 128 位。全量测试结果 **132 通过、3 跳过**。原有谐振子参考测试在节点处有除法警告。旧代码调用 `np.trapezoid`，全量测试应使用 NumPy 2。历史训练依赖 Torch，当前连续谱和性能实验复用保存的波函数。

仓库根目录下，使用实际装有上述扩展的 Python。建议新环境单独建虚拟环境。本机已验证的解释器为 `F:/anaconda/python.exe` 配合 `tmp/continuum-review/test-deps`。Shell 默认 `python` 曾指向 `E:/python3.10/python.exe`，它不能加载面向 3.11 的扩展包。

```powershell
python -m pip install -e ".[continuum,dev]" "numpy==2.2.6" "scipy==1.15.3" "python-flint==0.9.0" "psutil==5.9.0"
python -m pytest -o addopts='' -q tests/test_continuum_spectral.py
python -m pytest -o addopts='' -q
python scripts/continuum_spectral.py --output tmp/recheck/results.json
python scripts/benchmark_continuum.py --output tmp/recheck/benchmark.json
python paper/check_refs.py
```

上面先把复跑输出放到 `tmp/recheck`，便于保留原计时记录。沿用仓库已存证据重新生成文稿时执行：

```powershell
python paper/make_tables.py
Push-Location paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex supplement.tex
Pop-Location
```

同维度独立复验入口：`python scripts/benchmark_continuum.py --worker lehmann --cutoffs 20`，近三重簇再跑 `python scripts/benchmark_continuum.py --worker lehmann --cutoffs 16 --near`。每个指标 (k) 验证 `max(L_Schur, L_ZM) <= min(U_Schur, U_ZM)`。运行计时时让 worker 独占工作负载；可同时做文本核对，避免并行跑其他计算实验。

## 已知边界与接手优先项

1. **优先验证谱计数的独特用途。** 设计多移位、较多相邻能级的计数或谱切片任务，直接输出每个窗口的精确计数，并对同样的计数输出比较累计耗时、峰值内存和未决率。预先固定移位与接受条件，保存每次计数的上下界、精度和失败原因。现有三态资源对照做继续使用的负结果基线。若优化 Schur，先分项计时区分组装、浮点提议、稀疏求解和区间残差的成本。
2. **再增加不同来源的验证问题。** 目前最大规模和近三重簇来自同一家族的盒域余弦势。可选择有成熟独立认证方法、解或文献参数的势作为第二基准。用同一连续算子、边界和误差目标比较。若加入自适应有限元或复合谱离散，记录未达标与资源超限。不要把理论投影宽度下界写成实测性能。
3. **维持可守住的新颖性表述。** 固定移位的 Schur 惯性和零阶 Feshbach 修正已有先例。正文贡献落在将两条常移位修正组织为算子序包围、在同一移位认证有限惯性，并返回连续索引与重数。Herbst–Levitt–Cancès `10.1039/D0FD00048E`，Dusson–Sigal–Stamm `10.1090/mcom/3774`，Liu `arXiv:2607.04247`，Zimmermann–Mertins `10.4171/ZAA/677`。保留原独立技术审查发现的半开区间条件、Ritz 区间覆盖反例和旧有限差分守卫与严格证书的区别。
4. **交付前再审读最新版。** 已做独立数学复核和同维度数值复验，正式目标刊和提交版本仍待定。完成经验证的新实验后，把结论、原始 JSON、代码位置和复验结果一起更新，并用同一版本编译 PDF、核对表格，再做一次独立投稿筛查。

署名沿用工作区元数据：彭宇豪（Yuhao Peng）为第一作者和通讯作者，彭宇豪与陈春阳保留共同贡献标注。邮箱 `pngyuo@cug.edu.cn`，ORCID `0009-0004-3302-9050`，单位为中国地质大学（武汉）数学与物理学院，武汉，湖北 430074，中国。
