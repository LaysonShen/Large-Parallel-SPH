# 当前进度

> 更新时间：2026-12-18
> 分支：`main`

## 已完成

### 核心与串行后端
- 1D/2D/3D WCSPH：密度求和、Tait EOS、压力力、Monaghan 人工粘性、半隐式 Euler。
- 均匀网格邻域搜索：原子计数 + 主机前缀和 + 原子散射。
- SoA 粒子容器、动态边界粒子、计算域夹紧。
- 内核回归测试、邻域表与暴力搜索对比、EOS、配置解析、1D/3D 场景、2D 溃坝稳定性。

### 输出格式
- VTK XML MultiBlockData `.vtm` + UnstructuredGrid `.vtu`（默认 `output_format = vtk`）。
- VTK XML PolyData `.vtp`。
- Tecplot ASCII `.dat`。
- CGNS `.cgns`：writer 与 `FindCGNS.cmake`，受 `SPH_HAS_CGNS` 保护，兼容 CGNS 3.0 与 4.x API。

`output_format = vtk | vtp | tecplot | cgns` 由配置文件选择。

### MPI 通信层
- `Comm` 抽象、`SerialComm`、受 `SPH_HAS_MPI` 保护的 `MpiComm`。
- `MPI_Allreduce` 用于时间步的全局最大速度/加速度。
- x 方向 slab 分解工具：归属 rank、区间边界、上下邻居、周期回绕。
- `main` 中 RAII 管理 MPI 初始化/结束，顺序为 MPI → Kokkos。
- 平台约定：Windows 使用 MS-MPI 10.1.x；Linux 使用 Open MPI 3.1.x。
- P0 进展：`Comm::send_recv`、slab halo 交换、粒子迁移、进程内多 rank 测试框架、local+ghost 求解、rank-local 输出、checkpoint/restart、直方图负载平衡已完成。
- MS-MPI SDK 与 Runtime 均已安装；`SPH_WITH_MPI=ON` 构建通过，`mpiexec -n 2/4` 分布式运行已验证。
- `docs/p0_plan.md` 记录 P0 清单；当前本地测试 **10/10 passed**（Serial、MS-MPI、Kokkos 三套构建）。
- P1-B 首个切片：Eigen 稀疏矩阵组装、CG/BiCGSTAB、Jacobi 预处理与 Poisson/非对称测试已完成。
- P1-A/C 首个切片：wall/inlet/outlet/far-field/open 边界、summation/continuity 密度、symmetric/Monaghan 压力梯度、Smagorinsky LES 已接入。
- 高阶与湍流扩展：WENO5/WENO-Z 重构、1D DG（p=0/1）对流原型、七种限制器、HLLC/HLL/Rusanov/Roe Riemann 求解器（Roe 含熵修正）与 Sod 激波管验证、WALE（可作为 `turbulence_model` 选择并接入动量粘性）、Spalart-Allmaras、DDES、k-epsilon、k-omega SST 切片与无粘模型已加入；RK2/RK4/Verlet 积分器已有测试。
- SPH 离散扩展：混合密度格式、standard/Brookshaw/Morris 粘性算子、可配置分子粘度和 MLS 一阶核梯度修正已接入求解器；Riemann/低耗散压力梯度已加入；Dynamic Smagorinsky 系数切片（可作为 `turbulence_model` 选择，使用邻域速度测试滤波；LES 过滤尺度统一不小于核支撑半径）、Wendland C2/C4/C6 核以及涡量/Q/Lambda2 统计量已加入；线性代数新增 GMRES(m)、SSOR 平滑器/预条件器和 IncompleteLUT 预条件；边界新增 slip/no-slip 壁面，粘性/SA/DDES 时间尺度进入自适应 CFL，并加入壁面函数工具；预处理器新增 NACA0012 翼型表面生成和 2D 圆柱绕流场景；统一 SPH 空间算子新增梯度/散度/旋度/Laplacian/连续性/压力梯度/CSPM 修正，并通过线性场重现测试；新增 Taylor-Green 涡动能衰减 smoke 验证；静水压力平衡测试修正了压力梯度必须使用粒子质量而非体积的 bug；新增 2D 笛卡尔 DG 标量对流原型及收敛测试；湍流统计新增在线均值/方差/RMS 和单边能谱；核函数族新增五次样条和高斯核，并验证 1D/2D/3D 归一化与导数；粒子集新增 k/epsilon/omega/SA nu_tilde 场，求解器可显式输运 k-epsilon、k-omega SST 与 SA 源项，分布式粒子复制也同步携带这些场；壁面函数已接入动量方程，在近壁对数层增加涡粘阻尼；线性代数新增后端驻留 CSR 矩阵（宿主三元组组装、`Backend::View` 存储、`Backend::for_each` SpMV）、自研零填充 ILU(0) 预条件器和两水平 AMG V-cycle，并接入 CG/BiCGSTAB/GMRES；新增行拥有分布式 CSR、ghost 列 halo 交换及分布式 CG/BiCGSTAB；求解器支持后向 Euler 隐式粘性扩散；新增边界水动力/力矩统计与 Cd/Cl/Cm 归一化，可跨 rank 汇总；二维 DG 增加基于单元平均的 TVD 斜率限制器，并提供粒子值与 DG 模态之间的投影/插值；新增力系数时间序列统计与 Strouhal 数估计；明确并测试各核的 2h/3h/4h 支撑半径约定；线性代数新增串行与红黑 Gauss-Seidel/SOR 迭代；WENO5 增加镜像的右偏重构与对称性测试；验证模块增加表面压力 Cp 与 Cd/Cl/Cm 积分工具；空间算子增加线性散度与 CSPM 线性重现测试，并统一封装零阶/一阶修正；Taylor-Green 增加 16/32 分辨率误差对比；线性求解器增加绝对残差停止准则；DG/SPH 增加 deposit→advance→interpolate 耦合封装及高斯场整周期验证，并可选用二维 DG 密度过滤接入 `SphSolver` 主循环；Poiseuille 在 4 层壁面下完成双分辨率回归，细网格有效粘度 0.0516 接近输入 0.05；气动指标增加旋转圆柱 Kutta-Joukowski 定量校验；新增 NACA0012 矩形远场绕流场景与示例配置（不生成矩形域壁面壳），并增加区域边界力积分、流体侧压力选项与翼型 ±5° 与圆柱绕流受力冒烟测试（翼型 Cl 随攻角变号，圆柱 Cd>0 且 |Cl|<|Cd|）；新增密度不变量隐式压力投影原型；边界粒子密度只统计流体邻居，去除边界间虚假压力源；连续性密度方程新增可配置 δ-SPH 密度扩散项；新增 WENO5/WENO-Z/MUSCL+HLLC/HLL/Rusanov/Roe 一维 Euler 有限体积求解器（七种限制器、周期/透射边界、正性保持限制），并用压力估计波速改善 HLLC 接触波分辨率（波速退化时回退 Rusanov）；新增 2D Euler 方向分裂原型（Lie/Strang，重构/限制器可选；横向动能计入有效压力），x/y 均匀工况分别与 1D 解逐点一致，二维爆炸测试保持正性与 x 镜像对称。

### Kokkos（已安装并验证）
- `KokkosBackend` 适配器：视图、`parallel_for`、`parallel_reduce`、原子操作。
- 工作区本地安装：Kokkos **3.7.02**，Serial CPU 后端，C++14。
- 安装路径：`.deps/kokkos/install`。
- 主工程 Kokkos Release 构建通过，`sph-sim info` 显示 `backend: kokkos`。

### CGNS（已安装并验证）
- 工作区本地安装：CGNS **v3.0.5**（ADF，无 HDF5）。
- 安装路径：`.deps/cgns-3.0/install`。
- 主工程成功编译、链接，并实际写出 `.cgns` 帧。

### 前处理与三维
- 独立 `sph::preprocess` 模块：`BoxRegion`、`SphereRegion`、`CylinderRegion`、晶格生成、边界壳生成、`build_particles`。
- 三维溃坝：`examples/dam_break_3d.cfg`。
- 三维球体障碍物：`examples/sphere_obstacle_3d.cfg`。

## 验证

- MSVC 2022，C++14：Serial Debug/Release 通过。
- clang-cl 19，C++14：Debug 通过。
- Kokkos 3.7.02 + CGNS 3.0.5，MSVC 2022，C++14：Release 构建与运行通过。
- 主测试：**908/908 checks passed**。
- IO 自测：`sph-io-tests` 通过（VTP / Tecplot ASCII）。
- 2D/3D 溃坝与 3D 球体障碍物算例可运行，无 NaN/Inf。
- CGNS 3.0 输出实际生成 `particles_*.cgns`。

未验证：
- Visual Studio 2017 和 GCC 9 未在本机安装。
- MS-MPI / Open MPI 的真实多进程运行尚未验证。
- MPI ghost 交换、粒子迁移和负载平衡尚未完成。

## 依赖状态

工作区本地依赖（`.deps/`，不提交到 git）：

| 依赖 | 状态 | 路径 |
|------|------|------|
| Kokkos 3.7.02 | 已安装、已编译验证 | `.deps/kokkos/install` |
| Eigen 3.4 | 已克隆；header-only，已编译验证 | `.deps/eigen/src` |
| CGNS 3.0.5 | 已安装、已编译验证 | `.deps/cgns-3.0/install` |
| MS-MPI | SDK 与 Runtime 已安装；`mpiexec -n 2/4` 已验证 | `C:\Program Files\Microsoft MPI` |
| Open MPI 3.1.6 | 源码已检出；仅适用于 Linux 构建 | `.deps/openmpi-3.1/src` |

Windows MS-MPI 已完成真实多进程验证。Linux 的 Open MPI 3.1.6 仍需在 Linux/WSL 中编译验证。

CMake 会自动搜索 `.deps/kokkos/install`、`.deps/cgns-3.0/install`，并在 Windows 上为 MS-MPI 设置 `MSMPI_INC` / `MSMPI_LIB64`（目录存在时）。

## 下一步

P1 的重点调整为 **离散格式、矩阵求解、湍流模型**，详见 [`p1_plan.md`](p1_plan.md)。

1. P1-A：统一 SPH 空间算子、核函数扩展、时间积分与边界离散。
2. P1-B：稀疏矩阵、CG/BiCGSTAB/GMRES、预处理与分布式线性代数。
3. P1-C：LES 先行，随后 RANS；接入湍流统计。
4. P1-D：NACA0012 二维翼型与经典圆柱绕流作为固定验证门槛。
5. 并行环境：增加更多 rank 与更长物理时间的 MPI 回归；在 Linux/WSL 用 Open MPI 3.1.6 验证构建。

## 已知限制

- 定量圆柱/NACA0012 验证目前标记为 unsupported：现有可压缩 WCSPH 外部绕流在圆柱 Re≈100 下仍给出非物理 Cd/Cl/St；出口海绵层、入口速度斜坡和隐式压力投影尝试均未解决。后续需要专用不可压/低马赫求解器或更完整的远场/壁面处理。
- 已加入散度驱动的低速不可压 SPH 投影（`incompressible_projection`、`projection_relaxation`），并在周期正弦速度场上验证最大散度下降、均速度和动能行为；圆柱启动探针在欠松弛下保持有界，但 Cd 仍是非物理量级，尚未达到 3% 基准精度。另加入二维笛卡尔粒子-网格 MAC 投影（`grid_projection`、`projection_grid_spacing`），用有限体积压力 Poisson 方程和固壁单元栅格化替代二维 SPH 压力 Laplacian；周期速度场单元测试通过，圆柱定量基准仍在进行中。 新增 `sph-flow-benchmark` 参数扫描工具（圆柱与 NACA0012）；在圆柱 `Re≈113`、1000 步算例中 `St≈0.171`，已接近经典量级，但 `Cd≈1.13` 与参考值仍有明显偏差，3% 门禁未通过。NACA0012 在 5° 攻角、约 `Re=440` 的短算例得到 `Cl≈0.27`、`Cd≈0.40`、`Cm≈-0.032`，尚未与可信参考数据对齐。
- 二维 `GridFluid2D` 已接入基准：粗网格圆柱 `Re≈120` 时 `Cd≈1.345`（相对 1.33 误差约 1.15%）；细网格算例出现涡街，后段周期对应 `St≈0.169`，但 `Cd` 与 `St` 尚未在同一设置下同时通过 3%。NACA0012 无粘 5° 攻角的涡面板参考为 `|Cl|≈0.61`，而网格求解器在 `dx=0.0125` 与 `0.00625` 下均仅约 `Cl≈0.20`，说明差距不是网格分辨率或力积分单独造成，仍需修正环量/Kutta 条件。
- 后续基准审计：网格 NACA 路径的攻角单位已从弧度修正为度（`dd084bd`）。无粘 NACA0012 5° 的涡面板参考为 `|Cl|≈0.61`，而 `GridFluid2D` 在 `dx=0.0125` 与 `0.00625` 下均约 `Cl≈0.20`；把远场半高从 0.5 扩到 2.0 也只升到约 0.249，说明阻塞比不是主因。给初始环量 `Γ=-0.1525` 后 120 步内 `Cl` 仅约 0.336，启用三次插值也没有改善；基于后缘压力差的全局涡 Kutta 修正实验使结果恶化到 `Cl≈0.051`、`Cl_rms≈1.33`，已丢弃。圆柱方面，粗网格遮罩 `Cd≈1.315`（相对 1.33 约 1.1%）但 `St≈0.126`；细网格 `H=0.5` 的后期 `St≈0.169` 但 `Cd≈1.577`，目前没有设置能同时满足 3%。
- 进一步诊断：NACA0012 5°、`dx=0.025` 的网格算例在 20 步时遮罩 `Cl≈0.65`，已接近涡面板参考 0.61，但 200 步后衰减到约 0.20；说明起动阶段能生成正确量级的升力，后续数值耗散破坏了环量。下一步应优先实现保环量或更低耗散的对流/投影。
- SPH 边界压力与 variable-h 加密：壁面压力改为邻近流体压力的核加权外推，并在边界力中改用流体密度计算 `p/rho^2`（`SPH_BOUNDARY_PRESSURE=1`）。NACA0012、5°、`SPH_SPACING=0.025`、`SPH_REFINE_RADIUS=0.2`、200 步、`Re≈460` 得到 `Cl≈0.6223`，相对涡面板参考 `0.61` 误差约 2.0%，首次通过升力 3% 门槛；`Cd≈0.688`，尚无对应参考门槛。120 步时为 `Cl≈0.753`，说明仍在向稳态衰减，需继续验证 200 步以后是否稳定。
- 环量诊断说明：围绕翼型、半径 `0.3` 的圆周会同时包围附着涡与启动涡，测得的是净环量，可能远小于附着环量。5°、20 步测得 `Γ≈-0.10`，而 `Cl≈1.11` 对应 `|Γ|≈0.26`，不能据此直接判定力积分错误。下一步应改用贴体等值线或分区涡量积分，把附着涡与尾迹涡分开。
- 贴体环量诊断（`SPH_CIRCULATION_OFFSET`，默认 `1h`）：NACA0012、5°、200 步、局部加密与边界压力修正下，`Cl≈0.6223`，按 Kutta–Joukowski 估计 `|Γ|≈0.143`；在 `2h` 偏移处测得 `Γ≈-0.0781`，符号正确，约为升力对应值的 55%。20 步时 `Γ≈0.004`，说明环量随时间建立，但当前等值线仍未完全捕获附着涡与边界层涡量。
- 200 步、5° 的环量多指标对照：升力对应 `|Γ|≈0.143`；贴体速度环量 `Γ≈-0.098`；`4h` 环带涡量积分 `Γ≈-0.342`。三者符号一致，量值落在约 0.10–0.34 之间，说明环量估计强烈依赖积分区域，涡量积分可能包含部分尾迹涡。不能再用单一等值线判断力积分是否正确。
- 涡量积分环带宽度敏感性（200 步、5°）：`2h` 环带 `Γ≈-0.431`，`4h` 环带 `Γ≈-0.342`，贴体速度环量 `Γ≈-0.098`，升力对应 `|Γ|≈0.143`。越靠近壁面的涡量积分越大，说明边界层涡量集中在翼型附近；速度等值线仍明显漏掉这部分环量。
- 涡量环量零点检查：0°、20 步、`4h` 环带 `Γ_vort≈0.0117`，`Cl≈0.0625`（对应 `|Γ|≈0.014`），贴体速度环量 `Γ≈0.0002`。无升力附近无明显偏置，因此 5° 时涡量积分偏大更可能来自尾迹涡而非零点误差。
- 100 步、5° 的尾迹分离：`Cl≈0.723`，升力对应 `|Γ|≈0.171`；`4h` 涡量环带 `Γ≈-0.348`，排除后缘下游 `0.1` 后 `Γ≈-0.230`（尾迹约占 34%），贴体速度环量 `Γ≈-0.051`。三种估计包围升力值，说明剩余差异主要来自附着涡/边界层的定义，而不是单一积分错误。
- Kutta 上下选点修正：此前最近粒子可能上下相同或同侧，软压力等式因此几乎无效。现按弦线分侧选择，确保一对不同粒子分居上下表面。40 步 `Cl≈1.331`（无 Kutta `≈1.297`）；200 步加密+边界压力 `Cl≈0.6286`（无 Kutta `≈0.6223`）。约束已有可测效果，但尚未改善相对涡面板的误差。

- 粒子布点与 50c 远场：新增 `adaptive_lattice.hpp` 的分级四叉树布点，NACA0012 场景支持 `graded_lattice`、`far_field_radius`、`boundary_layer_thickness`、`wake_spacing`、`wake_length` 等参数；远场扩展到 50c，物面附面层和尾迹区局部加密。出口改为回收至入口并重置密度/压力，物面轮廓改为按弧长均匀重采样，修复了出口粒子堆积（密度 1000→17000）和边界粒子过密。50c、1568 粒子的 20 步 8 进程测试耗时约 5.5s，`max_density_error≈2.4e-5`、`divergence_after≈1e-8`；16,349 粒子的分级算例 10 步稳定，`max_density_error≈2e-3`。
- 动态负载均衡：`distributed_simulation.hpp` 增加多轮相邻 slab 迁移直到粒子落到正确 owner，新增 `rank_min/rank_max/rank_imbalance` 历史列；4096/65536-bin 直方图均衡下，每 2 步重平衡后典型不均衡度约 0.12–0.26，明显低于初始 0.55–0.66。variable-h 已在 ghost/migration 中保留并用于密度/加速度；强 h 比下的 variable-h 压力投影仍不稳定，当前压力投影保持全局 h，后续需引入一致的 variable-h 散度/Laplacian 重归一化。

- 壁面法向分级与预算：`adaptive_lattice.hpp` 新增 `graded_spacing`，`scenes.hpp` 支持 `wall_spacing`、`boundary_layer_growth`（默认 1.2）和 `max_particles` 上限。探测结果：`wall_spacing=1e-3`、附面层厚度 `5e-3` 时约 35,433 粒子；`wall_spacing=1e-4` 即使附面层厚度仅 `5e-3` 也会触及 200,000 粒子上限。若 1E-7k 指 1e-4 场景单位，首层已接近 8 进程 CPU 的可行边界；若指 1e-7 场景单位，则粒子数和时间步都将不可行，需要壁面模型或更窄的局部加密带。

- CGNS 网格粒子化与 cfg 工作流：新增 `include/sph/io/particle_file.hpp`、`include/sph/preprocess/cgns_particleizer.hpp`、`particle_file` scene 及 `sph-sim run <case>` / `sph-sim particleize <case>`。工作流先检查同名 `.cfg`；不存在则调用同名 `.cgns` 粒子化；两者都不存在时报错。提供的 `examples/naca0012/naca0012_897x257_unstr.cgns`（ADF，2D 非结构）转换出 229,376 个流体粒子和 1,920 个边界粒子，BC 为 Wall + 三个 Farfield；自动按弦长/40 重采样后为 91,939 个流体粒子。`h` 对比度默认限制为 8 倍中位数。
- 性能阻塞：该网格的单元尺度跨约三个数量级，`h` 对比度仍然很大；用 8 MPI 或单 MPI 运行 1 步都在 watchdog 内未完成。原因是全局邻居搜索使用最大 `h`，壁面高密度区会产生极多候选邻居；下一步必须实现按粒子 `h` 分桶的层次邻居搜索，才能把 10000 步 CGNS 基准变成可运行。

- CGNS 工作域自动裁剪与重采样：默认裁剪到弦长 10c，按弦长/40 重采样，并把 `h` 对比度限制为 8 倍中位数。提供的网格得到 30,330 粒子（29,818 流体 + 512 边界），`h_max≈1.217`，域为 x∈[-9.5,10.5]、y∈[-10,10]。`SPH_CGNS_CLIP_RADIUS=0` 可关闭裁剪。
- 关键诊断：同一 30k 粒子算例在 `h_max≈1.217` 时 300 s 内未完成 1 步；把粒子 `h` 上限强制为 0.3 后，1 步压力迭代（tol=0.1、max=1）在 58 s 内完成。但压力/速度出现非物理大值，因为粒子质量仍对应原网格单元体积，而 `h` 被缩小，密度误差无法保持。结论：不能靠简单截断 `h` 解决；必须实现按粒子 `h` 分层的邻居搜索（或等价的可变-h 邻域结构），同时保持质量守恒。

- 可变-h 分层邻居搜索：`include/sph/neighbor/cell_list.hpp` 现按 h 对数分桶（最多 8 桶），每桶独立 uniform cell list；查询时按 `h_i + h_bin_max` 扩展搜索半径。SphSolver 的 `rebuild_cells()` 会传入每粒子 h。P1 单元测试覆盖“两个不同 h 粒子互相找到邻居”，Serial/MS-MPI/Kokkos P1 均通过；MS-MPI 全套 11/11 通过（首次运行分布式步进测试偶发段错误，单独重跑及全套重跑均通过）。
- CGNS 30k 粒子算例在分层邻居搜索下 1 步可完成（约 260 s，8 MPI），但压力/速度仍出现非物理大值（p_min≈-6.3e6、vmax≈259、Cl≈7.3e4），说明邻居搜索不再是唯一阻塞；下一步需要修正初始条件/压力求解收敛与分级粒子的质量-密度一致性。

- 分层邻域补充验证：新增 HostCellList 分层查询单元测试并通过。另试将边界粒子 h 改为最小流体 h 以降低壁面质量失配，但 30k CGNS 算例 1 步在 300 s 内未完成，实验已撤销，未提交代码。

- 粒子化质量归一化：CGNS 粒子化器现在用分层邻居搜索做 12 次求和密度归一化，并在每次迭代后恢复总流体质量；边界粒子 h 取流体最小 h。3c NACA 算例粒子化后报告的最大相对密度误差从约 62.9 降到 0.984，首步压力幅值从约 2e4 降到约 1.6e3，vmax 从约 18.9 降到约 12.7。IO 测试通过。
- 不可压初始化与时间步：`step_incompressible()` 首次进入时现在先做一次求和密度（此前 continuity 模式只设置标志而保留 rho0）；`run_distributed()` 在计算 `recommended_dt()` 前用当前本地 h 更新 solver，使时间步真正受最小 h 限制。3c 算例 dt 从约 5.5e-3 降到约 5.95e-4。
- 仍未解决：3c 算例首步压力投影在 100 次迭代后 residual≈1e-4、converged=0，压力约 ±1.6e3、vmax≈12.7、密度误差≈61.9。关闭壁面函数或改用 GMRES+ILU0 得到几乎相同的压力场，说明问题主要在投影/初始瞬态与分级粒子一致性，而不是单一壁面模型或线性求解器。分布式步进测试通过。

## 2026-12-22 均匀晶格 CGNS 粒子化与稳定 WCSPH 路径

- `C:\Users\puxif\Desktop\Large-Parallel-SPH\include\sph\preprocess\cgns_particleizer.hpp` 新增 `uniform_lattice` 模式（`SPH_CGNS_UNIFORM=1`、`SPH_CGNS_SPACING=...`）：从闭合壁面多边形识别固体区域，在裁剪域内生成统一间距的流体晶格、固体内部晶格和远场外边界粒子；质量统一为 `rho0 * spacing^2`，平滑长度修正为 `1.3 * spacing`，使二维 CubicSpline 求和密度归一。
- 关键修正：壁面边界粒子不再与固体内部晶格重叠；远场边界粒子保留来流速度（`particle_file` 场景不再丢弃边界速度）；远场/出口海绵层扩展到 `FarField` 面；WCSPH 的 `finish_step` 现在真正应用 `xsph_strength` 与 `particle_shifting`。
- 8 MPI、`spacing=0.05`、3c 域、1000 步 NACA0012 0° WCSPH：`vmax≈0.95–1.14`，`Cl≈0`，`Cd≈-0.004`，`rho_err≈0.47`，各 rank 粒子数约 1830–1890，动态负载均衡持续工作；该配置在第 1089 步后发生粒子对塌缩失稳，说明必须启用 XSPH/shifting。
- 启用 XSPH/shifting 后，8 MPI、`spacing=0.1`、3c 域、3000 步 NACA0012 0° WCSPH：`vmax≈1.00006`，`Cl≈8.5e-8`，`Cd≈-4.2e-5`，`rho_err≈0.319`，未再出现速度爆炸；证明均匀晶格 + 海绵层 + XSPH/shifting 的 WCSPH 路径可长期稳定运行。
- 失稳根因：仅靠 XSPH/shifting 仍会在长时间后发生粒子对塌缩（0.05 间距约第 1089 步、0.1 间距约第 4758 步）；负压钳制、增强人工粘性或关闭 shifting 均不能解决，关闭 shifting 反而提前到第 941 步失稳。新增可配置 `minimum_separation` 局部最小间距约束（流体-流体各推开半个重叠量，流体-边界推开整个重叠量，单步位移限制为 0.25*min_distance），在 `finish_step` 与不可压步进中调用。
- 最终验证：8 MPI、`spacing=0.1`、3c 域、`minimum_separation=0.05`、XSPH=0.1、shifting=0.05、δ-SPH=0.5、远场海绵层，NACA0012 0° 完成 10000 步（exit=0），每 100 步输出整体 CGNS 共 100 帧，`history.csv` 10001 行；末步 `vmax=1`、`rho_err≈0.252`、`Cl≈3.0e-6`、`Cd≈-4.58e-4`、`Cm≈-1.73e-6`，8 rank 粒子数约 472–486、`rank_imbalance≈0.012`。结果日志：`C:\Users\puxif\Desktop\Large-Parallel-SPH\log\wc_naca0_10000_final.log`；输出目录：`C:\Users\puxif\Desktop\Large-Parallel-SPH\log\wc_naca0_10000_final_out`。

## 2026-12-22 圆柱算例与边界条件补充

- CGNS 边界分类新增对称面识别：名称包含 `symmetry` 或类型为 `BCSymmetryPlane` 的边界映射为 `symmetry`，在求解器配置中映射为无穿透滑移壁面 `slip_wall`；`tests/test_io_writers.cpp` 新增合成结构化网格对称面断言并通过。
- 8 MPI、`spacing=0.02`、D=0.1、Re≈100、带小扰动与体积力的 5000 步 WCSPH 圆柱算例完成（exit=0），输出 10 帧整体 CGNS 与 5000 行 history；`Cl≈±2e-3`、`Cd_mean≈0.0304`、`max_density_error≈0.638`，8 rank 粒子数约 917–948、平均不平衡约 0.019。算例稳定且负载均衡正常，但尚未发展出物理涡街，Cd 明显低于经典 Re=100 圆柱值，说明压力/密度精度仍是圆柱定量验证的主要缺口。
- 将 `extrapolate_boundary_pressure` 集成到 WCSPH 步进并暴露 `boundary_pressure` 配置开关；1000 步圆柱对比中 Cd 仍约 0.03，说明仅靠边界压力外推不足以弥补当前 WCSPH 密度噪声对压力差的淹没。非定常圆柱参考仍由已验证的 LBM 路径给出（`Re=100`、`Cd≈1.105`、`St≈0.180`）。

## 2026-12-22 动态边界粒子密度与圆柱阻力

- 新增 `dynamic_boundary_density` 配置开关：在 continuity 密度更新中允许边界粒子参与密度演化（动态边界粒子 DBP），使壁面压力随邻近流体压缩变化；默认关闭，保持既有算例行为。
- 8 MPI、`spacing=0.02`、`D=0.1`、`Re≈100`、5000 步圆柱对比：
  - 关闭 DBP：`rho_err≈0.63`，`Cd_mean≈0.030`，`Cl≈1e-4`。
  - 启用 DBP 且关闭边界压力外推：`max_density_error` 从约 0.64 降至 0.274，末步 0.180；1000 步时 `Cd≈1.34`，5000 步全程 `Cd_mean≈1.264`，末步 `Cd≈0.809`，`Cl` 范围约 `[-0.125, 0.115]`；8 rank 平均不平衡 0.0137，无迁移停滞。
  - 启用 DBP 且同时开启边界压力外推：5000 步 `Cd_mean≈1.01`、末步约 0.73，说明当前压力外推会削弱壁面压力差；最优组合为 DBP + 关闭外推。
- 仍未解决：圆柱 Cl 尚无可辨识的周期涡街，`St` 未建立；`Cd_mean≈1.264` 仍比 Re=100 经典值低约 5%，需要继续降低密度噪声并验证更长时间/更细粒子间距下的非定常脱落。

## 2026-12-23 History 字段与守恒量说明

- `history.csv` 每步输出：`iteration,pseudo_time,dt,iterations,residual,log10_residual,divergence_before,divergence_after,pressure_min,pressure_max,max_velocity,max_density_error,du_rel,drho_rel,dp_rel,cl,cd,cm,particles,rank_min,rank_max,rank_imbalance,converged`。
- 当前最终基准走 WCSPH 路径，没有线性压力投影子迭代，因此 `iterations=0`、`residual=0`、`log10_residual=-300` 是“无线性求解”的哨兵值；物理收敛应看 `du_rel`、`drho_rel`、`dp_rel` 与 `max_density_error`。
- 质量守恒：粒子化采用统一粒子质量 `rho0*spacing^2`，求解过程不修改质量，`particles` 列保持常数（NACA 3840、圆柱 7494），因此总质量守恒由构造保证。
- 动量/受力：`max_velocity` 与 `du_rel` 监控速度演化，`cl/cd/cm` 每步输出；动态边界粒子密度（DBP）使壁面压力随流体压缩变化，圆柱 5000 步 `Cd_mean` 从约 0.03 提升到约 1.264。
- 8 MPI 负载均衡：`rank_min/rank_max/rank_imbalance` 每步记录；NACA 10000 步最终不平衡 0.0123、全程最大 0.186，圆柱 5000 步平均不平衡约 0.0137、无迁移停滞。

## 2026-12-23 圆柱分辨率/阻塞敏感性

- 在 `spacing=0.0125`、半高 0.5（约 10% 阻塞）、3000 步 DBP 圆柱试验中：`particles=10216`，`max_density_error≈0.207`，`Cd_mean≈1.620`，`Cl` 范围约 `[-0.205, 0.118]`，出现低频 Cl 波动但未形成可收敛的周期 St；更细网格降低了数值耗散，同时阻塞效应把平均阻力抬高。该试验为过程文件，已清理；最终保留 `spacing=0.02`、半高 0.75 的 5000 步 DBP 算例（`Cd_mean≈1.264`、`max_density_error≈0.274`）。

## 2026-12-23 圆柱 10000 步长时间验证

- 将最优 DBP 圆柱算例延长到 8 MPI、10000 步（`spacing=0.02`、`D=0.1`、`Re≈100`、`domain x∈[0,2.0]`、`y∈[-0.75,0.75]`）：exit=0，10 帧整体 CGNS，10000 行 history。
- 全程统计：`Cd_mean≈1.079`，末步 `Cd≈0.931`，`Cl` 范围约 `[-0.125, 0.115]`，末步 `Cl≈-0.0138`，`max_density_error` 全程最大 0.274、末步 0.171，`vmax≈1.054`，8 rank 平均不平衡约 0.0125，无迁移停滞。
- 长时间 Cl 仍以数值噪声为主，没有可收敛的周期过零；说明当前分辨率/耗散下圆柱尚未形成稳定涡街，`St` 仍不能作为 3% 验证项。保留该 10000 步算例作为最终圆柱长时稳定性与负载均衡基准。

## 2026-12-23 lpSPH 纯 SPH 定位

- 项目与 CLI 正式命名为 **lpSPH**（Large-Parallel-SPH）。
- 删除二维网格流体求解器 `GridFluid2D`、粒子-网格 `grid_projection`、D2Q9 LBM 和涡面板法及其专用测试、基准与文档；这些历史结果仅保留在进度记录中。
- CGNS 网格粒子化仅作为初始化前处理保留：结构化/非结构化网格转换为 SPH 粒子输入，并保留壁面、远场、对称面、入口/出口边界约束。
- lpSPH 的求解路径只保留无网格 SPH；可选的粒子压力投影仍是 SPH 粒子上的压力修正，不引入背景网格。
