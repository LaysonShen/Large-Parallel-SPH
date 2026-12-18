# P1 计划：离散格式、矩阵求解与湍流模型

> P1 的目标不是继续增加“能跑”的算例，而是把 SPH 从短时演示推进到可验证的 CFD 求解器。
> 三项核心能力并行设计、按依赖关系集成：
>
> 1. **离散格式**决定方程是否一致、守恒、稳定。
> 2. **矩阵求解**决定隐式压力/粘性/湍流方程能否高效、可扩展地求解。
> 3. **湍流模型**决定高 Reynolds 数结果是否有物理意义。
>
> 验证门槛固定为 **NACA0012 二维翼型** 与 **经典圆柱绕流**。

## P1-A 离散格式

### 目标

- 建立统一的 SPH 空间算子层，算法不再直接在物理模块里写核函数循环。
- 同时支持“显式 SPH”与“半隐式/隐式”离散，不让矩阵求解器绑死某一种公式。
- 每个算子都有一致性、守恒性和收敛阶测试。

### 任务

- [x] `include/sph/math/spatial_operators.hpp`
  - [x] 密度： summation density、continuity density、混合形式、δ-SPH 密度扩散。
  - [x] 压力梯度： symmetric、Monaghan、Riemann/低耗散形式。
  - [x] 粘性/Laplacian： standard、Brookshaw、Morris。
  - [x] MLS 一阶核梯度修正。
  - [x] zeroth/first-order correction 统一封装、CSPM。
  - [x] WENO5/WENO-Z 左右偏重构工具（`include/sph/math/weno.hpp`）。
  - [x] 1D DG 标量对流原型（`include/sph/math/dg1d.hpp`，p=0/1）。
  - [x] 通量限制器：Minmod、Superbee、van Leer、MC、Osher、Koren、van Albada，并接入 DG 斜率限制。
  - [x] HLLC、HLL、Rusanov、Roe Riemann 求解器（Roe 含 Harten-Hyman 熵修正）；HLLC + MUSCL 的 Sod 激波管测试。
  - [x] WENO5/MUSCL + HLLC/HLL/Rusanov/Roe 一维 Euler 有限体积求解器（WENO5/WENO-Z/MUSCL、七种限制器、SSP-RK2、周期/透射边界、正性保持限制、Sod 守恒/正性/锐度验证）。
  - [x] DG 2D 笛卡尔网格标量对流原型（p=0/1，周期边界，SSP-RK2）。
  - [x] 2D Euler 方向分裂原型（Lie/Strang，复用 1D WENO/MUSCL/HLLC，重构与限制器可选；x/y 均匀数据分别与 1D 解逐点一致；横向动能计入有效压力；二维爆炸问题保持正性与 x 镜像对称）。
  - [x] DG 与 SPH 后端耦合（二维 DG 限制器、粒子/DG 传递、推进封装与高斯场整周期验证已完成；已接入 `SphSolver` 主循环的可选 DG 密度过滤，默认关闭）。
- [x] `include/sph/math/kernel.hpp` 扩展
  - [x] Wendland C2/C4/C6（模板选择，归一化数值积分）。
  - [x] 支持不同维度的归一化和导数。
  - [x] 核支撑半径与 `h` 的显式约定（2h/3h/4h 表格与测试）。
- [x] 时间积分
  - [x] symplectic Euler（现有）。
  - [x] Verlet / leapfrog（`SphSolver` 可选 `velocity-verlet`，每步重算两次力）。
  - [x] RK2 / RK4（用于验证和矩阵求解对比）。
  - [x] 自适应 CFL，包含粘性和 SA/DDES 时间尺度。
- [x] 边界离散
  - [x] 动态边界粒子（现有）与 ghost-fluid 边界对比（ghost-fluid 已接入平面域壁面的密度/动量计算，并与动态边界粒子做求解器对比）。
  - [x] 无滑移壁面、自由滑移壁面。
  - [x] 入口/出口/远场边界。
- [x] 离散验证
  - [x] 常数场、线性场重现（梯度、散度和 CSPM 修正）。
  - [x] 静水压力平衡。
  - [x] Taylor-Green 涡衰减 smoke（动能下降且保持有限）。
  - [x] Taylor-Green 涡衰减收敛阶数（Morris 粘性、c0=50、16/24/32 分辨率，观测阶数约 0.37/0.29）。
  - [x] Poiseuille 流（Morris 粘性、4 层壁面；0.01 间距有效粘度 0.0516，输入 0.05）。
  - [x] 2D 溃坝收敛性（0.02/0.01/0.005 间距，前锋位置与动能的相邻分辨率差值均下降）。

### 验收

- 常数场和线性场误差随粒子间距收敛。
- 静水压力不产生非物理加速度。
- Taylor-Green 涡的能量衰减误差在可接受范围内。
- 所有算子测试可在 Serial、Kokkos、MS-MPI 构建中运行。

## P1-B 矩阵求解

### 目标

- 为隐式压力投影、隐式粘性、湍流输运方程提供后端无关的稀疏线性代数。
- 先做单进程 CPU/Kokkos，再做 MPI 分布式矩阵。
- 求解器可插拔，不在物理代码里硬编码 CG 或 GMRES。

### 任务

- [x] `include/sph/linalg/sparse_matrix.hpp`
  - [x] CSR 稀疏矩阵与向量（`CsrMatrix<Backend>`，行偏移/列索引/值均为 `Backend::View`）。
  - [x] host/device 双路径，使用 `Backend::View`（宿主端组装后上传，SpMV 通过 `Backend::for_each`）。
  - [x] 行、列、值三元组组装（`SparseMatrixBuilder`，重复项求和）。
- [x] `include/sph/linalg/iterative_solver.hpp`
  - [x] CG（SPD）。
  - [x] BiCGSTAB（非对称）。
  - [x] GMRES(m)（一般非对称，作为后备）。
  - [x] Gauss-Seidel/SOR（串行与红黑扫描）。
  - [x] 收敛准则：相对残差、绝对残差、最大迭代数。
- [x] `include/sph/linalg/preconditioner.hpp`
  - [x] Jacobi（Eigen `DiagonalPreconditioner`）。
  - [x] SSOR（平滑器，并作为 BiCGSTAB/GMRES 预条件器）。
  - [x] ILU(0)（自研零填充）与 Eigen IncompleteLUT 阈值 ILU。
  - [x] AMG（两水平 V-cycle：成对聚合、Jacobi 平滑、精确粗网格求解）。
- [x] 分布式线性代数
  - [x] MPI 行拥有权与 ghost column。
  - [x] halo 交换接入 SpMV。
  - [x] 分布式 CG/BiCGSTAB（FakeComm 3-rank Poisson 验证）。
- [x] 物理接入
  - [x] 隐式压力投影（密度不变量 PPE + Krylov 原型）。
  - [x] 隐式粘性扩散（后向 Euler + Eigen Krylov/ILU(0)/AMG）。
  - [x] 湍流 k/epsilon/omega/SA 输运场（显式 SPH 扩散 + 源项）。

### 验收

- Poisson 方程在 CPU 和 Kokkos 上收敛到 `1e-10` 相对残差。
- 2D/3D 稀疏矩阵规模达到至少 `10^6` 未知量。
- 强缩放与弱缩放数据记录在 `docs/benchmarks.md`。
- 串行与 2/4 rank 的解在容差内一致。

## P1-C 湍流模型

### 目标

- 先做 LES，再做 RANS；每个模型都能关闭并与层流结果对比。
- 湍流模型必须与离散格式和边界条件解耦。

### 任务

- [x] `include/sph/turbulence/les.hpp`
  - [x] Smagorinsky（LES 粘性已接入动量方程的等效人工粘性）。
  - [x] WALE。
  - [x] Dynamic Smagorinsky 系数与涡粘切片。
  - [x] 过滤尺度与 SPH 支撑半径的关系（LES 过滤尺度不小于核支撑半径，并在求解器中统一生效）。
- [x] `include/sph/turbulence/rans.hpp`
  - [x] Spalart-Allmaras 涡粘与源项切片。
  - [x] DDES 屏蔽函数与长度尺度。
  - [x] 无粘模型（零湍流粘性）。
  - [x] k-epsilon 模型与源项切片。
  - [x] k-omega SST 涡粘、混合函数与源项切片。
  - [x] 壁面函数（粘性底层/对数律）。
  - [x] 壁面函数接入求解器（对数层涡粘）。
- [x] 湍流统计
  - [x] 时间平均、RMS、能谱。
  - [x] 涡量、Q 判据、Lambda2。
- [ ] 模型验证
  - [ ] 圆柱绕流的 Strouhal 数、Cd、Cl。
  - [ ] NACA0012 的 Cp、Cl、Cd。
  - [ ] 网格/粒子收敛与模型对比。
  - 当前限制：定量圆柱/NACA0012 验证尚未支持。圆柱 Re≈100（spacing 0.02）在出口海绵层、入口速度斜坡和隐式压力投影尝试下仍给出非物理系数（Cd≈-0.6~-0.8，Cl RMS≈3.4~4.8，St≈2.6~3.1）；隐式压力投影探针未完成。现有可压缩 WCSPH 外部绕流边界与压力启动尚未形成稳定定量基准，这些项目前记录为 unsupported，后续需要专用不可压/低马赫求解器或更完整的远场/壁面处理。

### 验收

- 低 Re 圆柱（Re=100/200）先由层流结果建立基准。
- Re=1000/3900 圆柱的 Strouhal 数与参考值误差目标 ≤ 5%。
- NACA0012 在低攻角下的 Cl 误差目标 ≤ 5%，Cp 分布 RMS 误差目标 ≤ 0.1。
- 所有湍流模型都能通过配置开关关闭。

## P1-D 验证算例

### NACA0012 二维翼型

- [x] 几何生成：NACA 4-digit 公式。
- [ ] 计算域：C 型或 O 型远场，入口/出口/壁面边界（矩形远场 `naca0012_flow` 场景、区域力积分、流体侧压力选项和 ±5° 攻角 Cl 变号冒烟验证已提供）。
- [ ] 工况矩阵：
  - [ ] Re = 1,000，AoA = 0°, 5°, 10°（层流基准）。
  - [ ] Re = 10,000，AoA = 5°, 10°（LES）。
  - [ ] Re = 6,000,000，AoA = 0°, 5°, 10°（RANS，后续）。
- [ ] 输出：`Cp`、`Cl`、`Cd`、`Cm`、压力/涡量场（`Cl/Cd/Cm` 与表面 Cp 积分工具已提供，并用旋转圆柱的 Kutta-Joukowski 升力校验；圆柱与翼型受力冒烟测试已提供）。
- [ ] 对比数据：NASA/AGARD 或公开实验数据。
- [ ] 收敛性：粒子间距、支撑半径、远场距离、时间步。

### 经典圆柱绕流

- [x] 几何：直径 `D`，域长 ≥ 20D，宽 ≥ 15D（`cylinder_flow` 场景）。
- [ ] 工况矩阵：
  - [ ] Re = 40（稳态）。
  - [ ] Re = 100（层流涡街）。
  - [ ] Re = 200（层流涡街）。
  - [ ] Re = 1,000（LES）。
  - [ ] Re = 3,900（LES/实验对比）。
- [ ] 输出：`Cd`、`Cl`、`St`、尾迹速度剖面、涡量场（`Cd/Cl/Cm/St` 与表面 Cp 积分工具已提供）。
- [ ] 对比数据：经典实验/基准数据。
- [ ] 收敛性：同上。

## 依赖顺序与并行策略

1. **P1-A 先定义算子和验证基线**，否则矩阵和湍流没有统一接口。
2. **P1-B 可与 P1-A 并行**，先做稀疏矩阵和 CG/BiCGSTAB，再接压力投影。
3. **P1-C 在 P1-A 的边界/算子稳定后接入**，先 LES 后 RANS。
4. **P1-D 持续运行**：NACA0012 和圆柱不是最后才做，而是每个阶段的回归门槛。

## 建议的子代理拆分

- 子代理 A：空间算子与核函数扩展。
- 子代理 B：稀疏矩阵、CG/BiCGSTAB、预处理。
- 子代理 C：LES 模型与湍流统计。
- 子代理 D：NACA0012 几何/边界/验证数据。
- 子代理 E：圆柱绕流几何/边界/验证数据。

每个子代理写独立文件；CMake、公共接口和最终集成由主线程完成。
