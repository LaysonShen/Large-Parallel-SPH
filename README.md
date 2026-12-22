# Large-Parallel-SPH

一个无网格、粒子型、面向多物理场 CFD 的 SPH 求解器。目标是：**轻量、模块化、可移植**，同一套算法代码可以在 Serial、Kokkos（CPU/GPU）以及后续的 MPI 域分解上运行。

当前状态：**Milestone 1 完成，Milestone 2 进行中**。已包含 1D/2D/3D 弱可压缩 SPH（WCSPH）、动态边界粒子、均匀网格邻域搜索、多种输出格式、MPI 通信抽象、独立前处理模块和测试。

## 技术栈

| 类别 | 技术选择 | 说明 |
|------|----------|------|
| 核心语言 | C++14 | Windows VS2017 / Linux GCC 9 基线 |
| 性能可移植层 | Kokkos 4.0+（可选） | 统一 CPU/GPU 后端；核心不依赖 Kokkos |
| 分布式并行 | MS-MPI（Windows）/ Open MPI 3.1（Linux） | 大规模集群计算 |
| 多学科耦合 | preCICE 2.5+（规划） | 多物理场耦合与数据映射 |
| 构建系统 | CMake 3.20+ | 跨平台构建 |
| 后处理 | VTK / ParaView | 输出 legacy ASCII VTK |
| 测试 | 内置轻量测试 | 无外部依赖，可后续切换 Google Test |
| 负载平衡 | Zoltan 3.8+（规划） | 动态域分解 |

## 1. 程序架构

### 分层

```
              ┌────────────────────────────┐
              │        sph-sim (CLI)       │
              │   配置 → 场景 → 时间循环    │
              └─────────────┬──────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
 ┌──────▼──────┐    ┌───────▼───────┐    ┌──────▼──────┐
 │  sim/scene  │    │  physics/SPH  │    │   io/VTK    │
 │ 装配与运行   │    │ 密度/压力/加速度│    │  配置/输出   │
 └──────┬──────┘    └───────┬───────┘    └──────┬──────┘
        │                   │                   │
        │           ┌───────▼───────┐           │
        │           │ neighbor/cell │           │
        │           │ 网格 + 计数排序 │           │
        │           └───────┬───────┘           │
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                    ┌───────▼────────┐
                    │ backend 契约    │
                    │ Serial | Kokkos │
                    └────────────────┘
```

### 目录

| 目录 | 职责 |
|------|------|
| `include/sph/core` | 基础类型、`Vec3`、计算域、可移植宏 |
| `include/sph/backend` | 后端契约：视图、循环、归约、原子操作、主机/设备拷贝 |
| `include/sph/math` | 核函数及其梯度 |
| `include/sph/data` | 粒子 SoA 容器 |
| `include/sph/neighbor` | 均匀网格单元表 + 计数排序 |
| `include/sph/physics` | 状态方程、WCSPH 密度/压力/加速度 |
| `include/sph/io` | 配置解析、VTK/VTP/Tecplot/CGNS 输出、目录创建 |
| `include/sph/comm` | 串行/MPI 通信契约、slab 域分解基础设施 |
| `include/sph/preprocess` | 几何区域、晶格采样、ParticleSet 构建 |
| `include/sph/sim` | 场景装配、时间循环 |
| `src/main.cpp` | CLI 入口 |
| `tests/test_main.cpp` | 单元与集成测试 |
| `examples/dam_break.cfg` | 2D 溃坝示例配置 |

### Backend 契约

算法代码只依赖 `Backend` 的静态接口，不直接写 `for` 或 `Kokkos::parallel_for`：

```cpp
struct Backend {
    template <class T> using View;       // 设备端拥有型一维视图
    template <class T> using HostView;   // 主机端镜像

    static void resize(View<T>&, Size);
    static void fill(View<T>&, const T&);

    static HostView<T> make_host(Size);
    static void copy_to_host(HostView<T>&, const View<T>&);
    static void copy_from_host(View<T>&, const HostView<T>&);

    template <class F> static void for_each(Size n, const F&);
    template <class T, class F> static T sum(Size n, const F&);
    template <class T, class F> static T max(Size n, const F&);
    template <class T> static T atomic_fetch_add(const View<T>&, Size, const T&);
};
```

- `SerialBackend`：`View<T>` 是带引用语义的 `std::vector` 句柄，循环是普通 `for`。
- `KokkosBackend`：`View<T>` 映射为 `Kokkos::View`，循环、归约和原子操作映射到 Kokkos。
- 主机与设备之间的数据交换统一通过 RAII 的 `HostBuffer` 完成：构造时拷入，析构时按需拷回。

### 数据流

1. `io::Config` 解析输入文件。
2. `sim::make_dam_break` 生成流体粒子和边界粒子，并填充 `ParticleSet`。
3. `physics::SphSolver::step` 依次执行：
   - 重建邻域表
   - 计算密度
   - 计算压力
   - 计算加速度
   - 时间积分
   - 计算域夹紧
4. `io::write_vtk` 把当前粒子状态写成 VTK 帧。

## 2. 输入文件格式

输入文件是轻量 INI 风格文本：

```ini
# 以 # 或 // 开始的内容是注释
dimension = 2
spacing   = 0.01
h         = 0.02

domain_min = 0 0 0
domain_max = 1.0 0.5 0
periodic   = 0 0 0
gravity    = 0 -9.81 0

[fluid]
min = 0.05 0.05 0
max = 0.35 0.45 0
```

规则：

- 每行一个 `key = value`。
- `[section]` 会给后续键加上前缀，例如 `[fluid] min = ...` 等价于 `fluid.min = ...`。
- 向量用空格分隔：`x y z`；允许只写 1 或 2 个分量，未写的分量保持默认值。
- 布尔值支持 `true/false`、`1/0`、`yes/no`、`on/off`。
- `scene` 选择场景；当前支持 `dam_break`、`sphere_obstacle` 和 `cylinder_flow`。

### 参数表

| 键 | 类型 | 默认值 | 说明 |
|----|------|--------|------|
| `scene` | string | `dam_break` | 场景：`dam_break`、`sphere_obstacle` 或 `cylinder_flow` |
| `dimension` | int | `2` | 维度：1、2、3；`sphere_obstacle` 只支持 3D，`cylinder_flow` 只支持 2D |
| `spacing` | real | `0.02` | 粒子间距；同时决定粒子质量 `m = rho0 * spacing^dimension` |
| `h` | real | `2 * spacing` | 光滑长度；核支撑半径为 `2h` |
| `rho0` | real | `1000` | 静止密度 |
| `domain_min` | vec3 | `0 0 0` | 计算域下界 |
| `domain_max` | vec3 | `1 0.5 0` | 计算域上界；2D 时 z 方向长度为 0 |
| `periodic` | vec3i | `0 0 0` | 每个轴是否周期：`1` 周期，`0` 壁面 |
| `boundary_layers` | int | `2` | 边界粒子层数；壁厚为 `boundary_layers * spacing` |
| `fluid_min` | vec3 | 距壁面 `(layers+1)*spacing` | 初始流体块下界 |
| `fluid_max` | vec3 | 计算域的 40% × 80% | 初始流体块上界 |
| `c0` | real | `20` | 数值声速；越大越不可压，但允许的时间步越小 |
| `gamma` | real | `7` | Tait 状态方程指数 |
| `alpha` | real | `0.1` | Monaghan 人工粘性系数 |
| `restitution` | real | `0.3` | 粒子撞到计算域边界时的恢复系数 |
| `cfl` | real | `0.25` | CFL 系数 |
| `time_integrator` | string | `symplectic-euler` | `symplectic-euler` 或 `velocity-verlet` |
| `gravity` | vec3 | `0 -9.81 0` | 体积力加速度 |
| `density_scheme` | string | `summation` | `summation`、`continuity` 或 `mixed`（每 10 步用一次 summation 重置） |
| `density_diffusion` | real | `0` | δ-SPH 密度扩散系数，用于抑制压力噪声 |
| `ghost_fluid_boundary` | bool | `false` | 平面域壁面使用 ghost-fluid 镜像，替代对应动态边界粒子 |
| `inlet_ramp_time` | real | `0` | 入口/远场速度从零线性升到目标值的时间，0 表示立即施加 |
| `outlet_sponge` | bool | `false` | 出口面启用海绵层吸收 |
| `outlet_sponge_width` | real | `0.1` | 出口海绵层宽度 |
| `outlet_sponge_strength` | real | `10` | 出口海绵层松弛强度 |
| `dg_density_filter` | bool | `false` | 用二维 DG 平流过滤密度并回写粒子 |
| `dg_filter_strength` | real | `0.5` | DG 过滤混合比例，范围 [0,1] |
| `dg_cells_x` | int | `8` | DG 网格 x 方向单元数 |
| `dg_cells_y` | int | `8` | DG 网格 y 方向单元数 |
| `dg_velocity` | vec3 | `0 0 0` | DG 平流速度 |
| `pressure_gradient_scheme` | string | `symmetric` | `symmetric`、`monaghan` 或 `riemann` |
| `kinematic_viscosity` | real | `0` | 分子运动粘度 |
| `viscosity_scheme` | string | `standard` | `standard`、`brookshaw` 或 `morris` |
| `implicit_viscosity` | bool | `false` | 用后向 Euler 隐式求解粘性扩散 |
| `implicit_viscosity_tolerance` | real | `1e-10` | 隐式粘性 Krylov 相对残差 |
| `implicit_viscosity_max_iterations` | int | `1000` | 隐式粘性最大迭代数 |
| `implicit_pressure` | bool | `false` | 启用密度不变量压力投影 |
| `implicit_pressure_tolerance` | real | `1e-8` | 压力投影 Krylov 相对残差 |
| `implicit_pressure_max_iterations` | int | `1000` | 压力投影最大迭代数 |
| `incompressible_projection` | bool | `false` | 启用散度驱动的低速不可压投影（与 `implicit_pressure` 独立） |
| `projection_relaxation` | real | `1` | 不可压投影速度修正的欠松弛系数，范围 `(0,1]` |
| `xsph_strength` | real | `0` | XSPH 速度平滑强度，用于抑制不可压长时积分中的速度噪声 |
| `particle_shifting` | real | `0` | 粒子平移正则化强度，沿 SPH 浓度梯度降低粒子聚集 |
| `grid_projection` | bool | `false` | 二维时改用笛卡尔粒子-网格 MAC 投影 |
| `projection_grid_spacing` | real | `0` | 网格投影单元尺寸；`0` 表示使用 `h` |
| `mls_correction` | bool | `false` | 启用 MLS 一阶核梯度修正 |
| `les` | bool | `false` | 启用 Smagorinsky LES 粘性 |
| `smagorinsky_cs` | real | `0.1` | Smagorinsky 系数 |
| `smagorinsky_filter` | real | `h` | LES 过滤尺度 |
| `wale_cw` | real | `0.325` | WALE 模型系数 |
| `wale_filter` | real | `h` | WALE 过滤尺度 |
| `dynamic_filter` | real | `h` | Dynamic Smagorinsky 过滤尺度 |
| `turbulence_model` | string | `inviscid` | `inviscid`、`smagorinsky`、`dynamic-smagorinsky`、`wale`、`sa`、`ddes`、`k-epsilon`、`k-omega`；`les=true` 等价于 Smagorinsky |
| `molecular_viscosity` | real | `1e-5` | SA/DDES 分子粘性 |
| `sa_nu_tilde` | real | `0` | SA/DDES 工作变量 |
| `sa_wall_distance` | real | `h` | SA/DDES 壁面距离 |
| `ddes_delta` | real | `h` | DDES 过滤尺度 |
| `ddes_c_des` | real | `0.65` | DDES 长度尺度系数 |
| `obstacle_center` | vec3 | 计算域中心 | `sphere_obstacle` 球心 / `cylinder_flow` 圆心 |
| `obstacle_radius` | real | 最小边长的 15% | `sphere_obstacle` 半径 |
| `obstacle_diameter` | real | `0.1` | `cylinder_flow` 圆柱直径 |
| `inflow_velocity` | vec3 | `1 0 0` | `cylinder_flow` 初始来流速度 |
| `steps` | int | `500` | 时间步数 |
| `dt` | real | `0` | 时间步长；`<= 0` 表示自动 |
| `dt_max` | real | `1e-4` | 自动时间步的上限 |
| `output_frequency` | int | `-1` | 输出完整合并帧的频率：`-1` 仅在所有步结束后输出最终帧；`n > 0` 每 n 步输出一次；`0` 关闭输出 |
| `output_parts` | bool | `false` | 多 rank 运行时是否同时输出各分区的 `particles_<step>_r<rank>.<ext>` 文件 |
| `output_interval` | int | - | 已弃用；未设置 `output_frequency` 时作为兼容回退（旧配置的 `0` 表示关闭输出） |
| `output_dir` | string | `out` | 输出目录 |
| `output_format` | string | `vtk` | `vtk`、`vtp`、`tecplot` 或 `cgns` |
| `boundary_x_min` 等 | string | `wall` | 六个面：`wall`、`slip_wall`、`no_slip_wall`、`inlet`、`outlet`、`farfield`、`open` |
| `inlet_velocity` | vec3 | `1 0 0` | 入口面速度 |
| `outlet_velocity` | vec3 | `0 0 0` | 出口面速度 |
| `farfield_velocity` | vec3 | `1 0 0` | 远场面速度 |
| `checkpoint_interval` | int | `0` | 多 rank 运行时每隔多少步写 checkpoint；`0` 关闭 |
| `checkpoint_dir` | string | `<output_dir>/checkpoint` | checkpoint 目录 |
| `load_balance_interval` | int | `0` | 多 rank 运行时每隔多少步重平衡；`0` 关闭 |
| `load_balance_bins` | int | `256` | 负载平衡直方图分箱数 |

### 示例

完整示例见 [`examples/dam_break.cfg`](examples/dam_break.cfg)：

```ini
dimension        = 2
spacing          = 0.01
h                = 0.02
rho0             = 1000
c0               = 20
gamma            = 7
alpha            = 0.1
restitution      = 0.3
cfl              = 0.25

domain_min       = 0 0 0
domain_max       = 1.0 0.5 0
periodic         = 0 0 0
gravity          = 0 -9.81 0

fluid_min        = 0.05 0.05 0
fluid_max        = 0.35 0.45 0
boundary_layers  = 3

steps            = 500
dt               = 0
dt_max           = 0.0001
output_frequency = -1
output_parts     = false
output_dir       = out
```

## 3. 如何计算

### 构建

Windows（Visual Studio 2017）：

```bat
cmake --preset windows-vs2017
cmake --build --preset windows-vs2017
```

Linux（GCC 9）：

```bash
cmake --preset linux-gcc9
cmake --build --preset linux-gcc9
```

也可以手动配置：

```bash
cmake -S . -B build
cmake --build build --config Release
```

可选依赖/后端：

```bash
# Kokkos（默认 ON；找不到时自动退回 Serial）
cmake -S . -B build -DSPH_WITH_KOKKOS=ON

# MPI 通信层
cmake -S . -B build -DSPH_WITH_MPI=ON

# CGNS 输出
cmake -S . -B build -DSPH_WITH_CGNS=ON

# Eigen 稀疏线性代数（默认 ON；找不到时自动禁用）
cmake -S . -B build -DSPH_WITH_EIGEN=ON
```

如果依赖安装在工作区的 `.deps/<name>/install`，CMake 会自动找到它们；也可以用 `-DCMAKE_PREFIX_PATH=...` 或 `-DCGNS_ROOT=...` 指定其他位置。依赖不存在时，配置会给出提示并禁用对应功能，不会破坏串行构建。

当前工作区已验证 Kokkos 3.7.02、CGNS 3.0.5、Eigen 3.4 和 Windows MS-MPI。MPI 平台约定：Windows 使用 MS-MPI 10.1.x，Linux 使用 Open MPI 3.1.x。

### 运行

使用 preset 构建后：

```bash
# Windows / VS2017
build/vs2017/Release/sph-sim.exe run examples/dam_break.cfg
build/vs2017/Release/sph-sim.exe info

# Linux / GCC 9
./build/gcc9/sph-sim run examples/dam_break.cfg
./build/gcc9/sph-sim info

# 三维算例
build/vs2017/Release/sph-sim.exe run examples/dam_break_3d.cfg
./build/gcc9/sph-sim run examples/dam_break_3d.cfg

# 三维球体障碍物
build/vs2017/Release/sph-sim.exe run examples/sphere_obstacle_3d.cfg
./build/gcc9/sph-sim run examples/sphere_obstacle_3d.cfg
```

手动 `-B build` 时：Windows 多配置生成器在 `build/Release/sph-sim.exe` 或 `build/Debug/sph-sim.exe`；Linux Makefiles 在 `build/sph-sim`。`--help` 可查看全部命令。

### 数值方法

当前实现是弱可压缩 SPH（WCSPH）：

1. **邻域搜索**：单元边长等于核支撑半径 `2h`，每步用原子计数 + 前缀和 + 散射排序重建单元表。
2. **密度求和**：

   `ρ_i = Σ_j m_j W_ij`

3. **状态方程**（Tait）：

   `p = B((ρ/ρ0)^γ − 1)`，`B = ρ0 c0² / γ`，压力下限为 0。

4. **动量方程**：

   `dv_i/dt = g − Σ_j m_j (p_i/ρ_i² + p_j/ρ_j² + Π_ij) ∇W_ij`

   其中 `Π_ij` 是 Monaghan 人工粘性，只在粒子相互接近时生效。

5. **时间推进**：半隐式 Euler。

   `v ← v + a dt`，`x ← x + v dt`

6. **自适应时间步**：

   `dt = min(dt_max, cfl·h/(c0 + v_max), cfl·√(h/a_max))`

7. **边界**：动态边界粒子（固定速度，参与密度和压力计算），外加计算域夹紧作为安全网。

### 参数建议

- 分辨率：`spacing` 越小越精细，粒子数按 `1/spacing^dimension` 增长。
- 光滑长度：通常 `h ≈ 2 * spacing`。
- 稳定性：先保持 `c0 = 10~20`、`cfl = 0.25`、`dt_max = 1e-4`，再根据问题调整。
- `c0` 增大 → 更接近不可压，但时间步更小。
- 若出现粒子飞散或 NaN，优先减小 `dt_max`、增大 `alpha`，或检查初始流体块是否与边界层重叠。

## 4. 如何后处理

### 输出文件

每次输出生成一帧。默认 `output_frequency = -1`，只在计算结束时写最终帧：

```
out/particles_000500.vtk
```

设置 `output_frequency = 50` 后会在完成第 50、100、... 步后各写一帧：

```
out/particles_000050.vtk
out/particles_000100.vtk
...
```

多 rank（分区）运行时，默认只由 rank 0 写一个合并后的完整文件
`out/particles_<step>.<ext>`。设置 `output_parts = true` 会另外保留每个分区的
`out/particles_<step>_r<rank>.<ext>` 文件；默认 `false` 不写这些分区文件。

`output_format` 可选择：

| `output_format` | 扩展名 | 说明 |
|------------------|--------|------|
| `vtk` | `.vtk` | legacy ASCII VTK 3.0 POLYDATA，每个粒子一个 VERTICES 单元（默认） |
| `vtp` | `.vtp` | VTK XML PolyData 1.0 ASCII，每个粒子一个 vertex |
| `tecplot` | `.dat` | Tecplot ASCII 有序区域：`I=n, J=K=1, ZONETYPE=ORDERED, DATAPACKING=POINT` |
| `cgns` | `.cgns` | CGNS 3.0 SIDS：一维 Structured 有序区域（`I=n, J=K=1`），每粒子一个顶点（需要 `SPH_WITH_CGNS=ON` 和 CGNS 库） |

Tecplot ASCII 与 CGNS 无法表达空区域：粒子数为 0 时这两个写入函数会抛出 `std::runtime_error`（不会生成空帧）；VTK/VTP 可以写出 0 粒子文件。

所有格式都包含以下粒子字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `density` | scalar | 粒子密度 |
| `pressure` | scalar | 粒子压力 |
| `velocity` | vector | 粒子速度 |
| `material` | scalar | `0` 流体，`1` 边界 |

### ParaView

1. `File → Open`，选择一个或多个 `particles_*.vtk` 或 `.vtp`。
2. 点击 `Apply`。
3. 在着色下拉框中选择 `density` 或 `pressure` 查看场分布。
4. 添加 `Filters → Glyph`，`Vectors` 选择 `velocity`，可显示速度箭头。
5. 添加 `Filters → Threshold`，对 `material` 做筛选：
   - `material == 0`：只看流体
   - `material == 1`：只看边界粒子
6. 使用时间控制条播放动画。

### 其他工具

VTK/VTP 文件可以被以下工具直接读取：

- ParaView / VisIt
- Python：`vtk`、`meshio`、`pyvista`
- MATLAB / Octave 的 VTK 读取脚本

例如使用 `pyvista`：

```python
import pyvista as pv

frame = pv.read("out/particles_000100.vtk")
frame.plot(scalars="density", cmap="viridis")
```

## 测试

```bash
# Windows / VS2017 preset
ctest --test-dir build/vs2017 -C Release --output-on-failure

# Linux / GCC 9 preset
ctest --test-dir build/gcc9 --output-on-failure
```

也可以直接运行可执行文件：Windows 为 `build/vs2017/Release/sph-tests.exe`，Linux 为 `build/gcc9/sph-tests`。

当前覆盖：核函数归一化与导数、邻域表与暴力搜索一致性、晶格密度、EOS、配置解析、1D/3D 场景构建、2D 溃坝短时稳定性。

### 绕流基准工具

构建 `sph-flow-benchmark` 后，可用环境变量扫描圆柱或 NACA0012 绕流参数，并输出 `Cd/Cl/Cm/St/Re` JSON。`SPH_SCENE` 默认为 `cylinder`；设置 `SPH_SOLVER=grid` 可改用二维 MAC 网格求解器。

```powershell
# 圆柱
$env:SPH_SCENE="cylinder"
$env:SPH_HALF_HEIGHT="1.0"
$env:SPH_GRAVITY="0.15"
$env:SPH_STEPS="1000"
$env:SPH_WARMUP="300"
.\build\p0\Release\sph-flow-benchmark.exe

# NACA0012，5 度攻角
$env:SPH_SCENE="naca0012"
$env:SPH_ANGLE="5"
$env:SPH_STEPS="300"
$env:SPH_WARMUP="100"
.\build\p0\Release\sph-flow-benchmark.exe
```

可调参数：`SPH_SCENE`、`SPH_SPACING`、`SPH_GRID`、`SPH_DT`、`SPH_STEPS`、`SPH_WARMUP`、`SPH_XSPH`、`SPH_ALPHA`、`SPH_VISCOSITY`、`SPH_GRAVITY`、`SPH_PERTURB`、`SPH_HALF_HEIGHT`、`SPH_DOMAIN_MAX_X`、`SPH_CHORD`、`SPH_ANGLE`、`SPH_PRINT_INTERVAL`、`SPH_SOLVER`；设置 `SPH_CSV=1` 会把 `Cl` 时间序列写到标准错误。输出还包含基于 FFT 的 `st_fft` 以及网格表面压力积分 `cd_grid/cl_grid/cm_grid` 诊断量。设置 `SPH_GATE=1` 后，`SPH_CD_REF`、`SPH_CL_REF`、`SPH_ST_REF` 的任一相对误差超过 3% 时程序返回退出码 `2`。


### 二维定常/非定常 CFD 参考基准

技术路线调整说明与结果见 [`docs/cfd_validation.md`](docs/cfd_validation.md)。新增两个独立基准：

- `sph-panel-benchmark`：NACA0012 定常涡面板解，输出 `Cl` 与线性残差；
- `sph-lbm-benchmark`：D2Q9/TRT 格子 Boltzmann 求解器，输出圆柱非定常 `Cd/Cl_rms/St` 和 NACA 定常交叉验证。

```powershell
# 定常 NACA0012 0°
$env:SPH_ANGLE="0"
.\build\p0\Release\sph-panel-benchmark.exe

# 非定常圆柱 Re=100
$env:SPH_SCENE="cylinder"
$env:SPH_DX="0.005"
$env:SPH_HALF_HEIGHT="0.8"
$env:SPH_DOMAIN_MAX_X="2.4"
$env:SPH_RE="100"
$env:SPH_STEPS="8000"
$env:SPH_WARMUP="2000"
.\build\p0\Release\sph-lbm-benchmark.exe
```

最终结果日志统一保存在 `log/`（已加入 `.gitignore`）。
## 工具链

- Windows：Visual Studio 2017（x64，`Visual Studio 15 2017`）
- Linux：GCC 9（C++14）
- 核心只需要 C++14；Kokkos 4 需要 C++17。若在 VS2017 上启用 Kokkos，可考虑仍支持 C++14 的 Kokkos 3.7，或升级 Windows 编译器。

## 路线图

P1 的重点是 **离散格式、矩阵求解、湍流模型**，并以 **NACA0012 二维翼型** 和 **经典圆柱绕流** 作为固定验证门槛。详细任务与验收标准见 [`docs/p1_plan.md`](docs/p1_plan.md)。

| 里程碑 | 内容 |
|--------|------|
| M1 | 串行 CPU：核函数、邻域表、WCSPH、VTK、配置、测试 |
| M2 | Kokkos 后端：CPU/CUDA/HIP/SYCL |
| M3 | 时间积分升级、边界与稳定性改进 |
| M4 | MPI + Zoltan 域分解与粒子迁移 |
| M5 | preCICE 多学科耦合与更多物理模块 |

更详细的设计说明见 [`docs/design.md`](docs/design.md)。
