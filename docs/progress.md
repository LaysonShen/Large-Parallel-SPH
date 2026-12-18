# 当前进度

> 更新时间：2026-12-18
> 分支：`codex/m2-backends-io-mpi-3d`
> 基线提交：`a3e2f71`（Milestone 1）

## 已完成

### 核心与串行后端
- 1D/2D/3D WCSPH：密度求和、Tait EOS、压力力、Monaghan 人工粘性、半隐式 Euler。
- 均匀网格邻域搜索：原子计数 + 主机前缀和 + 原子散射。
- SoA 粒子容器、动态边界粒子、计算域夹紧。
- 内核回归测试、邻域表与暴力搜索对比、EOS、配置解析、1D/3D 场景、2D 溃坝稳定性。

### 输出格式
- legacy ASCII VTK `.vtk`（原有）。
- VTK XML PolyData `.vtp`。
- Tecplot ASCII `.dat`。
- CGNS `.cgns`：writer 与 `FindCGNS.cmake` 已加入，受 `SPH_HAS_CGNS` 保护。

`output_format = vtk | vtp | tecplot | cgns` 由配置文件选择。

### MPI 通信层
- `Comm` 抽象、`SerialComm`、受 `SPH_HAS_MPI` 保护的 `MpiComm`。
- `MPI_Allreduce` 用于时间步的全局最大速度/加速度。
- x 方向 slab 分解工具：归属 rank、区间边界、上下邻居、周期回绕。
- `main` 中 RAII 管理 MPI 初始化/结束，顺序为 MPI → Kokkos。
- Open MPI 未能在原生 Windows 上构建，见下文依赖说明。

### Kokkos（已安装并验证）
- `KokkosBackend` 适配器：视图、`parallel_for`、`parallel_reduce`、原子操作。
- 工作区本地安装：Kokkos **3.7.02**，Serial CPU 后端，C++14。
- 安装路径：`.deps/kokkos/install`。
- 主工程的 Kokkos Release 构建通过，`sph-sim info` 显示 `backend: kokkos`，测试与短算例运行通过。

### CGNS（已安装并验证）
- 工作区本地安装：CGNS **v4.5.2**（不依赖 HDF5）。
- 安装路径：`.deps/cgns/install`。
- 主工程以 `SPH_WITH_CGNS=ON` 成功编译、链接，并实际写出 `.cgns` 帧。

### 前处理与三维
- 独立 `sph::preprocess` 模块：`BoxRegion`、`SphereRegion`、`CylinderRegion`、晶格生成、边界壳生成、`build_particles`。
- `sim::make_dam_break` 只做配置解析和场景装配，几何/粒子生成在前处理模块。
- 三维溃坝：`examples/dam_break_3d.cfg`。
- 三维球体障碍物：`examples/sphere_obstacle_3d.cfg`。

## 验证

- MSVC 2022，C++14：Serial Debug/Release 通过。
- clang-cl 19，C++14：Debug 通过。
- Kokkos 3.7.02，MSVC 2022，C++14：Release 构建与运行通过。
- Kokkos + CGNS 联合构建：通过；CGNS 输出实际生成。
- 主测试：**902/902 checks passed**。
- IO 自测：`sph-io-tests` 通过（VTP / Tecplot ASCII）。
- 2D/3D 溃坝与 3D 球体障碍物算例可运行，无 NaN/Inf。

未验证：

- Visual Studio 2017 和 GCC 9 未在本机安装。
- Open MPI 未安装。
- MPI 多进程运行尚未验证；当前只有通信层和 slab 基础设施。

## 依赖状态

工作区本地依赖（`.deps/`，不提交到 git）：

| 依赖 | 状态 | 路径 |
|------|------|------|
| Kokkos 3.7.02 | 已安装、已编译验证 | `.deps/kokkos/install` |
| CGNS 4.5.2 | 已安装、已编译验证 | `.deps/cgns/install` |
| Open MPI 6.1.0a1 | 源码已克隆，无法在原生 Windows 构建 | `.deps/openmpi/src` |

Open MPI 的源码已在 `.deps/openmpi/src`，但该版本不支持原生 Windows/MSVC；它需要 POSIX/Autotools 环境。当前机器没有 Cygwin、WSL、Autoconf、Automake、Libtool、Flex 等工具。现实替代方案是 MS-MPI（Windows）或 WSL2/Linux 下的 Open MPI。

CMake 会自动把 `.deps/kokkos/install` 和 `.deps/cgns/install` 加入搜索路径，因此不需要手动传 `CMAKE_PREFIX_PATH`。

## 下一步

1. 在 Linux/WSL 或 MS-MPI 环境验证真实 MPI 构建与多进程运行。
2. 完成 MPI 粒子 ghost 交换、迁移和负载平衡。
3. 三维流动：任意几何导入、入口/出口边界、湍流/多相模型与更多三维验证算例。
