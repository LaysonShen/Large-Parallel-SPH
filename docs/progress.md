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
- legacy ASCII VTK `.vtk`。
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
- MS-MPI SDK 已从 `C:\Program Files (x86)\Microsoft SDKs\MPI` 找到，`SPH_WITH_MPI=ON` 构建和链接通过；运行时仍缺失，`MPI_Init` 会挂起。
- `docs/p0_plan.md` 记录 P0 清单；当前本地测试 **8/8 passed**（Serial、MS-MPI SDK、Kokkos 三套构建）。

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
| CGNS 3.0.5 | 已安装、已编译验证 | `.deps/cgns-3.0/install` |
| MS-MPI | 源码已克隆；SDK/运行时未安装 | `.deps/msmpi/src` |
| Open MPI 3.1.6 | 源码已检出；仅适用于 Linux 构建 | `.deps/openmpi-3.1/src` |

MS-MPI 的 NuGet SDK 下载在当前网络环境中超时，因此 Windows MPI 只完成了 CMake 接入，未做真实构建。Linux 的 Open MPI 3.1.6 需要在 Linux/WSL 中编译。

CMake 会自动搜索 `.deps/kokkos/install`、`.deps/cgns-3.0/install`，并在 Windows 上为 MS-MPI 设置 `MSMPI_INC` / `MSMPI_LIB64`（目录存在时）。

## 下一步

1. 在 Windows 安装 MS-MPI Runtime（SDK 已安装），验证 `mpiexec` 多进程运行。
2. 在 Linux/WSL 用 Open MPI 3.1.6 验证 MPI 构建。
3. 完成 MPI 粒子 ghost 交换、迁移和负载平衡。
4. 三维流动：任意几何导入、入口/出口边界、湍流/多相模型与更多三维验证算例。
