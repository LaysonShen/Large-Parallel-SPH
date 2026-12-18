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
- CGNS `.cgns`：writer 与 `FindCGNS.cmake` 已加入，受 `SPH_HAS_CGNS` 保护；真实 CGNS 库尚未安装，未做真实链接/运行验证。

`output_format = vtk | vtp | tecplot | cgns` 由 `examples/*.cfg` 选择。

### MPI 通信层
- `Comm` 抽象、`SerialComm`、受 `SPH_HAS_MPI` 保护的 `MpiComm`。
- `MPI_Allreduce` 用于时间步的全局最大速度/加速度。
- x 方向 slab 分解工具：归属 rank、区间边界、上下邻居、周期回绕。
- `main` 中 RAII 管理 MPI 初始化/结束，顺序为 MPI → Kokkos。
- 真实 MPI/OpenMPI 尚未安装；MPI 分支只用临时 `mpi.h` stub 做过编译验证。

### Kokkos
- `KokkosBackend` 适配器已存在：视图、`parallel_for`、`parallel_reduce`、原子操作。
- CMake 会自动检测 Kokkos；找不到时退回 Serial。
- 本机没有 Kokkos，Kokkos 路径尚未实际编译。

### 前处理与三维
- 独立 `sph::preprocess` 模块：`BoxRegion`、`SphereRegion`、`CylinderRegion`、晶格生成、边界壳生成、`build_particles`。
- `sim::make_dam_break` 现在只做配置解析和场景装配，几何/粒子生成在前处理模块。
- 新增 3D 算例：`examples/dam_break_3d.cfg`。
- 新增 3D 球体障碍物场景与算例：`examples/sphere_obstacle_3d.cfg`。

## 验证

- MSVC 2022，C++14：Debug 构建通过。
- clang-cl 19，C++14：Debug 构建通过。
- 主测试：**902/902 checks passed**。
- IO 自测：`sph-io-tests` 通过（VTP / Tecplot ASCII）。
- 2D 与 3D 溃坝算例可运行并输出 VTK/VTP/Tecplot 帧。

未验证：

- Visual Studio 2017 和 GCC 9 未在本机安装。
- Kokkos 未安装。
- OpenMPI 未安装；当前为 Windows 环境，实际部署 OpenMPI 更可能在 Linux 侧。
- CGNS 未安装，CGNS writer 未与真实库链接。

## 依赖阻塞

本环境无法访问 GitHub：配置的镜像 `gh.layson.us.ci` 连接失败，直接访问 `github.com` 也会被重置。因此无法把 Kokkos、CGNS、OpenMPI 下载到工作区。相关代码已按“有依赖则启用”的方式接入；安装依赖后即可继续验证。

## 下一步

1. 在可联网或预装依赖的 Linux/GCC 9 环境验证 OpenMPI 构建。
2. 在 Kokkos 环境编译并测试 Kokkos 后端。
3. 用真实 CGNS/HDF5 验证 CGNS 输出。
4. 完成 MPI 粒子 ghost 交换、迁移和负载平衡。
5. 三维流动：任意几何导入、入口/出口边界、湍流/多相模型与三维验证算例。

