# P0 MPI 任务清单

> 目标：把现有 slab 分解基础设施推进到可运行的多 rank SPH 域分解。

## 环境

- [x] Windows：MS-MPI SDK（`C:\Program Files (x86)\Microsoft SDKs\MPI`）已用于 MPI 构建和链接。
- [x] Windows：MS-MPI Runtime 已安装；`mpiexec -n 2/4` 分布式运行通过。
- [ ] Linux/WSL：构建 Open MPI 3.1.6，`SPH_WITH_MPI=ON` 构建并多进程运行。
- [x] `Comm::send_recv` 字节级点对点原语（`MPI_Sendrecv`）。
- [x] 进程内多 rank `FakeComm`，用于无 MPI 环境下的并发/集合通信测试。
- [ ] CI 矩阵覆盖 Serial / Kokkos / CGNS / MPI。

## 域分解

- [x] Slab halo/ghost 粒子打包与交换，层宽由调用方给定（通常 `2h`）。
- [x] 粒子跨 slab 边界迁移，全部场量随粒子打包。
- [x] 周期 slab 拓扑回绕（halo、迁移均使用独立阶段/tag）。
- [x] 跨 rank 邻域搜索（local + ghost），`SphSolver` 只更新本地前缀。
- [x] rank-local VTK/CGNS 输出（`particles_<step>_r<rank>`）。
- [x] checkpoint/restart（binary checkpoint，按 rank 文件，恢复 slab 边界）。
- [x] 直方图负载平衡与迁移统计（可选周期重平衡）。

## 验证

- [x] 1 rank halo/migration no-op。
- [x] 2 rank 线程化模拟交换（halo 字段、owner rank、周期回绕）。
- [x] 迁移模拟交换的粒子守恒与确定性顺序。
- [x] 4 rank `FakeComm` ring 交换、allreduce、bcast、barrier。
- [x] 2 rank `distributed_step`：halo、local+ghost 求解、迁移、粒子守恒、rank-local VTP。
- [x] checkpoint roundtrip、坏文件拒绝、ghost 前缀截断。
- [x] 直方图负载平衡（2 rank 不均匀分布、单调边界、零粒子回退）。
- [ ] 1 rank 与串行结果逐粒子一致。
- [x] 2/4 rank 粒子守恒与场量一致性（真实 MPI；4 rank 末帧总粒子数仍为 220）。
- [x] 迁移前后无重复、无丢失、无 NaN/Inf（真实 MPI）。
- [x] `mpiexec -n 4` 集成测试（含 checkpoint 与负载平衡）。

## 当前分工

- [x] 主线程：`Comm` 原语、CMake 平台接入、集成与验证。
- [x] 子代理 A：`SlabHaloExchange` 与单元测试。
- [x] 子代理 B：`SlabParticleMigration` 与单元测试。
- [x] 子代理 C：进程内多 rank `FakeComm` 测试框架。
- [x] 子代理 D：MS-MPI 本地依赖可行性调查（结论：当前环境缺少 SDK/运行时与构建前置条件）。

## 本地验证命令

```powershell
cmake -S . -B build\p0 -G "Visual Studio 17 2022" -A x64 -DSPH_WITH_KOKKOS=OFF
cmake --build build\p0 --config Release --parallel
ctest --test-dir build\p0 -C Release --output-on-failure
```

当前结果：**8/8 tests passed**（`sph-tests`、`sph-io-tests`、`sph-halo-tests`、`sph-migration-tests`、`sph-fake-comm-tests`、`sph-distributed-step-tests`、`sph-checkpoint-tests`、`sph-load-balance-tests`）。

## 设计约定

- 所有 rank 间交换使用 `Comm::send_recv`（`MPI_Sendrecv`），先交换元素计数，再交换字节负载。
- 边按 `min(rank_i, rank_j) % 2` 着色，每条边两端必须在同一阶段调用；周期回绕边单独一个阶段。
- Halo 粒子只参与邻域/受力，不参与积分和输出；本地粒子数单独记录。
- 迁移只改变所有权，所有场量随粒子一起打包，迁移前后总粒子数必须守恒。
