# P0 MPI 任务清单

> 目标：把现有 slab 分解基础设施推进到可运行的多 rank SPH 域分解。

## 环境

- [ ] Windows：安装 MS-MPI 10.1.x SDK + 运行时，`SPH_WITH_MPI=ON` 构建并多进程运行。
- [ ] Linux/WSL：构建 Open MPI 3.1.6，`SPH_WITH_MPI=ON` 构建并多进程运行。
- [x] `Comm::send_recv` 字节级点对点原语（`MPI_Sendrecv`）。
- [ ] CI 矩阵覆盖 Serial / Kokkos / CGNS / MPI。

## 域分解

- [ ] Slab halo/ghost 粒子打包与交换，层宽覆盖 `2h`。
- [ ] 粒子跨 slab 边界迁移。
- [ ] 跨 rank 邻域搜索（local + ghost）。
- [ ] 周期 slab 拓扑回绕。
- [ ] rank-local VTK/CGNS 输出与 checkpoint/restart。
- [ ] 负载平衡与粒子数统计。

## 验证

- [ ] 1 rank 与串行结果逐粒子一致。
- [ ] 2/4 rank 粒子守恒与场量一致性。
- [ ] 非周期与周期 slab 拓扑。
- [ ] 迁移前后无重复、无丢失、无 NaN/Inf。
- [ ] `mpiexec -n 4` 集成测试。

## 当前分工

- 主线程：`Comm` 原语、CMake 平台接入、集成与验证。
- 子代理 A：`SlabHaloExchange` 与单元测试。
- 子代理 B：`SlabParticleMigration` 与单元测试。
