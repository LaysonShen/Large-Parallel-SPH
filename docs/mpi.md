# MPI 通信与域分解基础

平台约定：

| 平台 | MPI 实现 | 版本基线 |
|------|----------|----------|
| Windows | Microsoft MPI (MS-MPI) | 10.1.x |
| Linux | Open MPI | 3.1.x（建议 3.1.6） |

当前代码提供通信抽象和 x 方向一维 slab 分解的基础设施，不改变默认的串行构建。
未定义 `SPH_HAS_MPI` 时，`sph::comm::MpiComm` 是 `SerialComm` 的别名，所有代码仍可串行编译。

## Linux：Open MPI 3.1

发行版包可能是 4.x；要固定 3.1，可从源码构建：

```bash
git clone --branch v3.1.6 https://github.com/open-mpi/ompi.git openmpi-3.1
cd openmpi-3.1
./autogen.pl
./configure --prefix="$HOME/openmpi-3.1"
make -j
make install
export PATH="$HOME/openmpi-3.1/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/openmpi-3.1/lib:$LD_LIBRARY_PATH"
mpicxx --version
mpiexec --version
```

项目在 Linux 上会优先查找工作区内的 `.deps/openmpi-3.1/install`，也可以显式指定：

```bash
cmake -S . -B build -DSPH_WITH_MPI=ON \
  -DCMAKE_PREFIX_PATH="$PWD/.deps/openmpi-3.1/install"
cmake --build build
mpiexec -n 4 ./build/sph-sim run examples/dam_break.cfg
```

## Windows：MS-MPI

需要同时安装 MS-MPI 运行时和 SDK（10.1.x）。SDK 提供 `mpi.h` / `msmpi.lib`，运行时提供
`msmpi.dll` / `mpiexec.exe`。项目支持把 SDK 放在 `.deps/msmpi/install`：

```text
.deps/msmpi/install/
  Include/mpi.h
  Lib/x64/msmpi.lib
  Bin/msmpi.dll
  Bin/mpiexec.exe
```

CMake 在 Windows 上会自动设置 `MSMPI_INC` 和 `MSMPI_LIB64`（仅当对应目录存在且环境变量未设置）。
也可以手动设置：

```powershell
$env:MSMPI_INC = "C:\path\to\msmpi\Include"
$env:MSMPI_LIB64 = "C:\path\to\msmpi\Lib\x64"
cmake -S . -B build -DSPH_WITH_MPI=ON
cmake --build build --config Release
mpiexec -n 4 .\build\Release\sph-sim.exe run examples\dam_break.cfg
```

`mpiexec`/`msmpi.dll` 需要保持一致。本机已安装 MS-MPI Runtime，`mpiexec -n 2/4` 分布式运行已验证。

## 运行时

在创建 `MpiComm` 之前调用 `sph::comm::initialize()`，并在所有 MPI 对象停止使用后调用
`sph::comm::finalize()`；两个辅助函数都做了重复调用保护。`main` 已经用 RAII 处理这一顺序，
并保证 MPI 在 Kokkos 之前初始化、在 Kokkos 之后结束。

## 域分解进度

- [x] 在相邻 rank 之间交换 halo/ghost 粒子，层宽至少覆盖核支撑半径（`2h`）。
- [x] 粒子越过 slab 边界后的迁移，以及迁移前后的全部场量一致性。
- [x] 跨 rank 邻域搜索与周期方向的绕回处理。
- [x] 全局归约接入 CFL、最大速度和最大加速度等求解器参数。
- [x] 全局合并的 VTK XML（`.vtm`/`.vtu`）/CGNS/Tecplot 输出；`output_parts = true` 时可选保留 rank-local `.vtu` 等分区文件。
- [x] checkpoint/restart 与直方图负载平衡。
- [ ] 复杂边界条件处理。
- [x] 使用 `mpiexec` 的多 rank 集成测试（2/4 rank，含周期 slab、checkpoint 和负载平衡）。
