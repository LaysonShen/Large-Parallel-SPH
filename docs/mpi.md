# MPI 通信与域分解基础

当前代码只提供通信抽象和 x 方向一维 slab 分解的基础设施，不改变默认的串行构建。
未定义 `SPH_HAS_MPI` 时，`sph::comm::MpiComm` 是 `SerialComm` 的别名，所有代码仍可串行编译。

## Linux：OpenMPI

```bash
sudo apt install openmpi-bin libopenmpi-dev   # Debian/Ubuntu
mpicxx --version
mpiexec --version
```

CMake 配置时应让 `FindMPI` 找到 OpenMPI 的 C++ 包装器，或直接使用 `mpicxx`：

```bash
cmake -S . -B build -DSPH_WITH_MPI=ON -DCMAKE_CXX_COMPILER=mpicxx
cmake --build build
mpiexec -n 4 ./build/sph-sim examples/dam_break.cfg
```

## Windows：MS-MPI

如果 OpenMPI 不可用，可安装 Microsoft MPI（MS-MPI）运行时和 SDK，然后在使用
“Developer PowerShell”或已配置好 MS-MPI 环境的终端中构建：

```powershell
cmake -S . -B build -DSPH_WITH_MPI=ON
cmake --build build
mpiexec -n 4 .\build\sph-sim.exe examples\dam_break.cfg
```

`mpiexec`/`msmpi.dll` 需要保持一致；仅安装 SDK 而缺少运行时时，程序可能能链接但无法启动。

## `SPH_WITH_MPI` 的接入方式

本次没有修改 `CMakeLists.txt`。正式接入时可在根 CMakeLists 中增加：

```cmake
option(SPH_WITH_MPI "Enable MPI communication" OFF)
if(SPH_WITH_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    target_link_libraries(sph_core INTERFACE MPI::MPI_CXX)
    target_compile_definitions(sph_core INTERFACE SPH_HAS_MPI)
endif()
```

运行时应在创建 `MpiComm` 之前调用 `sph::comm::initialize()`，并在所有 MPI 对象停止使用后调用
`sph::comm::finalize()`；两个辅助函数都做了重复调用保护。

## 真正域分解仍需要的部分

- 在相邻 rank 之间交换 halo/ghost 粒子，层宽至少覆盖核支撑半径（`2h`）。
- 粒子越过 slab 边界后的迁移，以及迁移前后的物种、属性、邻域表一致性。
- 跨 rank 邻域搜索与周期方向的绕回处理。
- 全局归约接入 CFL、最大速度和最大加速度等求解器参数。
- rank-local 的 VTK/重启 I/O、负载均衡、边界条件处理。
- 使用 `mpiexec` 的多 rank 单元/集成测试，验证非周期和周期两种 slab 拓扑。
