# MS-MPI 工作区本地依赖状态

## 结论

`.deps/msmpi/install` **未填充**。当前环境无法在不联网、无管理员权限、仅使用 VS2022 的条件下组装可用的 MS-MPI SDK/runtime。

## 已有的内容

- MS-MPI 官方源码浅克隆：`.deps/msmpi/src`
  - HEAD: `f2d849ff483b36add9bc2d18c6d7bbc9ce38f4ad`（2024-03-05）
- MPI C 头文件：`.deps/msmpi/src/src/include/mpi.h`
  - `MSMPI_VER 0x100`
  - 还需要同目录的 `mpifptr.h`（`x64/mpifptr.h`）
- MS-MPI 解决方案：`.deps/msmpi/src/src/msmpi.sln`
  - 含 `msmpi`、`mpiapi`、`mpiexec`、`smpd`、`pmilib`、`mpiio`、Fortran 绑定等约 20 个项目
- CBT 构建工具：`.deps/msmpi/src/.build/CBT/CBT.Core.dll`

## 缺失的内容

在这些位置均未找到可用的 `mpi.h`、`msmpi.lib`、`msmpi.dll`、`mpiexec.exe` 或 `msmpisdk*.nupkg`：

- `%USERPROFILE%\.nuget\packages`
- `%LOCALAPPDATA%\NuGet\Cache`
- `C:\Program Files (x86)\Microsoft SDKs\MPI`
- `C:\Program Files\Microsoft MPI`
- Visual Studio 2022 安装目录
- Windows SDK（仅 10.0.19041.0 / 10.0.26100.0，无 MS-MPI）
- Chocolatey / `C:\tools` / vcpkg / Downloads / WinGet 包目录

## 为什么不直接构建源码

源码构建的前置条件（见 `.deps/msmpi/src/README.md` 与 `Directory.Build.props`）：

- Visual Studio 2017 的 `v141` 工具集
  - 本机只有 VS2022 的 MSVC 14.44（`v143`）
- Windows SDK `10.0.16299.0`
  - 本机只有 `10.0.19041.0` 和 `10.0.26100.0`
- Windows WDK
- GFortran（`Directory.Build.props` 中硬编码了 MinGW 路径）
- Perl
- CBT/NuGet 包还原（需要网络）
- `msmpi.sln` 中约 20 个项目，包括 launch service、SMPD、PMI、Fortran 绑定等

这不是一个边界清晰的最小构建，因此没有尝试构建。

## 建议的下一步

在有网络/管理员权限的机器上获取 MS-MPI 10.1.x：

1. SDK：NuGet 包 `msmpisdk`（提供 `mpi.h`、`msmpi.lib`）
2. Runtime：MS-MPI v10.1.2 安装包（提供 `msmpi.dll`、`mpiexec.exe`、`smpd.exe`）

然后按 CMake 期望的布局放入：

```text
.deps/msmpi/install/
  Include/mpi.h
  Lib/x64/msmpi.lib
  Bin/msmpi.dll
  Bin/mpiexec.exe
  Bin/smpd.exe
```

配置命令：

```powershell
cmake -S . -B build -DSPH_WITH_MPI=ON
```

或者直接安装官方 MS-MPI SDK 与 Runtime，让 `find_package(MPI)` 自动发现。Runtime 安装通常需要管理员权限注册 SMPD 服务；若没有管理员权限，可改在 WSL2/Linux 中用 Open MPI 3.1 验证 MPI 路径。
