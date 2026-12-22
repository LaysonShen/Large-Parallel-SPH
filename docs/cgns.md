# CGNS 输出

CGNS 是可选 I/O 后端。未定义 `SPH_HAS_CGNS` 时，`sph::io::write_cgns()` 仍可编译，
但调用会抛出 `CGNS support is not enabled`。

## 编译 CGNS

CGNS 本身也使用 CMake。启用 HDF5 时：

```sh
cmake -S cgns -B cgns-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCGNS_ENABLE_HDF5=ON \
  -DHDF5_ROOT=C:/opt/hdf5 \
  -DCMAKE_INSTALL_PREFIX=C:/opt/cgns
cmake --build cgns-build --config Release
cmake --install cgns-build --config Release
```

不使用 HDF5 时，把 `-DCGNS_ENABLE_HDF5=ON` 改为 `-DCGNS_ENABLE_HDF5=OFF`
（或直接省略），并去掉 `-DHDF5_ROOT`。

安装后把 CGNS 前缀加入项目的 `CMAKE_PREFIX_PATH`：

```sh
cmake -S . -B build \
  -DCMAKE_PREFIX_PATH="C:/opt/cgns;C:/opt/hdf5" \
  -DSPH_WITH_CGNS=ON
```

如果 HDF5 单独安装，也应把它的前缀加入 `CMAKE_PREFIX_PATH` 或传入
`HDF5_ROOT`。

## 在项目中启用

仓库已在 `CMakeLists.txt` 中接入 `cmake/FindCGNS.cmake` 和 `SPH_WITH_CGNS` 选项，使用 `-DSPH_WITH_CGNS=ON` 配置即可；`FindCGNS.cmake` 提供
`CGNS::CGNS`、`CGNS_INCLUDE_DIRS` 和 `CGNS_LIBRARIES`。工作区存在
`.deps/cgns-3.0/install` 时会优先于其他 CGNS 版本。

## 数据映射

每个 `ParticleSet` 写成一个 CGNS 3.0 SIDS 的 `Structured` 有序区域：

- `Base_t` 的 `CellDimension = 1`、`PhysicalDimension = 3`：粒子沿一维 `I` 排列，
  但仍保留完整的三维 `X/Y/Z` 坐标。
- `Zone_t` 尺寸为 `{I=n, CellSize=n-1, BoundaryVertexSize=0}`，即 `I=n, J=K=1`。
- 不使用 `Elements_t`。Tecplot 的 CGNS 导入器支持 IJK 有序区域，但不支持
  非结构 `NODE` 单元；后者会报 “cell dimension conflicts with element types”。
  CGNS 3.0 库本身允许 `CellDimension = 1`（CGNS 发行版的 `dbtest.c` 也这样写）。
- 坐标为 `CoordinateX/Y/Z`（`RealDouble`）；顶点解字段为 `Density`、`Pressure`、
  `VelocityX/Y/Z`（`RealDouble`）和 `Material`（`Integer`）。
- 粒子数为 0 时无法建立有效区域，`write_cgns` 在创建文件前抛出
  `std::runtime_error`；写入过程中任何 CGNS 调用失败都会关闭并删除半成品文件。
- CGNS 4.5 的 `cgnscheck` 对 `CellDimension = 1` 会给出 `INTERNAL: can't handle
  CellDim and/or Phydim < 2 or > 3`；这是检查器自身的限制，不是 CGNS 文件错误。
