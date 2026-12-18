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

当前仓库尚未在 `CMakeLists.txt` 中接入 `cmake/FindCGNS.cmake` 和
`SPH_WITH_CGNS` 选项。接入后，可用上面的 `-DSPH_WITH_CGNS=ON` 配置；
`FindCGNS.cmake` 会提供 `CGNS::CGNS`、`CGNS_INCLUDE_DIRS` 和
`CGNS_LIBRARIES`。

## 数据映射

每个 `ParticleSet` 写成一个 `Unstructured` 区域。每个粒子对应一个 `NODE`
单元（1 个节点），坐标为 `CoordinateX/Y/Z`，顶点解字段为 `Density`、
`Pressure`、`VelocityX/Y/Z` 和 `Material`。粒子数为 0 时会尝试写零长度区域；
若所用 CGNS 版本不接受空区域，错误信息来自 `cg_get_error()`。