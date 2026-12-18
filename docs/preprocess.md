# 预处理模块

预处理模块负责把几何和场景描述转换为求解器可以使用的粒子初值。求解器本身只做计算，
不负责读取几何、生成点阵或决定流体/边界材料。

## 分层

```
geometry.hpp      设备友好的几何区域：contains / signed_distance / bounds
        │
        ▼
lattice.hpp       主机侧点阵采样：在区域内生成 std::vector<Vec3>
        │
        ▼
scene_builder.hpp 组装 SoA ParticleSet，并上传到 Backend
```

### `geometry.hpp`

提供 `BoxRegion`、`SphereRegion` 和有限长轴对齐 `CylinderRegion`。这些类型只依赖
`Vec3`、`SPH_HD` 和标准数学函数，可在设备端内核中调用：

- `contains(const Vec3&)`：判断点是否在区域内；
- `signed_distance(const Vec3&)`（以及 `sdf` 别名）：返回有符号距离，位于内部时为负；
- `bounds()`：返回轴对齐包围盒，供点阵采样使用。

### `lattice.hpp`

`generate_lattice(region, spacing, dimension, fixed_coordinate)` 用 x/y/z 三重循环采样
区域包围盒内的格点中心。前 `dimension` 个轴参与采样；非活跃轴保持
`fixed_coordinate` 的坐标（默认原点）。只有通过 `region.contains()` 的点会被保留。

`Region` 是模板接口，不要求继承基类；只需要提供：

```cpp
bool contains(const Vec3&) const;
BoxRegion bounds() const;
```

`generate_solid_lattice()` 是实心采样的语义别名。`generate_shell_lattice(outer, inner, ...)`
保留在 `outer` 内但不在 `inner` 内的点，可用于流体区域外侧的边界层；
`generate_box_shell_lattice()` 是箱体的便捷封装。

### `scene_builder.hpp`

```cpp
template <class Backend>
ParticleSet<Backend> build_particles(const std::vector<Vec3>& fluid_positions,
                                    const std::vector<Vec3>& boundary_positions,
                                    Real spacing, Real rho0, int dimension);
```

流体点先写入，边界点随后写入。所有 SoA 字段都会初始化：

- `position`：输入点坐标；
- `velocity`、`acceleration`：零向量；
- `mass = rho0 * spacing^dimension`；
- `density = rho0`，`pressure = 0`；
- `material = 0`（流体）或 `1`（边界）。

函数使用 `backend::HostVector` 暂存主机数据，再通过 `backend::upload` 上传，不直接调用
Kokkos 或 MPI。

## 示例

```cpp
BoxRegion fluid_box(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.5, 0.0));
BoxRegion wall_box(Vec3(-0.1, -0.1, 0.0), Vec3(1.1, 0.6, 0.0));

const auto fluid = generate_lattice(fluid_box, 0.02, 2);
const auto walls = generate_shell_lattice(wall_box, fluid_box, 0.02, 2);

using Backend = SerialBackend;
auto particles = build_particles<Backend>(fluid, walls, 0.02, 1000.0, 2);
```

## 后续几何导入

STL/CAD 导入器应作为 `preprocess` 的新数据源，而不是进入求解器：

1. 读取三角网格或 CAD 曲面，转换为统一的主机侧网格/隐式几何；
2. 提供与 `Region` 相同的 `contains()`、`bounds()`，必要时提供 `signed_distance()`；
3. 用 `generate_lattice()` 或 `generate_shell_lattice()` 采样；
4. 将流体点和边界点分别交给 `build_particles()`。

这样网格导入、点阵采样、材料分类和 Backend 上传都停留在预处理层，求解器仍然只接收
已经准备好的 `ParticleSet`。