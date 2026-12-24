# 设计说明：Large-Parallel-SPH

> 状态：Milestone 1（串行 CPU 垂直切片）
> 语言基线：C++14（启用 Kokkos 4 时，由 Kokkos 的 CMake 目标自行把标准提升到它要求的版本）
> 工具链基线：Windows Visual Studio 2017 / Linux GCC 9

## 1. 目标

一个**无网格、粒子型、多物理场** CFD 求解器：

- 轻量：核心不依赖重型框架，默认构建只需要 C++ 标准库。
- 现代：明确的模块边界、RAII、SoA 数据布局、编译期后端抽象。
- 模块化：内核函数、邻域搜索、物理方程、时间积分、I/O 彼此解耦。
- 可移植：同一套算法代码通过 Backend 契约运行在 Serial / Kokkos（CPU、CUDA、HIP、SYCL）上，
  后续再叠加 MPI 域分解。

## 2. 分层

```
              ┌────────────────────────────┐
              │        sph-sim (CLI)       │
              │   config → scene → run    │
              └─────────────┬──────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
 ┌──────▼──────┐    ┌───────▼───────┐    ┌──────▼──────┐
 │  sim/scene  │    │  physics/SPH  │    │   io/VTK    │
 │ 装配与运行   │    │ 密度/压力/加速度│    │  配置/输出   │
 └──────┬──────┘    └───────┬───────┘    └──────┬──────┘
        │                   │                   │
        │           ┌───────▼───────┐           │
        │           │ neighbor/cell │           │
        │           │ 网格 + 计数排序 │           │
        │           └───────┬───────┘           │
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                    ┌───────▼────────┐
                    │ backend 契约    │
                    │ Serial | Kokkos │
                    └────────────────┘
```

### 目录

| 目录 | 职责 |
|------|------|
| `include/sph/core` | 基础类型、`Vec3`、宏、计算域 |
| `include/sph/backend` | 后端契约：视图、循环、归约、原子操作、主机/设备拷贝 |
| `include/sph/math` | 核函数（Cubic spline）及其梯度 |
| `include/sph/data` | 粒子 SoA 容器 |
| `include/sph/neighbor` | 均匀网格单元表 + 计数排序 |
| `include/sph/physics` | 状态方程、SPH 密度/压力/加速度 |
| `include/sph/time` | 时间推进策略 |
| `include/sph/io` | 配置解析、VTK 输出、目录创建 |
| `include/sph/sim` | 场景生成与仿真装配 |
| `src` | CLI 入口 |
| `tests` | 无外部依赖的单元/集成测试 |

## 3. Backend 契约

Backend 是一个**静态多态**的 traits 类型（C++14 没有 concepts，用文档化契约约束）：

```cpp
struct Backend {
  template <class T> using View;       // 设备端拥有型一维视图
  template <class T> using HostView;   // 主机端镜像

  static void resize(View<T>&, Size);
  static void fill(View<T>&, const T&);

  static HostView<T> make_host(Size);
  static void copy_to_host(HostView<T>&, const View<T>&);
  static void copy_from_host(View<T>&, const HostView<T>&);

  template <class F> static void for_each(Size n, const F&);
  template <class T, class F> static T sum(Size n, const F&);
  template <class T, class F> static T max(Size n, const F&);
  template <class T> static T atomic_fetch_add(View<T>&, Size, const T&);
};
```

- `SerialBackend`：`View<T> = std::vector<T>`，主机与设备同一内存。
- `KokkosBackend`：`View<T> = Kokkos::View<T*, memory_space>`，
  循环/归约/原子操作映射到 Kokkos。

算法只依赖契约，不直接写 `for` 或 `Kokkos::parallel_for`。
主机侧读写通过 `HostBuffer` RAII 完成：构造时拷入，析构时按需拷回。

## 4. 数据布局

粒子采用 **SoA**：

```cpp
struct ParticleSet {
  View<Vec3> position, velocity, acceleration;
  View<Real> mass, density, pressure;
  View<Index> material;   // fluid / boundary
};
```

`Vec3` 是 3 个 `Real` 的平凡可拷贝结构。2D 计算把 `z` 固定为 0，
核函数按 `dimension` 选择归一化常数，因此同一套代码支持 1D/2D/3D。

## 5. 邻域搜索

- 均匀网格，单元边长 = 核支撑半径（`2h`）。
- 每步：计算单元 id → 原子计数 → 主机前缀和 → 原子散射排序。
- 邻居遍历只访问 3×3×3 单元；周期方向做绕回，并用小数组去重。
- 复杂度 O(N)（排序 O(N + cells)），适合 GPU。

## 6. 核支撑半径与 h

`h` 是核函数的平滑长度，不是支撑半径。各核的紧支撑半径显式约定为：

| 核 | 支撑半径 |
|---|---:|
| Cubic spline | `2h` |
| Wendland C2/C4/C6 | `2h` |
| Quintic spline | `3h` |
| Truncated Gaussian | `4h` |

邻域网格的单元尺寸应不小于当前所用核的支撑半径；混合使用多个核时取最大值。核归一化按 1D/2D/3D 分别计算。
## 7. 物理模型（Milestone 1）

- 密度求和：`ρ_i = Σ_j m_j W_ij`
- Tait 状态方程：`p = B((ρ/ρ0)^γ − 1)`，`B = ρ0 c0² / γ`，压力下限 0
- 动量方程：压力 + Monaghan 人工粘性
- 边界：动态边界粒子（固定速度，参与密度与压力贡献）+ 计算域夹紧
- 时间推进：半隐式 Euler；CFL 条件基于声速、最大速度与最大加速度
- 输出：VTK XML 多块格式（`.vtm` 入口 + `.vtu` 的 `UnstructuredGrid` 数据），可直接用 ParaView 打开

## 8. 路线图

P1 的优先级调整为：**离散格式、矩阵求解、湍流模型**。验证固定使用 **NACA0012 二维翼型** 与 **经典圆柱绕流**；详见 [`p1_plan.md`](p1_plan.md)。

| 里程碑 | 内容 |
|--------|------|
| M1 | 串行 CPU：核函数、邻域表、WCSPH、VTK、配置、测试 |
| M2 | Kokkos 后端：同一算法在 CPU/CUDA/HIP/SYCL 编译 |
| M3 | 时间积分升级（Verlet / 自适应 dt）、边界与稳定性改进 |
| M4 | MPI + Zoltan 域分解与粒子迁移 |
| M5 | preCICE 多学科耦合、更多本构/物理模块 |
| M6 | 性能基准、重启、并行 VTK |

## 9. 设计原则

1. **算法不知道后端**：后端差异只存在于 `backend/`。
2. **数据与物理分离**：`ParticleSet` 是纯数据，物理模块只读/写视图。
3. **可测试性优先**：核函数归一化、邻域正确性、EOS、配置解析、短时稳定性都有测试。
4. **增量可运行**：每个里程碑都能构建、运行、输出可视图。
