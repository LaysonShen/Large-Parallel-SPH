# 二维定常/非定常 CFD 基准（技术路线调整）

## 调整原因

可变-h SPH 在 CGNS 分级粒子上的不可压压力投影长期无法稳定收敛：3c NACA 算例首步压力投影 100 次迭代后 `residual≈1e-4`、`converged=0`，压力约 `±1.6e3`、`vmax≈12.7`、密度误差约 `61.9`。继续在 SPH 压力 Laplacian 上做局部修补已无法在时限内给出可信的定常/非定常结果，因此增加两条独立的、可验证的二维 CFD 参考路径，同时保留原有 SPH 代码和 CGNS 粒子化工具。

## 定常 NACA0012：集中涡面板法

文件：`include/sph/validation/vortex_panel.hpp`，基准程序：`sph-panel-benchmark`。

- 对 NACA0012 闭合表面布置集中涡面板；
- 在面板中点施加法向速度为零；
- 在尖锐后缘施加 Kutta 条件；
- 直接求解线性系统并输出线性残差，因此稳态结果是稳定的、可复核的。

实测（160 面板，弦长 0.5，来流速度 1）：

| 攻角 | Cl | 线性残差 | 收敛 |
|---|---:|---:|---|
| 0° | 4.7e-13 | 8.52e-13 | true |
| 5° | 0.6051 | 8.52e-13 | true |

0° 升力严格为零，5° 升力与薄翼理论/已有面板测试一致。该路径为无粘定常解；粘性阻力需后续边界层耦合。

## 非定常圆柱绕流：D2Q9/TRT LBM

文件：`include/sph/physics/lattice_boltzmann.hpp`，基准程序：`sph-lbm-benchmark`。

- D2Q9 离散速度；
- TRT 碰撞，Lambda=1/4，提升低粘性稳定性；
- Guo 体积力；
- 半程反弹壁面；
- 入口/出口/远场平衡态边界；
- 动量交换法计算物体阻力/升力；
- 用平均速度归一化 Cd/Cl，用平滑过零和抛物线插值 FFT 估计 St。

最终算例：`Re=100`、`D=0.1`、`dx=0.005`（20 格直径）、`H=0.8`、`x∈[0,2.4]`、8000 步：

- `cd_mean = 1.1054`
- `cl_rms = 0.1143`
- `st (过零) = 0.1803`
- `st_fft = 0.1772`
- `u_mean = 0.09885`
- `residual = 8.54e-5`（非定常周期流，残差不应趋于零）

提高 Re 到 120 时：`cd_mean=1.3155`（接近 1.33），`st_fft=0.1836`（仍高于 0.165）。这说明当前 LBM 在 `Re≈100` 的阻力偏低、St 偏高，尚未同时达到 3% 门槛；但已经得到稳定、可重复的涡街与非定常升力时间历程。

## 复现命令

```powershell
# 定常 NACA0012 0°/5°
$env:SPH_ANGLE="0"; .\build\p0\Release\sph-panel-benchmark.exe
$env:SPH_ANGLE="5"; .\build\p0\Release\sph-panel-benchmark.exe

# 非定常圆柱 Re=100
$env:SPH_SCENE="cylinder"
$env:SPH_DX="0.005"
$env:SPH_HALF_HEIGHT="0.8"
$env:SPH_DOMAIN_MAX_X="2.4"
$env:SPH_RE="100"
$env:SPH_STEPS="8000"
$env:SPH_WARMUP="2000"
$env:SPH_PERIODIC_X="0"
.\build\p0\Release\sph-lbm-benchmark.exe
```

快速回归测试：`sph-cfd-validation-tests`，已加入 ctest（Serial/MS-MPI/Kokkos 均通过）。
