# NACA0012 CGNS particleization example

Input mesh: `naca0012_897x257_unstr.cgns` (user-supplied, not committed).

Generate a uniform-lattice SPH case and run it with 8 MPI ranks from the repository root:

```powershell
$env:SPH_CGNS_UNIFORM = '1'
$env:SPH_CGNS_SPACING = '0.1'
$env:SPH_CGNS_CLIP_RADIUS = '3'
.\build\mpi\Release\sph-sim.exe particleize `
  examples\naca0012\naca0012_897x257_unstr.cgns
Remove-Item Env:SPH_CGNS_UNIFORM, Env:SPH_CGNS_SPACING, Env:SPH_CGNS_CLIP_RADIUS
```

Then set the following keys in the generated `naca0012_897x257_unstr.cfg`:

```ini
steps = 10000
output_interval = 100
particle_shifting = 0.05
minimum_separation = 0.05
clamp_negative_pressure = true
```

Run:

```powershell
& 'C:\Program Files\Microsoft MPI\Bin\mpiexec.exe' -n 8 `
  'build\mpi\Release\sph-sim.exe' run `
  'examples\naca0012\naca0012_897x257_unstr.cfg'
```

The 10000-step benchmark writes 100 merged CGNS frames and a 10001-row `history.csv`
under the configured `output_dir`. The validated run is archived in
`log\wc_naca0_10000_final_out` with log `log\wc_naca0_10000_final.log`.
