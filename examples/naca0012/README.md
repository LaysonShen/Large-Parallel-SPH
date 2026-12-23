# NACA0012 CGNS particleization example

Input mesh: `naca0012_897x257_unstr.cgns` (user-supplied, not committed).

## Particleize the CGNS mesh

The graded lattice keeps the near-wall spacing small and grows the spacing toward
the 50-chord far field.  It also writes the particleized result back as CGNS.

```powershell
$env:SPH_CGNS_GRADED = '1'
$env:SPH_CGNS_NEAR_SPACING = '0.04'
$env:SPH_CGNS_FAR_SPACING = '2.0'
$env:SPH_CGNS_CLIP_RADIUS = '50'
.\build\mpi\Release\lpSPH.exe particleize `
  examples\naca0012\naca0012_897x257_unstr.cgns
Remove-Item Env:SPH_CGNS_GRADED, Env:SPH_CGNS_NEAR_SPACING, `
  Env:SPH_CGNS_FAR_SPACING, Env:SPH_CGNS_CLIP_RADIUS
```

This creates:

- `naca0012_897x257_unstr.cfg` - lpSPH case configuration
- `naca0012_897x257_unstr.particles` - text particle payload
- `naca0012_897x257_unstr_particles.cgns` - particleized CGNS output

The generated case is a 50-chord domain, steady, with the `k-omega-sst` RANS
model and turbulence transport enabled by default.

## Run

```powershell
& 'C:\Program Files\Microsoft MPI\Bin\mpiexec.exe' -n 8 `
  'build\mpi\Release\lpSPH.exe' run `
  'examples\naca0012\naca0012_897x257_unstr.cfg'
```

`history.csv` records per-step values including `du_rel`, `drho_rel`,
`max_density_error`, `cl`, `cd` and `cm`; merged CGNS frames are written every
100 steps.  WCSPH does not solve a linear pressure system, so
`residual = 0` and `log10_residual = -300` are sentinels.  Use `drho_rel`,
`du_rel` and `max_density_error` to judge convergence.

A 3% comparison requires the target Reynolds number and reference `Cd`/`Cl`;
those conditions are not implied by the CGNS geometry alone.
