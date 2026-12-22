# Cylinder WCSPH example

Run from the repository root with 8 MPI ranks:

```powershell
& 'C:\Program Files\Microsoft MPI\Bin\mpiexec.exe' -n 8 `
  'build\mpi\Release\sph-sim.exe' run 'examples\cylinder\wc_cylinder_dbp.cfg'
```

The case uses dynamic boundary particle density (`dynamic_boundary_density = true`),
minimum separation, XSPH/shifting, continuity density and far-field sponge.
Outputs are written to `log\wc_cylinder_dbp_10000_out` (history.csv and merged CGNS frames).

