Change log
==========

Unreleased
----------

- `Model.get_poles(method='lsce')` gave too high natural frequencies and wrong damping ratios when `freq_lower` was above 0 Hz: the poles were converted with the time step of the full spectrum instead of that of the band `[freq_lower, freq_upper]` (#32).
- `Model.get_poles(method='lscf')` returned unstable poles (negative damping ratios) when `freq_lower` was 0 Hz. The LSCF band now always starts at the first frequency line above 0 Hz (#34).

Version 0.32
------------

- Public names renamed to the SEP 2 spellings. The old names still work but raise a `DeprecationWarning`; they are removed in version 2.0.

  - `Model(lower=, upper=)` → `freq_lower`, `freq_upper` (also the attributes); `Model.get_constants(f_lower=, f_upper=)` → `freq_lower`, `freq_upper`.
  - `Model.nat_freq` → `natural_freq`, `Model.nat_xi` → `damping_ratio`, `Model.pole_xi` → `pole_damping_ratio`, `Model.pole_ind` → `pole_idx`.
  - `Model.H` and `SelectPolesQt.H` (reconstructed FRFs) → `frf_reconstructed`.
  - `LSFD`, `LSFD_proportional` and `LSFD_old`: `lower_ind=`, `upper_ind=` → `lower_idx`, `upper_idx`.

- New `ModelPoly` class for poly-reference (MIMO) FRFs of shape `(n_outputs, n_freq, n_inputs)`: poles and modal participation factors with the poly-reference LSCF (pLSCF) method, pole selection, and mode shapes with an LSFD that uses the participation factors. Separates closely spaced modes that `Model` merges. Builds on the single-reference pLSCF of draft PR #17.
- `stabilization._stabilization` takes `conjugate_pairs`; the `ModelPoly` stability chart sets it to `False`, so two poles closer than 0.001 Hz are both shown.

Version 0.31
------------

- `frf_type` renamed to `frf_form` in `Model`, and in the `LSFD`, `LSFD_proportional` and `LSFD_old` functions. `autoMAC` renamed to `auto_mac`. The old names still work but raise a `DeprecationWarning`.
- `Model.add_frf` works with pyFRF 1.5: it now calls pyFRF's `get_FRF` positionally.
- Curated the public API to match the SDyPy public-api contract (SEP 2).
- Documentation moved to the unified SDyPy docs standard.


Version 0.30
------------

- Added a Qt-based stability chart alongside the Tkinter one.
- `EMA` now imports without tkinter installed.
- Input validation and scoped warnings added across `Model`.
- Switched PyPI releases to trusted publishing.


Version 0.29
------------

- Added the **LSCE** method for parameter estimation, alongside LSCF.
- Added participation factor calculation to LSCE, matching LSCF.
- Fixed the LSCE lower frequency bound handling.
- Fixed stability chart markers not showing for stable poles.


Version 0.28
------------

- Improved the Tkinter stability chart: layout and toolbar placement.
- Deprecated `FRF_reconstruct`; use `get_constants` instead.


Version 0.27
------------

- **UFF** support: Import FRFs directly from UFF files. The `pyUFF <https://pypi.org/project/pyuff/>`_ package is used to read the UFF files.
- **Stability chart** upgrade: Show/hide unstable poles to improve the clearity of the chart.
- Documentation update.


Version 0.26
------------

- Include/exclude upper and lower **residuals**.
- **Driving point** implementation (scaling modal constants to modal shapes).
- Implementation of the **LSFD** method that assumes **proportional damping** (modal constants are real-valued).
- **FRF type** implementation (enables the use of accelerance, mobility or receptance).