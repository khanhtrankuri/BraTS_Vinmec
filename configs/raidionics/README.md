# Raidionics comparison configuration

- `blank_main_config.ini` — verbatim copy of the upstream template
  (https://github.com/dbouget/raidionics_rads_lib/blob/master/blank_main_config.ini, BSD-2-Clause),
  retrieved 2026-12-04. `neuroguard.comparators.RaidionicsAdapter.stage()` fills one config per case.
- `region_mapping.json` — explicit mapping of Raidionics output labels to NeuroGuard regions.
  `"verified": false` until checked against the installed model's own output description.

Raidionics is **not installed** in the `khanh` environment and has **not been run** in this project.
