# Direct Pixel-Level unWISE Survey for 2020–2024 Obscured Nuclear Outbursts (DH8)

Reproducible analysis package, RNAAS manuscript, and Astronomer's Telegram (ATel) draft accompanying *"An Ongoing Optically Silent Mid-Infrared Nuclear Super-Outburst in the Local LIRG UGC 9396 and Three Additional 2020--2024 Nuclear Dust Echoes from a Direct Pixel-Level unWISE Survey"* by Raphael Charriez.

## Headline Pixel-Verified Discoveries (`1,282` Local Galaxies, `D = 35–200 Mpc`)
1. **UGC 9396 (`PGC 52171`, `z = 0.03604`, `D = 153.0 Mpc`, LIRG):** Ongoing, optically silent (`0` nuclear ZTF alerts; `SN 2020mvp` is `11.01"` off-nuclear) nuclear super-outburst (`+532σ` unWISE `4.6 μm` monopole, `dip = 0.01`, `0.27"` from nucleus / `FIRST J143545.7+244332`). Dead-flat `2010–2019.5`, then monotonically rising `2020` (`-0.21 mag`) → `2021` (`-0.48 mag`) → `2022` (`-0.69 mag`) → `2023–2024` (`-0.76 mag` in `5.5"`, `-0.65 mag` in `8.25"`, `2.01×` baseline flux, `T_dust ≈ 630 K`, `L_W2 ≈ 1.05×10^43 erg/s`, `E_MIR > 1.3×10^51 erg`). Three same-image field stars flat (`+0.016..+0.037 mag`).
2. **MCG −02-51-004 (`PGC 64373`, `D = 93.1 Mpc`, quiescent non-AGN spiral):** 9 years dead stellar host (`W1−W2 ≈ −0.04`) → optically silent `2019–2023` dust echo peaking in `2022.76` (`ΔW2 = −0.36 mag`, `>18σ`, `+56σ` unWISE monopole, `0.13"` nuclear, `T_dust ≈ 590 K`, `L_W2 = 1.22×10^42 erg/s`), decaying cleanly back to baseline by `2024.31`.
3. **IC 3213 (`PGC 40042`, `z = 0.03396`, `D = 145.7 Mpc`, E/S0):** Optically silent (`0` positive ZTF alerts) `+252σ` nuclear monopole (`0.16"` offset, `dip = 0.02`, `ΔW2 = −0.25 mag`, `T_dust ≈ 814 K`, `L_W2 ≈ 8.0×10^42 erg/s`), coincident with `1eRASS J122207.4+235207` and `2SXPS 187232`.
4. **NGC 513 (`D = 81.3 Mpc`, Seyfert 2):** 6 years flat → synchronized optical (`ZTF19abytkwz`, `30` positive-flux nuclear alerts starting `2019.79`) + mid-IR (`ΔW2 = −0.61 mag`, `+413σ` unWISE monopole, `0.32"` nuclear, `T_dust ≈ 1,135 K`) turn-on sustained through 2024.

## Key Methodological Warning
Direct pixel-level verification in both masked (`-m`) and unmasked (`-u`) `unWISE neo11` coadds exposed a final-epoch (`2024.46`) `NEOWISE-R` `w2mpro` PSF-fitting artifact on bright resolved galaxies (e.g., `NGC 34`, which showed an apparent `−0.37 mag` catalog jump despite flat circular-aperture flux and dipole ratio `7.14`). Fixed circular-aperture pixel differencing eliminates this failure mode cleanly.

## Contents
- `rnaas_submission/rnaas_paper7.tex` — Strict RNAAS manuscript (`aastex631`).
- `ATEL_DRAFT_UGC9396.txt` — Ready-to-post Astronomer's Telegram draft for `UGC 9396`.
- `fig1_dh8_unwise_eruptions.png` — 300-dpi figure with 4.6 μm pixel-difference monopole stamps & Legacy DR10 insets.
- `data/` & `scripts/` — Complete reproducible survey, aperture verification, and figure-generation code.
