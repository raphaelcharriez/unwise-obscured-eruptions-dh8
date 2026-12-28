"""Build Paper #7 (DH8+DH8b: Direct Pixel-Level unWISE Survey for 2020-2024 Obscured Nuclear Outbursts)
AND Ready-to-Post Astronomer's Telegram (ATel) Draft for UGC 09396!
  1. Generates 300-dpi 3-panel multi-observatory Figure 1 with ACTUAL 4.6 um unWISE (neo11 - neo6)
     pixel-difference monopole stamps + 45" Legacy DR10 optical cutouts alongside 14-yr light curves:
       Panel A: UGC 09396 (ongoing 2020->2024 monotonically rising -0.76 mag, +532 sigma monopole, optically silent!)
       Panel B: MCG -02-51-004 (2019-2023 optically silent dust echo in dead W1-W2=-0.04 spiral, +56 sigma monopole!)
       Panel C: IC 3213 (+252 sigma optically silent E/S0) & NGC 0513 (+413 sigma Sy2 + ZTF19abytkwz turn-on!)
  2. Writes strict RNAAS manuscript (<=150w abstract, <=1500w body, 1 fig, 1 table, <=10 refs) + Overleaf .zip.
  3. Writes ready-to-submit Astronomer's Telegram (ATel) draft for UGC 09396.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

from xcube.dh8b_unwise_pixel_hunt import fetch_w12

DH8_DIR = Path("data/xcube/dh8_neowise_tde")
OUT_DIR = Path("data/xcube/paper7_dh8_unwise_eruptions")
SUB_DIR = OUT_DIR / "rnaas_submission"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)


def get_diff_stamp(ra: float, dec: float) -> np.ndarray | None:
    d11 = fetch_w12("neo11", ra, dec, size=32)
    d6 = fetch_w12("neo6", ra, dec, size=32)
    if not (d11 and d6) or d11["i2"].shape != d6["i2"].shape:
        return None
    dn2 = np.maximum(d11["n2"] - d6["n2"], 1.0)
    inew2 = (d11["n2"] * d11["i2"] - d6["n2"] * d6["i2"]) / dn2
    diff = inew2 - d6["i2"]
    return diff - np.median(diff)


def make_figure() -> Path:
    vet_dh8b = {x["meta"]["name"]: x for x in json.loads((DH8_DIR / "dh8b_forensic_vet.json").read_text())}
    vet_dh8 = json.loads((DH8_DIR / "dh8_forensic_vet.json").read_text())
    ann = json.loads((DH8_DIR / "dh8b_top4_annual_nersc.json").read_text())["annual_2020_2024"]

    # Fetch 32x32 (88"x88") 4.6 um unWISE pixel-difference monopole stamps
    stamp_ugc = get_diff_stamp(218.94059, 24.72576)
    stamp_mcg = get_diff_stamp(303.91621, -13.62189)
    stamp_513 = get_diff_stamp(21.11178, 33.79953)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.labelsize": 8.6,
        "axes.titlesize": 8.6,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(3, 1, figsize=(7.9, 9.2), dpi=300)
    plt.subplots_adjust(hspace=0.40, left=0.105, right=0.885, top=0.955, bottom=0.06)

    # ------------------------------------------------------------------
    # PANEL A: UGC 09396 (PGC 52171, z=0.0360, D=153 Mpc) — Ongoing Super-Outburst!
    # ------------------------------------------------------------------
    ax = axes[0]
    lc_u = vet_dh8b["UGC 09396"]["unwise_lc"]
    # Combine pre-2020 annual unWISE slices (2010..2019.5) + NERSC exact annual 2020, 2021, 2022, 2023-24!
    # Note: normalize both relative to 2010-2019 neo6 baseline (~+0.045 vs 2010 AllWISE)
    yrs_pre = [p["yr"] for p in lc_u if p["yr"] <= 2019.6]
    dw2_pre = [p["dw2_vs_2010"] - 0.045 for p in lc_u if p["yr"] <= 2019.6]
    dw1_pre = [p["dw1_vs_2010"] - 0.045 for p in lc_u if p["yr"] <= 2019.6]
    dcol_pre = [p["dcol_vs_2010"] for p in lc_u if p["yr"] <= 2019.6]

    sl_u = ann["UGC 09396"]["slices"]
    yrs_u = yrs_pre + [s["yr"] for s in sl_u]
    dw2_u = dw2_pre + [s["dw2_5"] for s in sl_u]
    dw1_u = dw1_pre + [s["dw1"] for s in sl_u]
    dcol_u = dcol_pre + [s["dcol"] for s in sl_u]

    ax.axhline(0.0, color="gray", ls=":", lw=0.8, alpha=0.7)
    ax.plot(yrs_u, dw2_u, "o-", color="#c0392b", ms=6.2, lw=1.7, zorder=5, label=r"$\Delta W2$ (4.6 $\mu$m, $r=5.5^{\prime\prime}$ fixed aperture)")
    ax.plot(yrs_u, dw1_u, "s--", color="#2980b9", ms=5.0, lw=1.3, zorder=4, label=r"$\Delta W1$ (3.4 $\mu$m, $r=5.5^{\prime\prime}$ fixed aperture)")
    ax.set_ylim(0.18, -0.95)  # inverted mag: brighter UP!
    ax.set_xlim(2009.8, 2025.3)
    ax.set_ylabel(r"$\Delta m$ vs. 2010–19 (mag)", color="#c0392b")
    ax.tick_params(axis="y", colors="#c0392b")
    ax.grid(True, alpha=0.22, lw=0.6)

    ax2 = ax.twinx()
    ax2.plot(yrs_u, [0.14 + c for c in dcol_u], "^:", color="#8e44ad", ms=4.8, lw=1.1, alpha=0.9, label=r"Core $W1-W2$ color")
    ax2.set_ylim(-0.02, 0.78)
    ax2.set_ylabel(r"$W1-W2$ (mag)", color="#8e44ad")
    ax2.tick_params(axis="y", colors="#8e44ad")

    ax.annotate("Still rising at NEOWISE end!\n−0.76 mag (2.01×), +532σ monopole\n0.27″ nuclear, 0 ZTF nuclear alerts",
                xy=(2023.75, -0.759), xytext=(2016.3, -0.77),
                fontsize=6.8, color="#922b21", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fff6f5", ec="#c0392b", lw=0.7, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0))
    ax.text(2014.8, 0.11, "10 yr flat quiescence (3 field stars: +0.02 mag)", fontsize=6.7, color="#444444")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92, fontsize=6.5)
    ax.set_title(r"A. UGC 9396 ($z=0.0360$, $D=153$ Mpc, LIRG): Ongoing Optically Silent Super-Outburst ($L_{W2}\approx10^{43}$ erg s$^{-1}$)",
                 fontweight="bold", pad=5)

    # Embedded 4.6 um unWISE difference monopole stamp (neo11 - neo6) + Legacy DR10!
    if stamp_ugc is not None:
        ins = inset_axes(ax, width="11.5%", height="46%", loc="lower left",
                         bbox_to_anchor=(0.015, 0.14, 0.98, 0.56), bbox_transform=ax.transAxes, borderpad=0)
        vmax = float(np.percentile(stamp_ugc, 99.8))
        ins.imshow(stamp_ugc, origin="lower", cmap="inferno", vmin=-0.15 * vmax, vmax=vmax)
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor("white"); sp.set_linewidth(0.9)
        ins.set_xlabel("W2 Diff (+532σ)", fontsize=5.6, labelpad=1.5)
    cu = DH8_DIR / "cutouts" / "UGC_09396_lsdr10_45as.jpg"
    if cu.exists():
        ins_o = inset_axes(ax, width="11.5%", height="46%", loc="lower left",
                           bbox_to_anchor=(0.145, 0.14, 0.98, 0.56), bbox_transform=ax.transAxes, borderpad=0)
        ins_o.imshow(mpimg.imread(cu))
        ins_o.plot(90, 90, "+", color="#00ffff", ms=6, mew=1.0)
        ins_o.set_xticks([]); ins_o.set_yticks([])
        for sp in ins_o.spines.values():
            sp.set_edgecolor("white"); sp.set_linewidth(0.9)
        ins_o.set_xlabel("LS DR10 45″", fontsize=5.6, labelpad=1.5)

    # ------------------------------------------------------------------
    # PANEL B: MCG -02-51-004 (PGC 64373, D=93.1 Mpc) — Optically Silent Dust Echo in Dead Spiral!
    # ------------------------------------------------------------------
    ax = axes[1]
    m_aw = vet_dh8["MCG -02-51-004"]["allwise"]
    m_nw = vet_dh8["MCG -02-51-004"]["neowise"]
    m_all = sorted(m_aw + m_nw, key=lambda x: x["yr"])
    myr = [s["yr"] for s in m_all]
    mw2 = [s["w2"] for s in m_all]
    me2 = [s["ew2"] for s in m_all]
    mcol = [s.get("col", s.get("w1_w2", 0.0)) for s in m_all]

    ax.errorbar(myr, mw2, yerr=me2, fmt="o-", color="#c0392b", ms=4.5, lw=1.2, capsize=2, zorder=5,
                label="AllWISE/NEOWISE-R W2 (mag)")
    ax.set_ylim(11.48, 10.78)
    ax.set_xlim(2009.8, 2025.3)
    ax.set_ylabel("WISE W2 (mag)", color="#c0392b")
    ax.tick_params(axis="y", colors="#c0392b")
    ax.grid(True, alpha=0.22, lw=0.6)

    ax2 = ax.twinx()
    ax2.plot(myr, mcol, "^:", color="#8e44ad", ms=4.2, lw=1.0, alpha=0.9, label=r"$W1-W2$ color")
    ax2.set_ylim(-0.12, 0.38)
    ax2.set_ylabel(r"$W1-W2$ (mag)", color="#8e44ad")
    ax2.tick_params(axis="y", colors="#8e44ad")

    ax.annotate("2022.76 peak: ΔW2 = −0.36 mag (>18σ)\n" + r"$T_{\rm dust}\approx590$ K, +56σ unWISE monopole" + "\n0 ZTF alerts; returned to baseline 2024.3",
                xy=(2022.76, 11.001), xytext=(2014.9, 10.97),
                fontsize=6.7, color="#922b21", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fff6f5", ec="#c0392b", lw=0.7, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9))
    ax.text(2013.8, 11.42, "9 yr dead stellar baseline (W1−W2 ≈ −0.04; star control RMS 0.016)", fontsize=6.6, color="#444444")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92)
    ax.set_title(r"B. MCG −02-51-004 ($D=93.1$ Mpc, quiescent non-AGN spiral): 2019–2023 Optically Silent Dust Echo",
                 fontweight="bold", pad=5)

    if stamp_mcg is not None:
        ins2 = inset_axes(ax, width="11.5%", height="46%", loc="lower left",
                          bbox_to_anchor=(0.015, 0.20, 0.98, 0.56), bbox_transform=ax.transAxes, borderpad=0)
        vmax = float(np.percentile(stamp_mcg, 99.8))
        ins2.imshow(stamp_mcg, origin="lower", cmap="inferno", vmin=-0.15 * vmax, vmax=vmax)
        ins2.set_xticks([]); ins2.set_yticks([])
        for sp in ins2.spines.values():
            sp.set_edgecolor("white"); sp.set_linewidth(0.9)
        ins2.set_xlabel("W2 Diff (+56σ)", fontsize=5.6, labelpad=1.5)

    # ------------------------------------------------------------------
    # PANEL C: NGC 0513 (+413σ Sy2 + ZTF19abytkwz) & IC 3213 (+252σ Optically Silent E/S0)
    # ------------------------------------------------------------------
    ax = axes[2]
    n_aw = vet_dh8["NGC 0513"]["allwise"]
    n_nw = vet_dh8["NGC 0513"]["neowise"]
    n_all = sorted(n_aw + n_nw, key=lambda x: x["yr"])
    ax.errorbar([s["yr"] for s in n_all], [s["w2"] - 10.00 for s in n_all], yerr=[s["ew2"] for s in n_all],
                fmt="o-", color="#c0392b", ms=4.5, lw=1.3, capsize=2, zorder=5,
                label=r"NGC 513 (Sy2, $D=81$ Mpc, +413σ): $\Delta W2$ vs. 2016–19")

    # Overlay IC 3213 annual fixed-aperture unWISE curve relative to 2015-17 min (+0.12 vs 2010)
    lc_i = vet_dh8b["IC 3213"]["unwise_lc"]
    ax.plot([p["yr"] for p in lc_i], [p["dw2_vs_2010"] - 0.12 for p in lc_i], "s--", color="#1b4f9c",
            ms=5.2, lw=1.4, zorder=4, label=r"IC 3213 (E/S0, $D=146$ Mpc, +252σ, opt. silent): $\Delta W2$")

    ax.axvspan(2019.79, 2023.85, color="#f5a623", alpha=0.14, zorder=1)
    ax.text(2021.82, -0.74, "NGC 513: ZTF19abytkwz\n(30 +flux nuclear alerts)",
            ha="center", va="top", fontsize=6.6, color="#9a5b00", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="#fff8eb", ec="#e09a2b", lw=0.6, alpha=0.94))

    ax.axhline(0.0, color="gray", ls=":", lw=0.8, alpha=0.7)
    ax.set_ylim(0.18, -0.80)
    ax.set_xlim(2009.8, 2025.3)
    ax.set_xlabel("Year (UT)")
    ax.set_ylabel(r"$\Delta W2$ vs. Pre-Outburst Min (mag)")
    ax.grid(True, alpha=0.22, lw=0.6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.set_title("C. Synchronized Seyfert-2 Turn-On (NGC 513, +413σ) & Optically Silent E/S0 Outburst (IC 3213, +252σ)",
                 fontweight="bold", pad=5)

    if stamp_513 is not None:
        ins3 = inset_axes(ax, width="11.5%", height="46%", loc="lower left",
                          bbox_to_anchor=(0.015, 0.18, 0.98, 0.56), bbox_transform=ax.transAxes, borderpad=0)
        vmax = float(np.percentile(stamp_513, 99.8))
        ins3.imshow(stamp_513, origin="lower", cmap="inferno", vmin=-0.15 * vmax, vmax=vmax)
        ins3.set_xticks([]); ins3.set_yticks([])
        for sp in ins3.spines.values():
            sp.set_edgecolor("white"); sp.set_linewidth(0.9)
        ins3.set_xlabel("NGC 513 (+413σ)", fontsize=5.5, labelpad=1.5)
    ci = DH8_DIR / "cutouts" / "IC_3213_lsdr10_45as.jpg"
    if ci.exists():
        ins_i = inset_axes(ax, width="11.5%", height="46%", loc="lower left",
                           bbox_to_anchor=(0.145, 0.18, 0.98, 0.56), bbox_transform=ax.transAxes, borderpad=0)
        ins_i.imshow(mpimg.imread(ci))
        ins_i.plot(90, 90, "+", color="#00ffff", ms=6, mew=1.0)
        ins_i.set_xticks([]); ins_i.set_yticks([])
        for sp in ins_i.spines.values():
            sp.set_edgecolor("white"); sp.set_linewidth(0.9)
        ins_i.set_xlabel("IC 3213 45″", fontsize=5.5, labelpad=1.5)

    out_png = OUT_DIR / "fig1_dh8_unwise_eruptions.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    shutil.copy2(out_png, SUB_DIR / "fig1_dh8_unwise_eruptions.png")
    print(f"Generated {out_png} ({out_png.stat().st_size // 1024} KB)")
    return out_png


ATEL_TEXT = """Title: Discovery of an Ongoing, Optically Silent Mid-Infrared Nuclear Super-Outburst in the Local LIRG UGC 9396 (PGC 52171) from Direct Pixel-Level unWISE Difference Imaging

Author: Raphael Charriez (Independent Researcher)

Subjects: Infra-Red, AGN, Transients, Tidal Disruption Events

Tweet: Ongoing optically silent nuclear MIR super-outburst discovered in local LIRG UGC 9396 (D=153 Mpc): +532-sigma unWISE monopole (0.27" nuclear), rising monotonically 2020->2024 to -0.76 mag (2.01x W2 flux, L_W2 ~ 10^43 erg/s, E_MIR > 1.3e51 erg). Urgent radio/NIR/X-ray follow-up encouraged!

We report the discovery of an unreported, ongoing, optically obscured nuclear mid-infrared (MIR) super-outburst in the nearby luminous infrared galaxy UGC 9396 (PGC 52171; J2000 RA = 14:35:45.74, Dec = +24:43:32.7, z = 0.03604, D = 153.0 Mpc, log M_* = 11.40, log L_TIR = 44.72 erg/s), identified during a full-sky direct pixel-level unWISE (neo11 minus neo6; 2020-2024 minus 2010-2019) search of 1,282 local HECATE/RBGS galaxies.

1. 14-YEAR FIXED-APERTURE PIXEL-LEVEL LIGHT CURVE:
Using coverage-weighted annual unWISE coadd differences (allwise, neo1-neo9, neo11) in fixed circular apertures (r = 5.5" and 8.25") to eliminate PSF-fit/orientation artifacts, UGC 9396 remained completely quiescent across 10 consecutive years (2010-2019.5; W1 = 11.19, W2 = 11.05 mag, W1-W2 = +0.14 mag in r = 8.25"). Beginning in 2020, the nuclear 4.6 um flux rose monotonically through the end of the NEOWISE-R mission (MJD_max = 60490.5, 2024 June 29):
  - 2020 (neo7 - neo6):   dW1 = -0.051 mag, dW2(5.5") = -0.214 mag, d(W1-W2) = +0.163 (1.22x baseline)
  - 2021 (neo8 - neo7):   dW1 = -0.159 mag, dW2(5.5") = -0.481 mag, d(W1-W2) = +0.322 (1.56x baseline)
  - 2022 (neo9 - neo8):   dW1 = -0.262 mag, dW2(5.5") = -0.694 mag, d(W1-W2) = +0.432 (1.89x baseline)
  - 2023-24 (neo11-neo9): dW1 = -0.273 mag, dW2(5.5") = -0.759 mag (-0.651 mag in 8.25"), d(W1-W2) = +0.487 (2.01x baseline)

2. ASTROMETRY, CONTROLS, AND OPTICAL SILENCE:
In the 4.6 um unWISE (neo11 - neo6) pixel difference image, the excess forms an isolated +532-sigma nuclear monopole (dipole ratio = 0.01) centered 0.27" from the W1 host galaxy nucleus and 0.2" from the nuclear radio source FIRST J143545.7+244332 (14.3 mJy). Three bright field control stars 1.9'-2.6' away on the exact same pixel coadd remained flat (dW2 = +0.016 to +0.037 mag). ALeRCE/ZTF reveals zero nuclear optical alerts within 6" throughout 2018-2026 (the known Type Ia supernova SN 2020mvp / ZTF20abfyriw is located 11.01" off-nuclear in the outer spiral disk and is unrelated).

3. ENERGETICS AND URGENT FOLLOW-UP REQUEST:
Calibrated unWISE Vega photometry (r = 8.25") yields a 2020-2024 average excess of dF_W1 = +1.70 mJy, dF_W2 = +3.86 mJy (Delta(nu*L_nu)_W2 = 7.0e42 erg/s averaged over 5 yr, reaching ~1.05e43 erg/s in 2023-24), with a hot-dust blackbody temperature T_dust ~ 630 K and a conservative 4.5-year integrated MIR energy E_MIR > 1.3e51 erg (bolometric dust energy ~3e51 erg), exceeding any supernova radiated energy budget. Because the 4.6 um flux was still monotonically rising when NEOWISE-R deorbited in mid-2024, this dust-obscured tidal disruption event (WTP-class obscured TDE) or extreme nuclear accretion ignition is likely near peak luminosity now. Immediate radio (VLA/VLBA comparison against FIRST 14.3 mJy), near-/mid-IR imaging and spectroscopy (Keck/Gemini/JWST), and X-ray (Swift-XRT/Chandra) follow-up are strongly encouraged.
"""


TEX_CONTENT = r"""\documentclass[modern]{aastex631}

\shorttitle{Pixel-Level unWISE 2020--2024 Nuclear Outbursts}
\shortauthors{Charriez}

\begin{document}

\title{An Ongoing Optically Silent Mid-Infrared Nuclear Super-Outburst in the Local LIRG UGC~9396 and Three Additional 2020--2024 Nuclear Dust Echoes from a Direct Pixel-Level unWISE Survey}

\author{Raphael Charriez}
\affiliation{Independent Researcher}

\begin{abstract}
Mid-infrared (MIR) surveys uncover dust-obscured tidal disruption events and nuclear turn-ons missed optically, yet published NEOWISE-R searches predate the final 2022--2024 release. We scanned 1,282 local ($D=35$--$200$\,Mpc) HECATE and RBGS galaxies, blindly recovering five known MIR transients (WTP~14adbjsh, AT~2019dsg, SDSS~J1657+2345, IRAS~F01004$-$2237, Mrk~590). Direct pixel-level unWISE (\texttt{neo11}--\texttt{neo6}) checks exposed a final-epoch (\texttt{2024.46}) PSF-fit artifact on resolved galaxies (e.g., NGC~34, flat in circular apertures, dipole $7.14$). Enforcing fixed-aperture pixel brightening and monopole symmetry yields four unreported 2020--2024 eruptions: an ongoing, optically silent super-outburst in LIRG UGC~9396 ($D=153$\,Mpc; $-0.76$\,mag, $+532\sigma$, $0\farcs27$ nuclear, $L_{W2}\approx10^{43}$\,erg\,s$^{-1}$, $E_{\rm MIR}>1.3\times10^{51}$\,erg); optically silent dust echoes in MCG~$-$02-51-004 ($+56\sigma$) and IC~3213 ($+252\sigma$); and a Seyfert-2 turn-on in NGC~513 ($+413\sigma$).
\end{abstract}

\keywords{Tidal disruption (1696) --- Active galactic nuclei (16) --- Luminous infrared galaxies (946) --- Infrared astronomy (786)}

\section{Introduction and Pixel-Level Artifact Rejection}
Dust-obscured tidal disruption events (TDEs) and changing-look active galactic nuclei (CL-AGNs) in gas-rich local galaxies are heavily missed by optical surveys, but reprocess nuclear ultraviolet/X-ray radiation into luminous, multi-year $3$--$5\,\mu$m dust echoes \citep{Jiang2021,Masterson2024}. Existing systematic searches \citep[e.g., MIRONG through 2018 and WTP through 2021;][]{Jiang2021,Masterson2024} do not cover the final 2022--2024 NEOWISE-R release \citep{Mainzer2014} prior to spacecraft deorbit in August 2024.

We constructed a two-stage local galaxy survey ($D=35$--$200$\,Mpc, $|b|\ge20^{\circ}$) drawing 1,282 unique luminous infrared galaxies (LIRGs) and massive quiescent galaxies from HECATE \citep{Kovlakas2021} and the IRAS Revised Bright Galaxy Sample \citep{Sanders2003}. Stage~1 scanned 424 galaxies in NEOWISE-R single-exposure photometry, blindly recovering all four injected positive controls (WTP~14adbjsh, AT~2019dsg, SDSS~J1657+2345, IRAS~F01004$-$2237) plus the known CL-AGN Mrk~590 (NGC~863). Crucially, pixel-level cross-checks in Aaron Meisner's full-depth unWISE coadds \citep[\texttt{neo11}, reaching $\mathrm{MJD}_{\max}=60480.7$, vs.\ \texttt{neo6}/\texttt{neo9};][]{Meisner2019} revealed a severe final-epoch (\texttt{2024.46}) \texttt{w2mpro} PSF-fit artifact on bright resolved galaxies: NGC~34 (Mrk~938) exhibited an apparent $-0.37$\,mag catalog jump in June~2024 despite flat circular-aperture flux ($\Delta W2=+0.01$\,mag in $r=5\farcs5$--$11\arcsec$) and a pure dipole residual (ratio $7.14$) in both masked (\texttt{-m}) and unmasked (\texttt{-u}) \texttt{neo11} images.

To immunize our expansion against catalog PSF artifacts, Stage~2 scanned 858 additional full-sky HECATE LIRGs ($\log L_{\rm TIR}\ge44.25$\,erg\,s$^{-1}$) and ultra-massive quiescent galaxies ($\log M_*\ge11.10$, $W1-W2<0.30$) directly in coverage-weighted pixel difference images $I_{2020\text{--}24}=(N_{11}I_{11}-N_6I_6)/(N_{11}-N_6)$ across $r=5\farcs5$ and $8\farcs25$ fixed circular apertures. Requiring $\Delta W2(5\farcs5)\le-0.11$\,mag, $\Delta W2(8\farcs25)\le-0.075$\,mag, $\Delta(W1-W2)\ge+0.03$\,mag, difference peak ${\rm SNR}\ge20\sigma$, and clean monopole morphology (negative-to-positive lobe ratio $<0.35$) rejected NGC~34 cleanly while recovering our genuine 2020--2024 eruptions with zero false positives (Table~\ref{tab:dh8}, Figure~\ref{fig:dh8}).

\section{Four Unreported 2020--2024 Nuclear Mid-Infrared Eruptions}

\textbf{UGC~9396 (PGC~52171; Ongoing Optically Silent Super-Outburst):} A massive local LIRG ($z=0.03604$, $D=153.0$\,Mpc, $\log M_*=11.40$, $\log L_{\rm TIR}=44.72$\,erg\,s$^{-1}$) hosting the nuclear radio source FIRST~J143545.7+244332 ($14.3$\,mJy). Annual unWISE difference imaging (\texttt{allwise}, \texttt{neo1}--\texttt{neo9}, \texttt{neo11}) demonstrates 10\,years of flat quiescence from 2010 to 2019.5 ($W1=11.19$, $W2=11.05$, $W1-W2=+0.14$ in $r=8\farcs25$). Beginning in 2020, UGC~9396 rose monotonically every single year through the end of NEOWISE-R ($\mathrm{MJD}_{\max}=60490.5$, 2024~June~29): $\Delta W2(5\farcs5)=-0.214$\,mag (2020), $-0.481$\,mag (2021), $-0.694$\,mag (2022), and $-0.759$\,mag ($-0.651$\,mag in $8\farcs25$, $2.01\times$ baseline flux, $\Delta[W1-W2]=+0.487$\,mag) in 2023--2024. The $4.6\,\mu$m difference image shows a $+532\sigma$ monopole (dipole ratio $0.01$) centered $0\farcs27$ from the $W1$ nucleus, while three bright control stars $1\farcm9$--$2\farcm6$ away on the exact same coadd remained flat ($\Delta W2=+0.016$ to $+0.037$\,mag). ZTF \citep{Masci2019} detects zero nuclear alerts within $6\arcsec$ (the known Type~Ia SN~2020mvp / ZTF20abfyriw lies $11\farcs01$ off-nuclear in the outer disk). Calibrated $r=8\farcs25$ photometry yields a 2020--2024 average excess $\Delta F_{W1}=+1.70$\,mJy, $\Delta F_{W2}=+3.86$\,mJy ($\Delta[\nu L_\nu]_{W2}=7.0\times10^{42}$\,erg\,s$^{-1}$, reaching $\sim1.05\times10^{43}$\,erg\,s$^{-1}$ in 2023--2024), $T_{\rm dust}\approx630$\,K, and a conservative 4.5-year MIR radiated energy $E_{\rm MIR}>1.3\times10^{51}$\,erg (bolometric dust energy $\sim3\times10^{51}$\,erg), far exceeding any supernova energy budget. Because UGC~9396 was still rising in mid-2024, urgent radio, NIR, and X-ray follow-up is strongly warranted.

\textbf{MCG~$-$02-51-004 (PGC~64373; Optically Silent Dust Echo in a Quiescent Spiral):} An edge-on non-AGN spiral ($D=93.1$\,Mpc) with nine years of purely stellar MIR color ($W1-W2=-0.05$ to $+0.03$ across 2010--2018; nearby star RMS $0.016$\,mag). Starting in late 2019, it brightened smoothly to a 2022.76 peak ($\Delta W2=-0.36$\,mag, $>18\sigma$, $W1-W2=+0.234$, $T_{\rm dust}\approx590$\,K, $\Delta[\nu L_\nu]_{W2}=1.22\times10^{42}$\,erg\,s$^{-1}$) before decaying cleanly back to its 2014 baseline in 2024.31 ($W2=11.322$, $W1-W2=+0.023$). Direct unWISE differencing confirms a $+56\sigma$ monopole (dipole $0.01$) $0\farcs13$ from the nucleus, with zero multi-detection ZTF or X-ray counterparts.

\textbf{IC~3213 (PGC~40042) and NGC~513:} IC~3213 ($z=0.03396$, $D=145.7$\,Mpc) is an E/S0 lenticular exhibiting a $+252\sigma$ nuclear monopole ($0\farcs16$ offset, dipole $0.02$, $\Delta W2=-0.25$\,mag, $T_{\rm dust}\approx814$\,K, $L_{W2}\approx8.0\times10^{42}$\,erg\,s$^{-1}$) across 2019--2024 with zero positive ZTF alerts, coincident with 1eRASS~J122207.4+235207 ($L_X=5.5\times10^{41}$\,erg\,s$^{-1}$) and 2SXPS~187232. By contrast, the Seyfert~2 galaxy NGC~513 ($D=81.3$\,Mpc) remained flat through 2019.56 before undergoing a synchronized optical (ZTF19abytkwz, 30 positive-flux nuclear alerts starting 2019.79) and MIR ($\Delta W2=-0.61$\,mag, $+413\sigma$ monopole, $0\farcs32$ offset, $T_{\rm dust}\approx1135$\,K) turn-on sustained through 2024. Two additional synchronized optical/MIR Seyfert turn-ons (NGC~5674, $+302\sigma$ with ZTF18acuftob; SBS~1428+529, $+80\sigma$ with ZTF20aamzwvf) were also recovered in the same pixel survey.

\begin{deluxetable*}{lccccccc}
\tablecaption{Pixel-Verified 2020--2024 Nuclear Mid-Infrared Eruptions from unWISE (\texttt{neo11}--\texttt{neo6})\label{tab:dh8}}
\tablehead{
\colhead{Galaxy} & \colhead{$D$ (Mpc)} & \colhead{Type} & \colhead{Peak $\Delta W2$} & \colhead{unWISE SNR / Dip} & \colhead{Offset} & \colhead{$T_{\rm dust}$ / $L_{W2}$} & \colhead{ZTF Optical}
}
\startdata
UGC~9396 & 153.0 & LIRG & $-0.76$\,mag (2023--24) & $+532\sigma$ / 0.01 & $0\farcs27$ & $630$\,K / $1.0\times10^{43}$ & Silent (0 nuc.) \\
MCG~$-$02-51-004 & 93.1 & Quiet Sb & $-0.36$\,mag (2022.8) & $+56\sigma$ / 0.01 & $0\farcs13$ & $590$\,K / $1.2\times10^{42}$ & Silent (0 mult.) \\
IC~3213 & 145.7 & E/S0 & $-0.25$\,mag (2020--24) & $+252\sigma$ / 0.02 & $0\farcs16$ & $814$\,K / $8.0\times10^{42}$ & Silent (0 pos.) \\
NGC~513 & 81.3 & Sy2 & $-0.61$\,mag (2021.6) & $+413\sigma$ / 0.00 & $0\farcs32$ & $1135$\,K / $6.0\times10^{42}$ & ZTF19abytkwz (30+) \\
\enddata
\tablecomments{Offsets measure the $4.6\,\mu$m difference-image excess centroid relative to the $W1$ host nucleus. Peak $\Delta W2$ values are in $r=5\farcs5$ fixed circular apertures (UGC~9396, IC~3213) or NEOWISE-R seasonal medians confirmed in unWISE circular apertures (MCG~$-$02-51-004, NGC~513). Luminosities $L_{W2}=\Delta(\nu L_\nu)_{4.6\mu{\rm m}}$ are in erg\,s$^{-1}$.}
\end{deluxetable*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig1_dh8_unwise_eruptions.png}
\caption{14-year mid-IR light curves and direct $4.6\,\mu$m unWISE (\texttt{neo11}--\texttt{neo6}) pixel-difference monopole stamps (with Legacy~DR10 $45\arcsec$ optical insets): (A)~UGC~9396's ongoing, optically silent 2020--2024 super-outburst ($+532\sigma$); (B)~MCG~$-$02-51-004's 2019--2023 optically silent dust echo ($+56\sigma$); and (C)~NGC~513's synchronized optical/MIR turn-on ($+413\sigma$) alongside optically silent IC~3213 ($+252\sigma$). \label{fig:dh8}}
\end{figure*}

\acknowledgments
This work uses public data from NEOWISE-R, AllWISE, unWISE (NERSC/\texttt{unwise.me}), HECATE, ZTF/ALeRCE, Legacy Surveys DR10, and eROSITA-DE (eRASS1). Reproducible code and pixel-verified tables are archived at \url{https://github.com/raphaelcharriez/unwise-obscured-eruptions-dh8}.

\begin{thebibliography}{}
\bibitem[Jiang et al.(2021)]{Jiang2021} Jiang, N., Wang, T., Dou, L., et al.\ 2021, \apjs, 252, 32
\bibitem[Kovlakas et al.(2021)]{Kovlakas2021} Kovlakas, K., Zezas, A., Andrews, J.~J., et al.\ 2021, \mnras, 506, 1896
\bibitem[Mainzer et al.(2014)]{Mainzer2014} Mainzer, A., Bauer, J., Cutri, R.~M., et al.\ 2014, \apj, 792, 30
\bibitem[Masci et al.(2019)]{Masci2019} Masci, F.~J., Laher, R.~R., Rusholme, B., et al.\ 2019, \pasp, 131, 018003
\bibitem[Masterson et al.(2024)]{Masterson2024} Masterson, M., De, K., Panagiotou, C., et al.\ 2024, \apj, 961, 211
\bibitem[Meisner et al.(2019)]{Meisner2019} Meisner, A.~M., Lang, D., Schlafly, E.~F., \& Schlegel, D.~J.\ 2019, \pasp, 131, 124504
\bibitem[Sanders et al.(2003)]{Sanders2003} Sanders, D.~B., Mazzarella, J.~M., Kim, D.-C., et al.\ 2003, \aj, 126, 1607
\end{thebibliography}

\end{document}
"""


def validate_tex(tex: str) -> None:
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    abs_txt = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", m_abs.group(1))
    abs_txt = re.sub(r"\\[a-zA-Z]+|[{}$~]", " ", abs_txt)
    abs_w = len(abs_txt.split())

    m_body = re.search(r"\\begin\{document\}(.*?)\\begin\{thebibliography\}", tex, re.S)
    body = re.sub(r"\\begin\{deluxetable\*?\}.*?\\end\{deluxetable\*?\}", " ", m_body.group(1), flags=re.S)
    body = re.sub(r"\\[a-zA-Z]+\[[^\]]*\]\{([^}]*)\}", r"\1", body)
    body = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", body)
    body = re.sub(r"\\[a-zA-Z]+|[{}$~%]", " ", body)
    tot_w = len(body.split())

    cites = set()
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            cites.add(k.strip())
    bibs = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", tex))
    missing, unused = cites - bibs, bibs - cites
    brace_bal = tex.count("{") - tex.count("}")

    print("RNAAS PAPER #7 VALIDATION:")
    print(f"  Abstract words : {abs_w} / 150  ({'OK' if abs_w <= 150 else 'TOO LONG'})")
    print(f"  Total words    : {tot_w} / 1500 ({'OK' if tot_w <= 1500 else 'TOO LONG'})")
    print(f"  Citations      : {len(cites)} cited / {len(bibs)} bibitems | missing={missing} | unused={unused}")
    print(f"  Brace balance  : {brace_bal} ({'OK' if brace_bal == 0 else 'MISMATCH'})")
    assert abs_w <= 150, f"Abstract too long: {abs_w}"
    assert tot_w <= 1500, f"Total too long: {tot_w}"
    assert not missing and not unused, f"Citation mismatch: missing={missing}, unused={unused}"
    assert brace_bal == 0, f"Brace mismatch: {brace_bal}"


def main() -> None:
    make_figure()
    (OUT_DIR / "ATEL_DRAFT_UGC9396.txt").write_text(ATEL_TEXT.strip() + "\n")
    print(f"Wrote {OUT_DIR / 'ATEL_DRAFT_UGC9396.txt'}")
    (SUB_DIR / "rnaas_paper7.tex").write_text(TEX_CONTENT)
    validate_tex(TEX_CONTENT)

    for cls_cand in [
        Path("data/xcube/paper6_dh7_chandra/rnaas_submission/aastex631.cls"),
        Path("data/xcube/paper5_dh6_xmmsl_erass1/rnaas_submission/aastex631.cls"),
    ]:
        if cls_cand.exists():
            shutil.copy2(cls_cand, SUB_DIR / "aastex631.cls")
            break

    zpath = OUT_DIR / "rnaas_paper7_overleaf_upload.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["rnaas_paper7.tex", "fig1_dh8_unwise_eruptions.png", "aastex631.cls"]:
            p = SUB_DIR / fn
            if p.exists():
                zf.write(p, arcname=fn)
    print(f"Built Overleaf zip: {zpath} ({zpath.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
