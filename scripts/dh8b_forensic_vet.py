"""DH8b Forensic Multi-Epoch Pixel-Level & Multi-Wavelength Audit:
For ALL 5 new DH8b pixel-level monopole survivors (UGC 09396, IC 3213, CGCG 425-034,
NGC 5674, SBS 1428+529) + our 2 pixel-verified DH8 discoveries (MCG -02-51-004, NGC 0513):
  1. Reconstructs the COMPLETE 14-year (2010-2024) FIXED-CIRCULAR-APERTURE (r=5.5" & 8.25")
     W1 & W2 light curve by differencing successive unWISE coadds:
       allwise(2010), neo1-allwise(2014), neo2-neo1(2015), neo3-neo2(2016), neo4-neo3(2017),
       neo5-neo4(2018), neo6-neo5(2019), neo7-neo6(2020), neo11-neo7(2021-2024)!
  2. Measures the EXACT sub-arcsecond WCS centroid of the 4.6 um difference peak relative
     to the galaxy optical/W1 nucleus (instantly separates NUCLEAR TDE/CL-AGN from off-nuclear SNe!).
  3. Queries ALeRCE ZTF (5" nuclear + 30" wide + full detections), SIMBAD, SDSS16,
     5XMM-DR15, eRASS1, 2SXPS, and downloads 45" Legacy DR10 cutouts!
  4. Computes exact host-subtracted peak dust temperature T_BB (K) and Delta(nu*L_nu) (erg/s)!
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

from xcube.dh6_fast_vet_and_t6b import simbad_quick
from xcube.dh7_per_obs_sieve import viz_polite
from xcube.dh7_top4_mir_ztf import alerce_dets
from xcube.dh8_forensic_vet import alerce_cone
from xcube.dh8b_unwise_pixel_hunt import fetch_w12
from xcube.xmm_dip_vet import sep_arcsec

OUT_DIR = Path("data/xcube/dh8_neowise_tde")
CUT_DIR = OUT_DIR / "cutouts"
CUT_DIR.mkdir(parents=True, exist_ok=True)

VERSIONS = [
    ("allwise", 2010.5),
    ("neo1", 2014.5),
    ("neo2", 2015.5),
    ("neo3", 2016.5),
    ("neo4", 2017.5),
    ("neo5", 2018.5),
    ("neo6", 2019.5),
    ("neo7", 2020.5),
    ("neo11", 2022.5),  # spans 2021.0 - 2024.5!
]

# unWISE Vega zero point: 22.5 mag = 1 nanomaggy in unWISE Vega units!
# Specifically, mag_Vega = 22.5 - 2.5*log10(flux_nmgy) (W1: ZP=22.5, W2: ZP=22.5 in unWISE Vega!)
# For exact differential flux ratios & calibrated magnitudes we anchor allwise to HECATE AllWISE W1/W2!


def fit_dust_temp(df1_jy: float, df2_jy: float) -> float:
    if df1_jy <= 0 or df2_jy <= 0:
        return 0.0
    c_cm = 2.99792458e10
    nu1, nu2 = c_cm / 3.368e-4, c_cm / 4.618e-4
    h_k = 6.62607e-27 / 1.38065e-16
    best_t, best_err = 800.0, 1e9
    for T in np.linspace(300.0, 2500.0, 2201):
        b1 = (nu1 ** 3) / (math.exp(min(h_k * nu1 / T, 500.0)) - 1.0)
        b2 = (nu2 ** 3) / (math.exp(min(h_k * nu2 / T, 500.0)) - 1.0)
        err = abs((b1 / b2) - (df1_jy / df2_jy))
        if err < best_err:
            best_err = err
            best_t = float(T)
    return round(best_t, 0)


def vet_one(g: dict) -> dict:
    nm, ra, dec, dist = g["name"], float(g["ra"]), float(g["dec"]), float(g["dist_mpc"])
    print(f"\n==================== FORENSIC AUDIT: {nm} ({ra:.5f}, {dec:+.5f}, D={dist:.1f} Mpc) ====================", flush=True)

    # 1. Pull all 9 cumulative unWISE coadds & difference into annual bins!
    coadds = {}
    for ver, _ in VERSIONS:
        c = fetch_w12(ver, ra, dec, size=48)
        if c:
            coadds[ver] = c

    lc = []
    centroid_off_as = None
    diff_peak_ra_dec = None

    if "allwise" in coadds and "neo11" in coadds:
        hdr = coadds["neo11"]["hdr"]
        w = WCS(hdr)
        cx, cy = [float(x) for x in w.wcs_world2pix(ra, dec, 0)]
        h, wd = coadds["neo11"]["i2"].shape
        yy, xx = np.ogrid[:h, :wd]
        rr = np.hypot(xx - cx, yy - cy)
        m5 = rr <= 2.0
        m8 = rr <= 3.0
        mbg = (rr >= 10.0) & (rr <= 18.0)

        # Anchor baseline flux to allwise (or neo6 if needed)
        aw = coadds["allwise"]
        f0_w1 = float(np.sum(aw["i1"][m5] - np.median(aw["i1"][mbg])))
        f0_w2 = float(np.sum(aw["i2"][m5] - np.median(aw["i2"][mbg])))

        # Measure centroid of 2020-2024 W2 excess (neo11 - neo6) relative to W1 galaxy nucleus!
        if "neo6" in coadds:
            c6, c11 = coadds["neo6"], coadds["neo11"]
            dn2 = np.maximum(c11["n2"] - c6["n2"], 1.0)
            i_new2 = (c11["n2"] * c11["i2"] - c6["n2"] * c6["i2"]) / dn2
            diff2 = i_new2 - c6["i2"]
            bmed = float(np.median(diff2[mbg]))
            # Flux-weighted centroid of positive excess inside r <= 4 pix (11")
            m_cent = (rr <= 4.0) & ((diff2 - bmed) > 0)
            wts = (diff2 - bmed)[m_cent]
            if np.sum(wts) > 0:
                px = float(np.sum(xx.repeat(h, axis=0)[m_cent] * wts) / np.sum(wts)) if False else None
                # Clean meshgrid centroid
                gx, gy = np.meshgrid(np.arange(wd), np.arange(h))
                ex_x = float(np.sum(gx[m_cent] * wts) / np.sum(wts))
                ex_y = float(np.sum(gy[m_cent] * wts) / np.sum(wts))
                # Compare to W1 host centroid in neo6!
                b1 = float(np.median(c6["i1"][mbg]))
                m_h = (rr <= 4.0) & ((c6["i1"] - b1) > 0)
                wh = (c6["i1"] - b1)[m_h]
                hx = float(np.sum(gx[m_h] * wh) / np.sum(wh))
                hy = float(np.sum(gy[m_h] * wh) / np.sum(wh))
                centroid_off_as = round(math.hypot(ex_x - hx, ex_y - hy) * 2.75, 2)
                pra, pdec = w.wcs_pix2world(ex_x, ex_y, 0)
                diff_peak_ra_dec = (round(float(pra), 6), round(float(pdec), 6))
                print(f"  4.6 um Excess Centroid vs W1 Galaxy Nucleus: offset = {centroid_off_as:.2f}\" (peak at {diff_peak_ra_dec})", flush=True)

        # Annual slice reconstruction!
        prev_v = None
        for ver, yr in VERSIONS:
            if ver not in coadds:
                continue
            cur = coadds[ver]
            if prev_v is None:
                im1, im2 = cur["i1"], cur["i2"]
                label = "2010"
            else:
                pv = coadds[prev_v]
                dn1 = np.maximum(cur["n1"] - pv["n1"], 1.0)
                dn2 = np.maximum(cur["n2"] - pv["n2"], 1.0)
                if float(np.median(dn2[m5])) < 5.0:
                    continue
                im1 = (cur["n1"] * cur["i1"] - pv["n1"] * pv["i1"]) / dn1
                im2 = (cur["n2"] * cur["i2"] - pv["n2"] * pv["i2"]) / dn2
                label = f"{ver}-{prev_v}"
            f1 = float(np.sum(im1[m5] - np.median(im1[mbg])))
            f2 = float(np.sum(im2[m5] - np.median(im2[mbg])))
            f2_8 = float(np.sum(im2[m8] - np.median(im2[mbg])))
            dw1 = -2.5 * math.log10(max(f1, 1.0) / max(f0_w1, 1.0))
            dw2 = -2.5 * math.log10(max(f2, 1.0) / max(f0_w2, 1.0))
            lc.append({
                "ver": ver, "label": label, "yr": yr,
                "dw1_vs_2010": round(dw1, 3), "dw2_vs_2010": round(dw2, 3),
                "dcol_vs_2010": round(dw1 - dw2, 3),
                "f1_rel": round(f1 / max(f0_w1, 1.0), 3),
                "f2_rel": round(f2 / max(f0_w2, 1.0), 3),
            })
            prev_v = ver

        print("  14-yr Fixed-Aperture (5.5\") unWISE Light Curve (relative to 2010 AllWISE):", flush=True)
        for pt in lc:
            print(f"    {pt['yr']:6.1f} [{pt['label']:11s}]: dW1={pt['dw1_vs_2010']:+.3f}  dW2={pt['dw2_vs_2010']:+.3f}  d(W1-W2)={pt['dcol_vs_2010']:+.3f}  (F2/F2_2010={pt['f2_rel']:.3f})", flush=True)

    # Compute excess dust temperature & luminosity using HECATE AllWISE baseline W1/W2
    w1_0 = g.get("w1_2010")
    w2_0 = g.get("w2_2010")
    phys = {}
    if w1_0 and w2_0 and lc:
        pk = min(lc, key=lambda x: x["dw2_vs_2010"])
        f1_0 = 309.540 * 10 ** (-0.4 * float(w1_0))
        f2_0 = 171.787 * 10 ** (-0.4 * float(w2_0))
        df1 = max(f1_0 * (pk["f1_rel"] - 1.0), 0.0)
        df2 = max(f2_0 * (pk["f2_rel"] - 1.0), 0.0)
        d_cm = dist * 3.08567758e24
        c_cm = 2.99792458e10
        L2 = 4.0 * math.pi * (d_cm ** 2) * (c_cm / 4.618e-4) * (df2 * 1e-23)
        L1 = 4.0 * math.pi * (d_cm ** 2) * (c_cm / 3.368e-4) * (df1 * 1e-23)
        phys = {
            "pk_label": pk["label"], "pk_dw2": pk["dw2_vs_2010"], "pk_dcol": pk["dcol_vs_2010"],
            "df1_mJy": round(df1 * 1000.0, 2), "df2_mJy": round(df2 * 1000.0, 2),
            "L_W1_erg_s": float(f"{L1:.3e}"), "L_W2_erg_s": float(f"{L2:.3e}"),
            "T_dust_K": fit_dust_temp(df1, df2),
        }
        print(f"  Excess MIR Physics ({pk['label']}): {phys}", flush=True)

    # 2. Multi-wavelength checks: ZTF (ALeRCE), SIMBAD, SDSS, XMM, eRASS1, 2SXPS
    ztf5 = alerce_cone(ra, dec, rad_as=6.0)
    ztf30 = alerce_cone(ra, dec, rad_as=30.0)
    ztf_summary = []
    for zo in ztf5[:3]:
        dets = alerce_dets(zo["oid"])
        pos = sum(1 for d in dets if d["isdiffpos"] == 1)
        neg = sum(1 for d in dets if d["isdiffpos"] == -1)
        off = round(sep_arcsec(ra, dec, float(zo["meanra"]), float(zo["meandec"])), 2) if zo.get("meanra") else 99.0
        ztf_summary.append({
            "oid": zo["oid"], "ndet": len(dets), "pos": pos, "neg": neg, "off_as": off,
            "yr_span": f"{dets[0]['yr']}..{dets[-1]['yr']}" if dets else "",
            "min_diff_mag": min((d["magpsf"] for d in dets if d["magpsf"]), default=None),
        })
    sim = simbad_quick(ra, dec, rs_deg=0.005)
    sdss = viz_polite("V/154/sdss16", ra, dec, "objID,gmag,rmag,zsp", rs=5.0, max_r=1)
    xmm = viz_polite("IX/72/xmm5dr15", ra, dec, "4XMM,EP8Flux,Ndet,SC_VarFlag", rs=15.0, max_r=2)
    erass = viz_polite("J/A+A/682/A34/erass1-m", ra, dec, "IAUName,MLFlux1,DET_LIKE_0", rs=15.0, max_r=2)
    sxps = viz_polite("IX/58/2sxps", ra, dec, "2SXPS,Flux0,PeakFlux0,Var0", rs=15.0, max_r=2)

    print(f"  ZTF nuclear (6\"): {ztf_summary}", flush=True)
    ztf_wide_str = [f"{x['oid']}({x['ndet']})" for x in ztf30 if (x.get("ndet") or 0) >= 3]
    print(f"  ZTF wide (30\", ndet>=3): {ztf_wide_str}", flush=True)
    print(f"  SIMBAD={sim[:2]} | SDSS16={sdss}", flush=True)
    print(f"  XMM={xmm} | eRASS1={erass} | 2SXPS={sxps}", flush=True)

    # Download 45" Legacy DR10 cutout
    safe = nm.replace(" ", "_").replace("-", "m").replace("+", "p")
    cpath = CUT_DIR / f"{safe}_lsdr10_45as.jpg"
    url = f"https://www.legacysurvey.org/viewer/jpeg-cutout?ra={ra:.6f}&dec={dec:.6f}&size=180&layer=ls-dr10&pixscale=0.25"
    subprocess.run(["curl", "-sL", "--max-time", "20", "-o", str(cpath), url], check=False)

    return {
        "meta": g,
        "centroid_off_as": centroid_off_as,
        "diff_peak_ra_dec": diff_peak_ra_dec,
        "unwise_lc": lc,
        "physics": phys,
        "ztf_nuc": ztf_summary,
        "ztf30": ztf30,
        "simbad": sim,
        "sdss": sdss,
        "xmm": xmm,
        "erass1": erass,
        "sxps": sxps,
        "cutout": str(cpath) if cpath.exists() and cpath.stat().st_size > 1500 else "",
    }


def main() -> None:
    hits = json.loads((OUT_DIR / "dh8b_pixel_hits.json").read_text())
    new_hits = [h for h in hits if not h["track"].startswith("CTRL_")]
    # Also include MCG -02-51-004 and NGC 0513 for unified 14-yr unWISE pixel light curves!
    prev_dh8 = [
        {"name": "MCG -02-51-004", "ra": 303.91621, "dec": -13.62189, "dist_mpc": 93.1, "w1_2010": 11.23, "w2_2010": 11.22, "track": "DH8_QUIET"},
        {"name": "NGC 0513", "ra": 21.11178, "dec": 33.79953, "dist_mpc": 81.3, "w1_2010": 10.06, "w2_2010": 9.70, "track": "DH8_LIRG"},
    ]
    out = [vet_one(g) for g in (new_hits + prev_dh8)]
    (OUT_DIR / "dh8b_forensic_vet.json").write_text(json.dumps(out, indent=2))
    print("\nSaved data/xcube/dh8_neowise_tde/dh8b_forensic_vet.json", flush=True)


if __name__ == "__main__":
    main()
