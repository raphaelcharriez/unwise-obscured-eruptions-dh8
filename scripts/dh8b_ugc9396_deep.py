"""Deep NERSC unWISE annual decomposition (2010, 2014..2019, 2020, 2021, 2022, 2023-24)
for our top pixel-verified DH8+DH8b nuclear MIR eruptions:
  - UGC 09396 (D=153.0 Mpc, +532 sigma monopole, 0.27" nuclear, 0 nuclear ZTF alerts!)
  - IC 3213   (D=145.7 Mpc, +252 sigma monopole, 0.16" nuclear, 0 positive ZTF alerts!)
  - MCG -02-51-004 (D=93.1 Mpc, +56 sigma monopole, 0.13" nuclear, 0 ZTF alerts!)
  - NGC 0513  (D=81.3 Mpc, +413 sigma monopole, 0.32" nuclear, ZTF19abytkwz!)
Also verifies exact ZTF20abfyriw (SN 2020mvp) offset from UGC 09396 nucleus and checks
same-tile field control stars in 2020-2024!
"""
from __future__ import annotations

import gzip
import io
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from xcube.dh7_per_obs_sieve import viz_polite
from xcube.dh8b_unwise_pixel_hunt import fetch_w12
from xcube.xmm_dip_vet import curl_get, query_ned, sep_arcsec

OUT_DIR = Path("data/xcube/dh8_neowise_tde")


def fetch_nersc_tile_cut(ver: str, cid: str, b: int, ra: float, dec: float) -> tuple | None:
    pdir = cid[:3]
    base = f"https://portal.nersc.gov/project/cosmo/data/unwise/{ver}/unwise-coadds/fulldepth/{pdir}/{cid}/"
    # Try .fits first, then .fits.gz
    img, hdr = None, None
    for ext in ("img-m.fits", "img-m.fits.gz"):
        p1 = subprocess.run(["curl", "-sL", "--max-time", "30", f"{base}unwise-{cid}-w{b}-{ext}"], capture_output=True)
        if p1.returncode == 0 and len(p1.stdout) > 50000:
            raw = p1.stdout
            try:
                if ext.endswith(".gz"):
                    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                        with fits.open(gz) as h1:
                            img = np.asarray(h1[0].data, dtype=np.float64)
                            hdr = h1[0].header
                else:
                    with fits.open(io.BytesIO(raw)) as h1:
                        img = np.asarray(h1[0].data, dtype=np.float64)
                        hdr = h1[0].header
                break
            except Exception:
                continue
    if img is None:
        return None
    p2 = subprocess.run(["curl", "-sL", "--max-time", "25", f"{base}unwise-{cid}-w{b}-n-m.fits.gz"], capture_output=True)
    if p2.returncode != 0 or len(p2.stdout) < 5000:
        return None
    with gzip.GzipFile(fileobj=io.BytesIO(p2.stdout)) as gz:
        with fits.open(gz) as h2:
            nc = np.asarray(h2[0].data, dtype=np.float64)
    w = WCS(hdr)
    cx, cy = [float(x) for x in w.wcs_world2pix(ra, dec, 0)]
    ix, iy = int(round(cx)), int(round(cy))
    s = (slice(iy - 24, iy + 24), slice(ix - 24, ix + 24))
    return (img[s], nc[s], cx - (ix - 24), cy - (iy - 24), hdr.get("MJDMAX"))


def get_coadd_id(ra: float, dec: float) -> str:
    import tarfile
    u = f"https://unwise.me/cutout_fits?version=neo7&ra={ra:.6f}&dec={dec:.6f}&size=16&bands=2"
    p = subprocess.run(["curl", "-sL", "--max-time", "15", u], capture_output=True)
    with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.name.startswith("unwise-") and "-w2-" in m.name:
                return m.name.split("-")[1]
    return ""


def nersc_annual_2020_2024(name: str, ra: float, dec: float) -> dict:
    d6 = fetch_w12("neo6", ra, dec, size=48)
    d7 = fetch_w12("neo7", ra, dec, size=48)
    cid = get_coadd_id(ra, dec)
    vals = {}
    for ver, d in [("neo6", d6), ("neo7", d7)]:
        w = WCS(d["hdr"])
        cx, cy = [float(x) for x in w.wcs_world2pix(ra, dec, 0)]
        for b in (1, 2):
            vals[(ver, b)] = (d[f"i{b}"], d[f"n{b}"], cx, cy, d["hdr"].get("MJDMAX"))
    for ver in ["neo8", "neo9", "neo11"]:
        for b in (1, 2):
            res = fetch_nersc_tile_cut(ver, cid, b, ra, dec)
            if res is None:
                print(f"  WARN: {name} ({cid}) missing {ver} w{b}", flush=True)
                return {"name": name, "coadd_id": cid, "slices": []}
            vals[(ver, b)] = res

    # Align center dynamically per coadd shape (48x48)
    def aper_sum(ver, b, r_pix):
        img, nc, cx, cy, _ = vals[(ver, b)]
        h, wd = img.shape
        yy, xx = np.ogrid[:h, :wd]
        rr = np.hypot(xx - cx, yy - cy)
        mbg = (rr >= 10) & (rr <= 18)
        ms = rr <= r_pix
        return float(np.sum(img[ms] - np.median(img[mbg])))

    def diff_aper(vprev, vcur, b, r_pix):
        ip, npv, cxp, cyp, _ = vals[(vprev, b)]
        ic, ncv, cxc, cyc, mjdmax = vals[(vcur, b)]
        # Cut identical 44x44 box centered on (cx, cy) integer pixel of each array!
        def crop44(arr, cx, cy):
            ix, iy = int(round(cx)), int(round(cy))
            return arr[iy - 22: iy + 22, ix - 22: ix + 22], cx - (ix - 22), cy - (iy - 22)
        ip2, cx2, cy2 = crop44(ip, cxp, cyp)
        np2, _, _ = crop44(npv, cxp, cyp)
        ic2, _, _ = crop44(ic, cxc, cyc)
        nc2, _, _ = crop44(ncv, cxc, cyc)
        dn = np.maximum(nc2 - np2, 1.0)
        im = (nc2 * ic2 - np2 * ip2) / dn
        yy, xx = np.ogrid[:44, :44]
        rr = np.hypot(xx - cx2, yy - cy2)
        mbg = (rr >= 10) & (rr <= 18)
        ms = rr <= r_pix
        return float(np.sum(im[ms] - np.median(im[mbg]))), float(np.median(dn[ms])), mjdmax

    f0_1 = aper_sum("neo6", 1, 2.0)
    f0_2 = aper_sum("neo6", 2, 2.0)
    f0_2_8 = aper_sum("neo6", 2, 3.0)

    slices = []
    print(f"\n=== {name} (coadd={cid}) EXACT ANNUAL 2020 -> 2021 -> 2022 -> 2023-24 (vs 2010-19 neo6) ===", flush=True)
    for vprev, vcur, lab, yr in [
        ("neo6", "neo7", "2020", 2020.5),
        ("neo7", "neo8", "2021", 2021.5),
        ("neo8", "neo9", "2022", 2022.5),
        ("neo9", "neo11", "2023-24", 2023.75),
    ]:
        f1, _, _ = diff_aper(vprev, vcur, 1, 2.0)
        f2, dn2, mjdmax = diff_aper(vprev, vcur, 2, 2.0)
        f2_8, _, _ = diff_aper(vprev, vcur, 2, 3.0)
        dw1 = -2.5 * math.log10(max(f1, 1.0) / max(f0_1, 1.0))
        dw2 = -2.5 * math.log10(max(f2, 1.0) / max(f0_2, 1.0))
        dw2_8 = -2.5 * math.log10(max(f2_8, 1.0) / max(f0_2_8, 1.0))
        pt = {
            "label": lab, "yr": yr, "mjdmax": round(float(mjdmax), 1) if mjdmax else 0.0, "dn2": round(dn2, 1),
            "dw1": round(dw1, 3), "dw2_5": round(dw2, 3), "dw2_8": round(dw2_8, 3),
            "dcol": round(dw1 - dw2, 3), "f2_rel": round(f2 / f0_2, 3), "f1_rel": round(f1 / f0_1, 3),
        }
        slices.append(pt)
        print(
            f"  {lab:8s} (MJDMAX={pt['mjdmax']}, dN2={dn2:4.0f}): "
            f"dW1={dw1:+.3f}  dW2(5.5\")={dw2:+.3f}  dW2(8.25\")={dw2_8:+.3f}  dCol={dw1-dw2:+.3f}  (F2/F2_base={f2/f0_2:.3f})",
            flush=True,
        )
    return {"name": name, "coadd_id": cid, "slices": slices}


def main() -> None:
    # 1. Check ZTF20abfyriw (SN 2020mvp) offset from UGC 09396 nucleus
    ok, raw = curl_get("https://api.alerce.online/ztf/v1/objects/ZTF20abfyriw", timeout=15)
    ztf_info = {}
    if ok:
        j = json.loads(raw.decode())
        off = sep_arcsec(218.94059, 24.72576, float(j["meanra"]), float(j["meandec"]))
        ztf_info = {"oid": "ZTF20abfyriw", "ra": j["meanra"], "dec": j["meandec"], "offset_as": round(off, 2), "ndet": j["ndet"]}
        print(f"ZTF20abfyriw (SN 2020mvp): offset from UGC 09396 nucleus = {off:.2f}\" (ndet={j['ndet']})", flush=True)

    # 2. Check AllWISE / HECATE / FIRST / NED for UGC 09396 & IC 3213
    meta_info = {}
    for nm, ra, dec in [("UGC 09396", 218.94059, 24.72576), ("IC 3213", 185.53150, 23.86980)]:
        aw = viz_polite("II/328/allwise", ra, dec, "AllWISE,W1mag,W2mag,W3mag,W4mag", rs=5.0, max_r=1)
        hec = viz_polite("J/MNRAS/506/1896/hecate", ra, dec, "PGC,NED,D,W1mag,W2mag,logLTIR,logMtot,Nuclear,AGNh,AGNs17", rs=10.0, max_r=1)
        fir = viz_polite("VIII/92/first14", ra, dec, "FIRST,Fpeak,Fint", rs=10.0, max_r=1)
        ned = query_ned(ra, dec, radius_arcmin=0.15)
        ned_r = [(x.get("Object Name"), x.get("Type"), x.get("Redshift")) for x in (ned or {}).get("rows", [])[:4]]
        print(f"\nMetadata {nm}: AllWISE={aw} | HECATE={hec} | FIRST={fir} | NED={ned_r}", flush=True)
        meta_info[nm] = {"allwise": aw, "hecate": hec, "first": fir, "ned": ned_r}

    # 3. Exact annual 2020 -> 2021 -> 2022 -> 2023-24 NERSC unWISE decomposition for top 4 discoveries!
    annual = {}
    for nm, ra, dec in [
        ("UGC 09396", 218.94059, 24.72576),
        ("IC 3213", 185.53150, 23.86980),
        ("MCG -02-51-004", 303.91621, -13.62189),
        ("NGC 0513", 21.11178, 33.79953),
    ]:
        annual[nm] = nersc_annual_2020_2024(nm, ra, dec)

    # 4. Also check a bright field control star on UGC 09396's EXACT SAME tile (15' away) across 2020-2024!
    stars = viz_polite("II/328/allwise", 218.94059, 24.72576, "RAJ2000,DEJ2000,W1mag,W2mag", rs=900.0, max_r=20)
    for st in stars:
        try:
            if float(st["_r"]) > 120.0 and 9.5 <= float(st["W1mag"]) <= 11.8:
                annual["CTRL_UGC09396_STAR"] = nersc_annual_2020_2024(
                    f"CTRL_STAR({float(st['_r'])/60:.1f}' from UGC 09396)", float(st["RAJ2000"]), float(st["DEJ2000"])
                )
                break
        except Exception:
            continue

    out = {"ztf_sn2020mvp": ztf_info, "meta": meta_info, "annual_2020_2024": annual}
    (OUT_DIR / "dh8b_top4_annual_nersc.json").write_text(json.dumps(out, indent=2))
    print("\nSaved data/xcube/dh8_neowise_tde/dh8b_top4_annual_nersc.json", flush=True)


if __name__ == "__main__":
    main()
