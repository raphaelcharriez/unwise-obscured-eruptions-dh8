"""DH8 Independent Pixel-Level unWISE Coadd Difference Verification (Zero Dependency on IRSA!):
Uses Aaron Meisner's NERSC/unwise.me fulldepth unWISE coadds (neo11 [2010-2024.5] vs neo7 [2010-2020.5]
vs neo9 [2010-2022.5] vs allwise [2010]) with exact per-pixel coverage weights N(x,y) to reconstruct:
  I_recent = (N_11 * I_11 - N_prev * I_prev) / (N_11 - N_prev)
and perform FIXED CIRCULAR APERTURE photometry (r = 5.5", 8.25", 11.0") + visual difference imaging
on NGC 0034 (2024.46 eruption!), MCG -02-51-004 (2021-2023 dust echo!), and NGC 0513 (2020-2024 Sy2 turn-on!)
plus same-tile bright field stars!
"""
from __future__ import annotations

import gzip
import io
import json
import math
import subprocess
import tarfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

OUT_DIR = Path("data/xcube/dh8_neowise_tde")


def fetch_unwise_cutout(version: str, ra: float, dec: float, size: int = 80, band: int = 2) -> tuple[np.ndarray, np.ndarray, fits.Header] | None:
    """Fetch img-m and n-m FITS from unwise.me for version in (allwise, neo6, neo7, neo11)."""
    u = f"https://unwise.me/cutout_fits?version={version}&ra={ra:.6f}&dec={dec:.6f}&size={size}&bands={band}"
    p = subprocess.run(["curl", "-sL", "--max-time", "20", u], capture_output=True)
    if p.returncode != 0 or len(p.stdout) < 500:
        return None
    img, ncov, hdr = None, None, None
    with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:gz") as tf:
        for m in tf.getmembers():
            raw = tf.extractfile(m).read()
            if m.name.endswith(f"-w{band}-img-m.fits"):
                with fits.open(io.BytesIO(raw)) as h:
                    img = np.asarray(h[0].data, dtype=np.float64)
                    hdr = h[0].header
            elif m.name.endswith(f"-w{band}-n-m.fits.gz"):
                with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                    with fits.open(gz) as h:
                        ncov = np.asarray(h[0].data, dtype=np.float64)
    if img is None or ncov is None:
        return None
    return img, ncov, hdr


def aper_flux(img: np.ndarray, cx: float, cy: float, r_pix: float, r_bg1: float = 10.0, r_bg2: float = 16.0) -> float:
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    rr = np.hypot(xx - cx, yy - cy)
    m_src = rr <= r_pix
    m_bg = (rr >= r_bg1) & (rr <= r_bg2)
    bg = float(np.median(img[m_bg]))
    return float(np.sum(img[m_src] - bg))


def verify_target(name: str, ra: float, dec: float, prev_ver: str = "neo7") -> dict:
    print(f"\n================ PIXEL-LEVEL unWISE CHECK: {name} (neo11 vs {prev_ver}) ================", flush=True)
    c11 = fetch_unwise_cutout("neo11", ra, dec, size=90, band=2)
    cp = fetch_unwise_cutout(prev_ver, ra, dec, size=90, band=2)
    c11_1 = fetch_unwise_cutout("neo11", ra, dec, size=90, band=1)
    cp_1 = fetch_unwise_cutout(prev_ver, ra, dec, size=90, band=1)
    if not (c11 and cp and c11_1 and cp_1):
        print("  FAILED cutout fetch", flush=True)
        return {}

    img11, n11, hdr = c11
    imgp, npv, _ = cp
    img11_1, n11_1, _ = c11_1
    imgp_1, npv_1, _ = cp_1

    w = WCS(hdr)
    cx, cy = w.wcs_world2pix(ra, dec, 0)
    cx, cy = float(cx), float(cy)

    # Reconstruct pure NEW-epochs image: (N11*I11 - Np*Ip) / (N11 - Np)
    dn = np.maximum(n11 - npv, 1.0)
    img_new = (n11 * img11 - npv * imgp) / dn
    dn1 = np.maximum(n11_1 - npv_1, 1.0)
    img_new1 = (n11_1 * img11_1 - npv_1 * imgp_1) / dn1

    n_prev_med = float(np.median(npv[int(cy)-2:int(cy)+3, int(cx)-2:int(cx)+3]))
    n_11_med = float(np.median(n11[int(cy)-2:int(cy)+3, int(cx)-2:int(cx)+3]))
    print(f"  Center pix=({cx:.1f},{cy:.1f}) | W2 N_frames: {prev_ver}={n_prev_med:.0f} -> neo11={n_11_med:.0f} (delta={n_11_med - n_prev_med:.0f} new frames!)", flush=True)

    res = {"name": name, "prev_ver": prev_ver, "n_prev": n_prev_med, "n_11": n_11_med, "apertures": {}}
    # unWISE pixel scale = 2.75"/pix -> r = 2.0, 3.0, 4.0 pix = 5.5", 8.25", 11.0"
    for r_pix, r_as in [(2.0, "5.5\""), (3.0, "8.25\""), (4.0, "11.0\"")]:
        f_prev = aper_flux(imgp, cx, cy, r_pix)
        f_new = aper_flux(img_new, cx, cy, r_pix)
        f_prev1 = aper_flux(imgp_1, cx, cy, r_pix)
        f_new1 = aper_flux(img_new1, cx, cy, r_pix)
        dmag2 = -2.5 * math.log10(max(f_new, 1.0) / max(f_prev, 1.0))
        dmag1 = -2.5 * math.log10(max(f_new1, 1.0) / max(f_prev1, 1.0))
        # Also raw fulldepth difference neo11 vs prev
        f_11 = aper_flux(img11, cx, cy, r_pix)
        dmag_full = -2.5 * math.log10(max(f_11, 1.0) / max(f_prev, 1.0))
        print(
            f"    r={r_as:5s}: W2_new/W2_{prev_ver} = {f_new/f_prev:.4f} (dW2_new={dmag2:+.3f} mag) | "
            f"W1_new/W1_{prev_ver} = {f_new1/f_prev1:.4f} (dW1_new={dmag1:+.3f} mag) | d(W1-W2)={dmag1-dmag2:+.3f} | fulldepth dW2={dmag_full:+.4f}",
            flush=True,
        )
        res["apertures"][r_as] = {
            "ratio_w2": round(f_new / f_prev, 4),
            "dmag_w2_new": round(dmag2, 3),
            "dmag_w1_new": round(dmag1, 3),
            "dcol_new": round(dmag1 - dmag2, 3),
        }

    # Check pixel-level peak SNR in the DIFFERENCE image (img_new - imgp)
    diff = img_new - imgp
    # Measure RMS in background annulus 12..30 pix
    yy, xx = np.ogrid[: diff.shape[0], : diff.shape[1]]
    rr = np.hypot(xx - cx, yy - cy)
    bg_rms = float(1.4826 * np.median(np.abs(diff[(rr >= 12) & (rr <= 30)] - np.median(diff[(rr >= 12) & (rr <= 30)]))))
    pk_val = float(np.max(diff[rr <= 2.5]) - np.median(diff[(rr >= 12) & (rr <= 30)]))
    pk_snr = pk_val / max(bg_rms, 1e-6)
    print(f"  PIXEL DIFFERENCE (new - {prev_ver}) W2 nuclear peak = {pk_val:+.1f} (bg RMS={bg_rms:.1f} -> PEAK SNR = {pk_snr:+.1f} sigma!!)", flush=True)
    res["diff_peak_snr"] = round(pk_snr, 1)
    return res


def main() -> None:
    targets = [
        ("NGC_0034", 2.77750, -12.10750, "neo7"),
        ("MCG_m02_51_004", 303.91621, -13.62189, "neo6"),
        ("NGC_0513", 21.11178, 33.79953, "neo6"),
        ("CTRL_NGC0034_STAR", 2.57300, -12.04320, "neo7"),  # nearby field control!
    ]
    out = [verify_target(*t) for t in targets]
    (OUT_DIR / "dh8_unwise_pixel_verify.json").write_text(json.dumps(out, indent=2))
    print("\nSaved data/xcube/dh8_neowise_tde/dh8_unwise_pixel_verify.json", flush=True)


if __name__ == "__main__":
    main()
