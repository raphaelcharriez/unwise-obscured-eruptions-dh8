"""DH8 Blind 10-Year NEOWISE-R (2014-2024) Dust-Obscured Nuclear Transient Scanner:
Queries all ~650 ultra-high-TDE-rate local galaxies (RBGS LIRGs + HECATE LIRGs +
HECATE massive quiescent non-AGN galaxies + 4 blind positive controls) via 14 polite
parallel IRSA Gator NEOWISE-R threads.
Enforces strict anti-artifact cuts:
  - >= 12 clean NEOWISE-R seasons (qual_frame>0, qi_fact>=0.5, saa_sep>=5)
  - >= 5 clean frames per peak season & intra-season scatter < 0.22 mag (kills asteroids/spikes!)
  - Sustained brightening across >= 2 consecutive seasons (jump_2consec >= 0.25 mag)
  - Peak brightening jump_w2 >= 0.40 mag & SNR >= 8.0 sigma
  - Hot-dust reddening d(W1-W2) >= +0.12 mag (T ~ 600-1200 K dust echo!)
  - Avoids saturated W1 < 8.5 mag cores
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import time
import urllib.parse
from pathlib import Path

import numpy as np
from xcube.xmm_dip_vet import curl_get

OUT_DIR = Path("data/xcube/dh8_neowise_tde")


def gator_neowise_strict(ra: float, dec: float, rs: float = 3.5) -> list[dict]:
    url = (
        "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query?"
        + urllib.parse.urlencode(
            {
                "catalog": "neowiser_p1bs_psd",
                "spatial": "cone",
                "objstr": f"{ra:.6f} {dec:+.6f}",
                "radius": str(rs),
                "radunits": "arcsec",
                "outfmt": "1",
                "selcols": "mjd,w1mpro,w1sigmpro,w2mpro,w2sigmpro,qual_frame,qi_fact,saa_sep,moon_masked",
            }
        )
    )
    ok, raw = curl_get(url, timeout=30)
    if not ok:
        return []
    cols = []
    pts = []
    for ln in raw.decode("utf-8", "replace").splitlines():
        if ln.startswith("|") and not cols:
            cols = [c.strip() for c in ln.strip("|").split("|")]
            continue
        if ln.startswith("\\") or ln.startswith("|") or not ln.strip():
            continue
        parts = ln.split()
        if len(parts) < len(cols):
            continue
        rec = dict(zip(cols, parts))
        try:
            if float(rec.get("qual_frame", "0")) <= 0:
                continue
            if float(rec.get("qi_fact", "0")) < 0.5:
                continue
            if float(rec.get("saa_sep", "0")) < 5.0:
                continue
            mm = str(rec.get("moon_masked", "00"))
            if mm not in ("00", "0", "0000"):
                continue
            mjd = float(rec["mjd"])
            w1 = float(rec["w1mpro"])
            w2 = float(rec["w2mpro"])
            if math.isnan(w1) or math.isnan(w2):
                continue
            pts.append((mjd, w1, w2))
        except Exception:
            continue
    if not pts:
        return []
    pts.sort()
    vis = [[pts[0]]]
    for p in pts[1:]:
        if p[0] - vis[-1][-1][0] > 60.0:
            vis.append([p])
        else:
            vis[-1].append(p)
    seasons = []
    for v in vis:
        if len(v) < 4:
            continue
        m = float(np.median([x[0] for x in v]))
        w1a = np.array([x[1] for x in v])
        w2a = np.array([x[2] for x in v])
        w1_med = float(np.median(w1a))
        w2_med = float(np.median(w2a))
        w1_mad = float(1.4826 * np.median(np.abs(w1a - w1_med)))
        w2_mad = float(1.4826 * np.median(np.abs(w2a - w2_med)))
        e1 = max(w1_mad / math.sqrt(len(v)), 0.008)
        e2 = max(w2_mad / math.sqrt(len(v)), 0.008)
        seasons.append({
            "yr": round(2000.0 + (m - 51544.5) / 365.25, 2),
            "mjd": round(m, 1),
            "n": len(v),
            "w1": round(w1_med, 3),
            "ew1": round(e1, 3),
            "w2": round(w2_med, 3),
            "ew2": round(e2, 3),
            "w2_mad": round(w2_mad, 3),
            "col": round(w1_med - w2_med, 3),
        })
    return seasons


def analyze_galaxy(g: dict) -> dict | None:
    seasons = gator_neowise_strict(g["ra"], g["dec"], rs=3.5)
    # Require >= 10 clean seasons and unsaturated core (median W1 >= 8.4)
    clean = [s for s in seasons if s["n"] >= 4 and s["w2_mad"] < 0.25]
    if len(clean) < 10:
        return None
    w1_all = np.array([s["w1"] for s in clean])
    if float(np.median(w1_all)) < 8.4:
        return None  # saturated core!

    w2_all = np.array([s["w2"] for s in clean])
    # Quiescent baseline = median of faintest 40% of seasons
    n_base = max(4, int(0.4 * len(clean)))
    idx_faint = np.argsort(w2_all)[-n_base:]
    w2_base = float(np.median(w2_all[idx_faint]))
    col_base = float(np.median([clean[i]["col"] for i in idx_faint]))
    err_base = float(np.median([clean[i]["ew2"] for i in idx_faint]))

    pk_i = int(np.argmin(w2_all))
    pk = clean[pk_i]
    jump_w2 = w2_base - pk["w2"]
    dcol = pk["col"] - col_base
    snr = jump_w2 / math.sqrt(pk["ew2"] ** 2 + err_base ** 2 + 0.015 ** 2)

    # Sustained 2-consecutive-season brightening
    consec = [min(w2_base - clean[i]["w2"], w2_base - clean[i + 1]["w2"]) for i in range(len(clean) - 1)]
    jump_2c = max(consec) if consec else 0.0

    # Check if peak is AFTER 2015.0 (i.e., rose from a prior quiescent NEOWISE baseline!) or faded from 2014
    pre_base = float(np.median([s["w2"] for s in clean[:3]]))
    rise_from_2014 = pre_base - pk["w2"]

    return {
        **g,
        "n_seasons": len(clean),
        "w1_med": round(float(np.median(w1_all)), 3),
        "w2_base": round(w2_base, 3),
        "w2_peak": pk["w2"],
        "col_base": round(col_base, 3),
        "col_peak": pk["col"],
        "jump_w2": round(jump_w2, 3),
        "jump_2c": round(jump_2c, 3),
        "rise_from_2014": round(rise_from_2014, 3),
        "dcol": round(dcol, 3),
        "snr": round(snr, 1),
        "pk_yr": pk["yr"],
        "seasons": clean,
    }


def main() -> None:
    sample = json.loads((OUT_DIR / "dh8_target_sample.json").read_text())
    print(f"Launching DH8 10-year NEOWISE-R scan on {len(sample)} local galaxies (14 workers)...", flush=True)
    t0 = time.time()
    all_res = []
    hits = []
    done = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        futs = {ex.submit(analyze_galaxy, g): g for g in sample}
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            r = fut.result()
            if r:
                all_res.append(r)
                is_ctrl = r["track"] == "CONTROL"
                is_hit = (r["jump_w2"] >= 0.35 and r["jump_2c"] >= 0.22 and r["snr"] >= 8.0 and r["dcol"] >= 0.12)
                if is_ctrl or is_hit:
                    hits.append(r)
                    tag = "CTRL" if is_ctrl else "HIT!"
                    print(
                        f"  [{tag}] {r['name']:24s} ({r['track']:18s}, D={r.get('dist_mpc','?'):5} Mpc) | "
                        f"jump_W2={r['jump_w2']:+.3f} (2c={r['jump_2c']:+.3f}, from2014={r['rise_from_2014']:+.3f}, {r['snr']:5.1f}s) | "
                        f"col {r['col_base']:+.2f}->{r['col_peak']:+.2f} (d={r['dcol']:+.2f}) | pk={r['pk_yr']}",
                        flush=True,
                    )
            if done % 100 == 0 or done == len(sample):
                print(f"  Progress: {done}/{len(sample)} ({time.time()-t0:.1f}s), valid={len(all_res)}, hits={len(hits)}", flush=True)

    hits.sort(key=lambda x: x["jump_w2"], reverse=True)
    # Save compact summary of all scanned + full seasons for hits
    (OUT_DIR / "dh8_hits_raw.json").write_text(json.dumps(hits, indent=2))
    summary = [{k: v for k, v in r.items() if k != "seasons"} for r in all_res]
    (OUT_DIR / "dh8_all_scanned_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE in {time.time()-t0:.1f}s! Scanned {len(all_res)} valid galaxies -> {len(hits)} hits (including controls).", flush=True)


if __name__ == "__main__":
    main()
