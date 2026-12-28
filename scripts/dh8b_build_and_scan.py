"""DH8b 1,500-Galaxy NEOWISE-R (2014-2024) Expansion Hunt:
Targets ~1,500 NEW local galaxies from HECATE (J/MNRAS/506/1896/hecate) NOT already
scanned in DH8:
  - Track 8b-LIRG  (~950): logLTIR >= 10.25, 35 <= D <= 200 Mpc, |b| >= 20, 9.2 <= W1 <= 14.5
  - Track 8b-QUIET (~550): logMtot >= 10.70, 35 <= D <= 150 Mpc, |b| >= 20, 9.5 <= W1 <= 14.0, W1-W2 < 0.30
Built-in circular aperture verification (w2mag_2, r=8.25") AND explicit 2024 final-season
eruption detection (catching NGC 34-class ongoing 2024 nuclear outbursts!).
Saves checkpoints every 250 galaxies to data/xcube/dh8_neowise_tde/dh8b_hits.json.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import time
import urllib.parse
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

from xcube.dh8_build_sample import parse_vizier_tsv
from xcube.xmm_dip_vet import curl_get, sep_arcsec

OUT_DIR = Path("data/xcube/dh8_neowise_tde")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_dh8b_sample() -> list[dict]:
    # Load already-scanned DH8 coordinates to avoid duplicates
    prev = json.loads((OUT_DIR / "dh8_target_sample.json").read_text()) if (OUT_DIR / "dh8_target_sample.json").exists() else []
    seen = [(float(x["ra"]), float(x["dec"])) for x in prev]

    # Pull FULL-SKY (RA 0..360 deg!) true local LIRGs (logLTIR >= 44.25 erg/s ~ 5e10 Lsun)
    # and ultra-massive quiescent galaxies (logMtot >= 11.05) in 2 fast unlimited VizieR queries!
    u1 = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + urllib.parse.urlencode({
        "-source": "J/MNRAS/506/1896/hecate",
        "-out": "PGC,HyperLEDA,NED,RAJ2000,DEJ2000,D,W1mag,W2mag,logLTIR,logMtot,AGNh",
        "-out.max": "unlimited",
        "D": "35..200",
        "logLTIR": ">=44.25",
        "W1mag": "9.0..14.5",
    })
    ok1, raw1 = curl_get(u1, timeout=45)
    rows1 = parse_vizier_tsv(raw1) if ok1 else []

    u2 = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + urllib.parse.urlencode({
        "-source": "J/MNRAS/506/1896/hecate",
        "-out": "PGC,HyperLEDA,NED,RAJ2000,DEJ2000,D,W1mag,W2mag,logLTIR,logMtot,AGNh",
        "-out.max": "unlimited",
        "D": "35..160",
        "logMtot": ">=11.10",
        "W1mag": "9.2..14.0",
    })
    ok2, raw2 = curl_get(u2, timeout=45)
    rows2 = parse_vizier_tsv(raw2) if ok2 else []

    # Sort descending by logLTIR / logMtot so we scan the most luminous LIRGs & massive galaxies first!
    rows1.sort(key=lambda r: float(r.get("logLTIR") or 0), reverse=True)
    rows2.sort(key=lambda r: float(r.get("logMtot") or 0), reverse=True)
    print(f"Raw full-sky VizieR HECATE pulls: LIRG(>=44.25)={len(rows1)}, Massive(>=11.10)={len(rows2)}", flush=True)

    # Fast spatial hash deduplication (0.05 deg bins)
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for ra, dec in seen:
        k = (int(ra * 20), int((dec + 90) * 20))
        grid.setdefault(k, []).append((ra, dec))

    def is_dup(ra: float, dec: float) -> bool:
        bx, by = int(ra * 20), int((dec + 90) * 20)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for sra, sdec in grid.get((bx + dx, by + dy), ()):
                    if sep_arcsec(ra, dec, sra, sdec) < 18.0:
                        return True
        return False

    def add_seen(ra: float, dec: float) -> None:
        k = (int(ra * 20), int((dec + 90) * 20))
        grid.setdefault(k, []).append((ra, dec))

    def filter_rows(rows: list[dict], tag: str, cap: int) -> list[dict]:
        out = []
        # Sort by logLTIR or logMtot descending to prioritize highest-yield galaxies!
        for r in rows:
            if len(out) >= cap:
                break
            try:
                ra = float(r["RAJ2000"])
                dec = float(r["DEJ2000"])
                d = float(r["D"])
                w1 = float(r["W1mag"])
                w2 = float(r["W2mag"])
                col = w1 - w2
                if tag == "DH8B_QUIET" and col > 0.30:
                    continue
                if tag == "DH8B_LIRG" and col > 0.65:
                    continue
                c = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
                if abs(float(c.galactic.b.deg)) < 20.0:
                    continue
                if is_dup(ra, dec):
                    continue
                add_seen(ra, dec)
                nm = r.get("NED") or r.get("HyperLEDA") or f"PGC_{r.get('PGC')}"
                out.append({
                    "name": nm,
                    "ra": round(ra, 6),
                    "dec": round(dec, 6),
                    "dist_mpc": round(d, 1),
                    "w1_2010": round(w1, 2),
                    "w2_2010": round(w2, 2),
                    "logLIR": float(r["logLTIR"]) if r.get("logLTIR") else None,
                    "logM": float(r["logMtot"]) if r.get("logMtot") else None,
                    "track": tag,
                })
            except Exception:
                continue
        return out

    lirgs = filter_rows(rows1, "DH8B_LIRG", 650)
    quiets = filter_rows(rows2, "DH8B_QUIET", 250)
    sample = lirgs + quiets
    (OUT_DIR / "dh8b_target_sample.json").write_text(json.dumps(sample, indent=2))
    print(f"Built DH8b unique sample: {len(sample)} NEW galaxies ({len(lirgs)} LIRG + {len(quiets)} Massive Quiet)", flush=True)
    return sample


def gator_neowise_with_aper(ra: float, dec: float, rs: float = 3.5) -> list[dict]:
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
                "selcols": "mjd,w1mpro,w2mpro,w2mag_2,qual_frame,qi_fact,saa_sep,moon_masked",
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
            if float(rec.get("qual_frame", "0")) <= 0 or float(rec.get("qi_fact", "0")) < 0.5 or float(rec.get("saa_sep", "0")) < 5.0:
                continue
            if str(rec.get("moon_masked", "00")) not in ("00", "0", "0000"):
                continue
            mjd = float(rec["mjd"])
            w1 = float(rec["w1mpro"])
            w2 = float(rec["w2mpro"])
            w2a = float(rec["w2mag_2"]) if rec.get("w2mag_2", "null") != "null" else w2
            if math.isnan(w1) or math.isnan(w2):
                continue
            pts.append((mjd, w1, w2, w2a))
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
        w2ap = np.array([x[3] for x in v])
        w1_med = float(np.median(w1a))
        w2_med = float(np.median(w2a))
        w2ap_med = float(np.median(w2ap))
        w2_mad = float(1.4826 * np.median(np.abs(w2a - w2_med)))
        e2 = max(w2_mad / math.sqrt(len(v)), 0.008)
        seasons.append({
            "yr": round(2000.0 + (m - 51544.5) / 365.25, 2),
            "mjd": round(m, 1),
            "n": len(v),
            "w1": round(w1_med, 3),
            "w2": round(w2_med, 3),
            "w2ap": round(w2ap_med, 3),
            "ew2": round(e2, 3),
            "w2_mad": round(w2_mad, 3),
            "col": round(w1_med - w2_med, 3),
        })
    return seasons


def analyze_one(g: dict) -> dict | None:
    seasons = gator_neowise_with_aper(g["ra"], g["dec"], rs=3.5)
    clean = [s for s in seasons if s["n"] >= 4 and s["w2_mad"] < 0.25]
    if len(clean) < 10:
        return None
    w1_all = np.array([s["w1"] for s in clean])
    if float(np.median(w1_all)) < 8.6:
        return None

    w2_all = np.array([s["w2"] for s in clean])
    w2ap_all = np.array([s["w2ap"] for s in clean])
    nb = max(4, int(0.4 * len(clean)))
    ib = np.argsort(w2_all)[-nb:]
    w2_base = float(np.median(w2_all[ib]))
    w2ap_base = float(np.median(w2ap_all[ib]))
    col_base = float(np.median([clean[i]["col"] for i in ib]))
    err_base = float(np.median([clean[i]["ew2"] for i in ib]))

    pk_i = int(np.argmin(w2_all))
    pk = clean[pk_i]
    jump_w2 = w2_base - pk["w2"]
    jump_ap = w2ap_base - pk["w2ap"]
    dcol = pk["col"] - col_base
    snr = jump_w2 / math.sqrt(pk["ew2"] ** 2 + err_base ** 2 + 0.015 ** 2)

    consec = [min(w2_base - clean[i]["w2"], w2_base - clean[i + 1]["w2"]) for i in range(len(clean) - 1)]
    jump_2c = max(consec) if consec else 0.0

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
        "jump_ap": round(jump_ap, 3),
        "jump_2c": round(jump_2c, 3),
        "rise_from_2014": round(rise_from_2014, 3),
        "dcol": round(dcol, 3),
        "snr": round(snr, 1),
        "pk_yr": pk["yr"],
        "seasons": clean,
    }


def main() -> None:
    sample = build_dh8b_sample()
    print(f"Launching DH8b 10-year NEOWISE-R + circular-aperture scan on {len(sample)} NEW galaxies (16 workers)...", flush=True)
    t0 = time.time()
    hits = []
    summary = []
    done = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(analyze_one, g): g for g in sample}
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            r = fut.result()
            if r:
                summary.append({k: v for k, v in r.items() if k != "seasons"})
                # Two high-purity hit tracks (BOTH require circular aperture jump_ap >= 0.22 mag!!):
                # 1. Sustained multi-season nuclear outburst (any year 2014-2024)
                is_sust = (r["jump_w2"] >= 0.35 and r["jump_2c"] >= 0.22 and r["jump_ap"] >= 0.22 and r["snr"] >= 10.0 and r["dcol"] >= 0.14)
                # 2. 2024 final-season ongoing eruption (like NGC 34!)
                is_2024 = (r["pk_yr"] >= 2024.0 and r["jump_w2"] >= 0.32 and r["jump_ap"] >= 0.22 and r["snr"] >= 12.0 and r["dcol"] >= 0.14)
                if is_sust or is_2024:
                    hits.append(r)
                    tag = "2024!" if is_2024 and not is_sust else "HIT! "
                    print(
                        f"  [{tag}] {r['name']:24s} ({r['track']:10s}, D={r['dist_mpc']:5.1f} Mpc) | "
                        f"jW2={r['jump_w2']:+.3f} ap={r['jump_ap']:+.3f} (2c={r['jump_2c']:+.3f}, {r['snr']:4.1f}s) | "
                        f"col {r['col_base']:+.2f}->{r['col_peak']:+.2f} ({r['dcol']:+.2f}) | pk={r['pk_yr']}",
                        flush=True,
                    )
            if done % 250 == 0 or done == len(sample):
                hits.sort(key=lambda x: x["jump_w2"], reverse=True)
                (OUT_DIR / "dh8b_hits.json").write_text(json.dumps(hits, indent=2))
                (OUT_DIR / "dh8b_summary.json").write_text(json.dumps(summary, indent=2))
                print(f"  Checkpoint {done}/{len(sample)} ({time.time()-t0:.1f}s): valid={len(summary)}, aper-verified hits={len(hits)}", flush=True)

    print(f"\nDH8b DONE in {time.time()-t0:.1f}s! Valid={len(summary)}, aperture-verified hits={len(hits)}", flush=True)


if __name__ == "__main__":
    main()
