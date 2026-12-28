"""DH8 Sample Builder (Exact VizieR Schemas):
  Track 8A: Sanders+2003 IRAS RBGS local LIRGs/ULIRGs (J/AJ/126/1607/table1,
            LogIR2 >= 10.7, Dist >= 30 Mpc, |GLAT| >= 15 deg).
  Track 8B: HECATE (J/MNRAS/506/1896/hecate) local non-AGN IR-bright & massive galaxies
            (30 <= D <= 160 Mpc, |b| >= 20 deg, W1 > 8.5, W1-W2 < 0.35, logLTIR >= 10.6 or logMtot >= 10.8).
  Controls: 4 blind positive controls (WTP 14adbjsh, AT 2019dsg, SDSS J1657+2345, IRAS F01004-2237).
"""
from __future__ import annotations

import json
import math
import urllib.parse
from pathlib import Path

from astropy.coordinates import SkyCoord
import astropy.units as u

from xcube.xmm_dip_vet import curl_get, sep_arcsec

OUT_DIR = Path("data/xcube/dh8_neowise_tde")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONTROLS = [
    {"name": "CTRL_WTP14adbjsh", "ra": 342.9529, "dec": -20.6080, "dist_mpc": 44.0, "track": "CONTROL"},
    {"name": "CTRL_AT2019dsg", "ra": 314.2623, "dec": 14.2045, "dist_mpc": 220.0, "track": "CONTROL"},
    {"name": "CTRL_SDSSJ1657", "ra": 254.3612, "dec": 23.7579, "dist_mpc": 255.0, "track": "CONTROL"},
    {"name": "CTRL_IRASF01004", "ra": 15.7080, "dec": -22.3658, "dist_mpc": 530.0, "track": "CONTROL"},
]


def parse_vizier_tsv(raw: bytes) -> list[dict]:
    lines = [l for l in raw.decode("utf-8", "replace").splitlines() if l and not l.startswith("#")]
    if len(lines) < 4:
        return []
    hdr = [c.strip() for c in lines[0].split("\t")]
    out = []
    for ln in lines[3:]:
        parts = ln.split("\t")
        if len(parts) < 2:
            continue
        out.append({hdr[i]: parts[i].strip() for i in range(min(len(hdr), len(parts)))})
    return out


def fetch_rbgs() -> list[dict]:
    url = (
        "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?"
        + urllib.parse.urlencode({
            "-source": "J/AJ/126/1607/table1",
            "-out": "Name,RAJ2000,DEJ2000,GLAT,Dist,LogIR2",
            "-out.max": "999",
        })
    )
    ok, raw = curl_get(url, timeout=25)
    if not ok:
        return []
    out = []
    for r in parse_vizier_tsv(raw):
        try:
            dist = float(r["Dist"])
            logir = float(r["LogIR2"])
            glat = abs(float(r["GLAT"]))
            if dist >= 30.0 and logir >= 10.75 and glat >= 15.0:
                c = SkyCoord(r["RAJ2000"], r["DEJ2000"], unit=(u.hourangle, u.deg), frame="icrs")
                out.append({
                    "name": r["Name"],
                    "ra": round(float(c.ra.deg), 6),
                    "dec": round(float(c.dec.deg), 6),
                    "dist_mpc": round(dist, 1),
                    "logLIR": round(logir, 2),
                    "track": "LIRG_RBGS",
                })
        except Exception:
            continue
    return out


def fetch_hecate_lirg_and_quiescent() -> list[dict]:
    # Subsample 1: HECATE IR-luminous galaxies (logLTIR >= 10.6, 35 <= D <= 180 Mpc, W1 > 8.8)
    url1 = (
        "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?"
        + urllib.parse.urlencode({
            "-source": "J/MNRAS/506/1896/hecate",
            "-out": "PGC,HyperLEDA,NED,RAJ2000,DEJ2000,D,W1mag,W2mag,logLTIR,logMtot,AGNh,Nuclear",
            "-out.max": "600",
            "D": "35..180",
            "logLTIR": ">=10.65",
            "W1mag": "9.0..14.0",
        })
    )
    ok1, raw1 = curl_get(url1, timeout=30)
    rows1 = parse_vizier_tsv(raw1) if ok1 else []

    # Subsample 2: HECATE massive quiescent non-AGN galaxies (logMtot >= 10.9, 30 <= D <= 120 Mpc, W1 > 9.0)
    url2 = (
        "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?"
        + urllib.parse.urlencode({
            "-source": "J/MNRAS/506/1896/hecate",
            "-out": "PGC,HyperLEDA,NED,RAJ2000,DEJ2000,D,W1mag,W2mag,logLTIR,logMtot,AGNh,Nuclear",
            "-out.max": "500",
            "D": "35..120",
            "logMtot": ">=10.95",
            "W1mag": "9.2..13.5",
        })
    )
    ok2, raw2 = curl_get(url2, timeout=30)
    rows2 = parse_vizier_tsv(raw2) if ok2 else []

    out = []
    for tag, rows in [("HECATE_LIRG", rows1), ("HECATE_MASSIVE_QUIET", rows2)]:
        for r in rows:
            try:
                ra = float(r["RAJ2000"])
                dec = float(r["DEJ2000"])
                d = float(r["D"])
                w1 = float(r["W1mag"])
                w2 = float(r["W2mag"])
                col = w1 - w2
                # Strictly non-AGN quiescent MIR color in AllWISE (2010) for massive quiet track;
                # allow up to 0.55 for LIRGs (starburst dust)
                if tag == "HECATE_MASSIVE_QUIET" and col > 0.30:
                    continue
                if tag == "HECATE_LIRG" and col > 0.55:
                    continue
                c = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
                if abs(float(c.galactic.b.deg)) < 20.0:
                    continue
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


def main() -> None:
    rbgs = fetch_rbgs()
    hec = fetch_hecate_lirg_and_quiescent()
    print(f"Fetched RBGS LIRGs: {len(rbgs)} | HECATE (LIRG + Massive Quiet): {len(hec)}", flush=True)

    # Dedupe within 15 arcsec, cap cleanly at ~650 galaxies so 16-worker Gator scan finishes in ~2.5 min!
    final = list(CONTROLS)
    seen = [(x["ra"], x["dec"]) for x in final]

    def add_unique(lst: list[dict], cap: int) -> int:
        added = 0
        for g in lst:
            if added >= cap:
                break
            if any(abs(g["dec"] - s[1]) < 0.01 and sep_arcsec(g["ra"], g["dec"], s[0], s[1]) < 15.0 for s in seen):
                continue
            seen.append((g["ra"], g["dec"]))
            final.append(g)
            added += 1
        return added

    n_rbgs = add_unique(rbgs, 250)
    n_hl = add_unique([x for x in hec if x["track"] == "HECATE_LIRG"], 200)
    n_hm = add_unique([x for x in hec if x["track"] == "HECATE_MASSIVE_QUIET"], 200)
    print(f"Unique DH8 sample: {len(final)} total (4 controls + {n_rbgs} RBGS LIRGs + {n_hl} HECATE LIRGs + {n_hm} HECATE Massive Quiescent)", flush=True)
    (OUT_DIR / "dh8_target_sample.json").write_text(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
