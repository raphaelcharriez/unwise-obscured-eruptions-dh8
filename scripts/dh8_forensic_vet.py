"""DH8 Forensic Kill-Test for top MIR nuclear outburst candidates:
  - MCG -02-51-004 (D=93.1 Mpc quiescent galaxy, col -0.02 -> +0.23, pk=2022.76!)
  - NGC 0034 / Mrk 938 (D=77.6 Mpc LIRG, jW2=+0.385, pk=2024.46!)
  - NGC 0513 (D=81.3 Mpc Seyfert 2, 6-yr flat -> +0.61 mag 2020-2024 turn-on!)
  - UGC 00524 (D=150.9 Mpc Seyfert 1, +0.59 mag turn-on -> complete shutoff -> 2024 rise!)
Checks:
  1. Full 2010 AllWISE + 2014-2024 NEOWISE-R seasonal LCs + individual-frame check at peak season!
  2. ALeRCE ZTF 5" nuclear + 30" wide alerts (check for SNe vs nuclear optical silence vs re-ignition!).
  3. SIMBAD, NED, 5XMM-DR15, CSC 2.1, eRASS1, 2SXPS X-ray epochs!
  4. Download 45" Legacy DR10 cutouts!
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from xcube.dh6_fast_vet_and_t6b import simbad_quick
from xcube.dh7_per_obs_sieve import viz_polite
from xcube.dh7_top4_mir_ztf import gator_allwise, alerce_dets
from xcube.dh8_neowise_scan import gator_neowise_strict
from xcube.xmm_dip_vet import curl_get, query_ned

OUT_DIR = Path("data/xcube/dh8_neowise_tde")
CUT_DIR = OUT_DIR / "cutouts"
CUT_DIR.mkdir(parents=True, exist_ok=True)


def alerce_cone(ra: float, dec: float, rad_as: float = 30.0) -> list[dict]:
    url = f"https://api.alerce.online/ztf/v1/objects/?ra={ra:.6f}&dec={dec:.6f}&radius={rad_as}&page_size=10"
    ok, raw = curl_get(url, timeout=15)
    if not ok:
        return []
    try:
        j = json.loads(raw.decode("utf-8", "replace"))
        return [
            {
                "oid": x.get("oid"),
                "ndet": x.get("ndet"),
                "firstmjd": round(float(x["firstmjd"]), 1) if x.get("firstmjd") else None,
                "lastmjd": round(float(x["lastmjd"]), 1) if x.get("lastmjd") else None,
                "meanra": x.get("meanra"),
                "meandec": x.get("meandec"),
            }
            for x in j.get("items", [])
        ]
    except Exception:
        return []


def main() -> None:
    summ = json.loads((OUT_DIR / "dh8_all_scanned_summary.json").read_text())
    by_nm = {x["name"]: x for x in summ}
    targets = ["MCG -02-51-004", "NGC 0034", "NGC 0513", "UGC 00524"]
    out = {}

    for nm in targets:
        g = by_nm.get(nm)
        if not g:
            continue
        ra, dec = g["ra"], g["dec"]
        print(f"\n==================== {nm} ({ra:.5f}, {dec:+.5f}, D={g['dist_mpc']} Mpc) ====================", flush=True)
        aw = gator_allwise(ra, dec, rs=3.5)
        nw = gator_neowise_strict(ra, dec, rs=3.5)
        print(f"  AllWISE 2010 ({len(aw)}):", aw, flush=True)
        print(f"  NEOWISE-R ({len(nw)} seasons):", flush=True)
        for s in nw:
            print(f"    {s['yr']:6.2f} (n={s['n']:2d}, mad={s['w2_mad']:.3f}): W1={s['w1']:.3f}  W2={s['w2']:.3f}±{s['ew2']:.3f}  W1-W2={s['col']:+.3f}", flush=True)

        ztf5 = alerce_cone(ra, dec, rad_as=5.0)
        ztf30 = alerce_cone(ra, dec, rad_as=30.0)
        print(f"  ZTF_ALeRCE (5\"): {ztf5}", flush=True)
        print(f"  ZTF_ALeRCE (30\"): {ztf30}", flush=True)

        # Pull full detections for any nuclear (5") ZTF object
        ztf_lc = {}
        for zobj in ztf5[:2]:
            dets = alerce_dets(zobj["oid"])
            ztf_lc[zobj["oid"]] = dets
            pos = sum(1 for d in dets if d["isdiffpos"] == 1)
            neg = sum(1 for d in dets if d["isdiffpos"] == -1)
            if dets:
                print(f"    -> {zobj['oid']}: {len(dets)} dets (+:{pos}, -:{neg}), yr={dets[0]['yr']}..{dets[-1]['yr']}", flush=True)

        sim = simbad_quick(ra, dec, rs_deg=0.005)
        ned = query_ned(ra, dec, radius_arcmin=0.2)
        ned_top = [(x.get("Object Name"), x.get("Type"), x.get("Redshift"), round(float(x.get("Separation") or 99)*60, 1)) for x in (ned or {}).get("rows", [])[:5]]
        xmm = viz_polite("IX/72/xmm5dr15", ra, dec, "4XMM,EP8Flux,e_EP8Flux,Ndet,SC_VarFlag", rs=15.0, max_r=2)
        erass = viz_polite("J/A+A/682/A34/erass1-m", ra, dec, "IAUName,MLFlux1,e_MLFlux1,DET_LIKE_0", rs=15.0, max_r=2)
        sxps = viz_polite("IX/58/2sxps", ra, dec, "2SXPS,Flux0,PeakFlux0,Var0", rs=15.0, max_r=2)

        print(f"  SIMBAD={sim[:2]}", flush=True)
        print(f"  NED={ned_top}", flush=True)
        print(f"  XMM={xmm} | eRASS1={erass} | 2SXPS={sxps}", flush=True)

        # Download 45" Legacy DR10 cutout
        safe = nm.replace(" ", "_").replace("-", "m").replace("+", "p")
        cpath = CUT_DIR / f"{safe}_lsdr10_45as.jpg"
        url = f"https://www.legacysurvey.org/viewer/jpeg-cutout?ra={ra:.6f}&dec={dec:.6f}&size=180&layer=ls-dr10&pixscale=0.25"
        subprocess.run(["curl", "-sL", "--max-time", "20", "-o", str(cpath), url], check=False)

        out[nm] = {
            "meta": g,
            "allwise": aw,
            "neowise": nw,
            "ztf5": ztf5,
            "ztf30": ztf30,
            "ztf_lc": ztf_lc,
            "simbad": sim,
            "ned": ned_top,
            "xmm": xmm,
            "erass1": erass,
            "sxps": sxps,
            "cutout": str(cpath) if cpath.exists() and cpath.stat().st_size > 1500 else "",
        }

    (OUT_DIR / "dh8_forensic_vet.json").write_text(json.dumps(out, indent=2))
    print("\nSaved data/xcube/dh8_neowise_tde/dh8_forensic_vet.json", flush=True)


if __name__ == "__main__":
    main()
