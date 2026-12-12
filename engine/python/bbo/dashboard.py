"""bbo-dashboard: open GDS files in the BBO layout dashboard.

    bbo-dashboard chip.gds              # build index once (cached in ~/.cache/bbo), serve, open browser
    bbo-dashboard --demo                # synthetic ~21M-polygon chip + the ICCAD 2013 clips
    bbo-dashboard --demo --demo-mm 3    # ~56M polygons (needs ~9 GB RAM while building)
"""
import argparse
import os
import threading
import webbrowser

from . import server, synth, CACHE_DIR


def main(argv=None):
    ap = argparse.ArgumentParser(description="BBO layout dashboard")
    ap.add_argument("files", nargs="*", help="GDS (or .bbo) files to open")
    ap.add_argument("--demo", action="store_true", help="generate and open a large synthetic chip and the ICCAD 2013 clips")
    ap.add_argument("--demo-mm", type=float, default=2.0, help="side of the synthetic chip in mm (2 -> 21M polygons, 3 -> 56M)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    files = list(a.files)
    if a.demo or not files:
        os.makedirs(CACHE_DIR, exist_ok=True)
        chip = os.path.join(CACHE_DIR, f"synth_chip_{a.demo_mm:g}mm.gds")
        clips = os.path.join(CACHE_DIR, "iccad2013_clips.gds")
        if not os.path.exists(chip):
            synth.main([synth.RAW_DIR, chip, "--chip-mm", str(a.demo_mm)])
        if not os.path.exists(clips):
            synth.write_clips_gds(clips)
        files = [chip, clips] + files
    url = f"http://{a.host}:{a.port}/"
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    server.main(files + ["--port", str(a.port), "--host", a.host])


if __name__ == "__main__":
    main()
