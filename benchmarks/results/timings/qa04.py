"""QA04 'three photo sets twice': each set twice through the real API + worker, fresh storage each time."""
import collections, json, os, shutil, socket, subprocess, sys, time
from pathlib import Path
REPO = Path.cwd(); sys.path.insert(0, str(REPO))
import httpx
IMGS = sorted(Path("C:/Users/shres/OneDrive/Desktop/codes/reality-engine/datasets/south_building/images").glob("*.JPG"))
SETS = {"A": IMGS[5:11], "B": IMGS[15:21], "C": IMGS[24:30]}
name = sys.argv[1]
for rep in (1, 2):
    root = Path(f"C:/rr_timings/q4{name}{rep}_{int(time.time())}"); root.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env = dict(os.environ, DATABASE_URL=f"sqlite+aiosqlite:///{(root / 'app.db').as_posix()}",
               STORAGE_ROOT=str(root / "artifacts"), WORLDSTORE_ROOT=str(root / "ws"),
               JOB_STALE_AFTER_SECONDS="30", PYTHONPATH=str(REPO), RE_PORT=str(port))
    log = (root / "server.log").open("w")
    proc = subprocess.Popen([sys.executable, "C:/rr_timings/server.py"], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        http = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60)
        for _ in range(180):
            try:
                if http.get("/api/worlds").status_code < 500: break
            except Exception: time.sleep(1)
        t0 = time.time()
        r = http.post("/api/reconstructions", files=[("files", (p.name, p.read_bytes(), "image/jpeg")) for p in SETS[name]])
        assert r.status_code == 202, r.text
        b = r.json()
        while True:
            j = http.get(f"/api/jobs/{b['job_id']}").json()
            if j["status"] in ("succeeded", "partial", "failed", "cancelled") or time.time() - t0 > 1500: break
            time.sleep(1)
        secs = round(time.time() - t0, 1)
        out = {"set": name, "run": rep, "photos": [p.name for p in SETS[name]], "status": j["status"], "seconds": secs,
               "error": j.get("error"), "root": str(root)}
        v = (j.get("payload") or {}).get("version_id")
        if v:
            w = http.get(f"/api/worlds/{b['world_id']}/worldir", params={"version": v}).json()
            out["entities"] = len(w["entities"])
            out["by_type"] = dict(collections.Counter(e["type"] for e in w["entities"].values()))
            out["registered"] = len(http.get(f"/api/worlds/{b['world_id']}/cameras", params={"version": v}).json()["cameras"])
        print("RESULT " + json.dumps(out), flush=True)
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)   # my own server tree
        log.close()
