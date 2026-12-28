"""TX01/TX02 timing: one planar patch of the South Building facade, real photos, reference COLMAP poses.
Usage: python tx_timing.py REPO DATASET  (model is not metric; the patch is scaled to 4 x 2.5 units)."""
import sys, time, ctypes, math
from pathlib import Path
from types import SimpleNamespace
repo, ds = Path(sys.argv[1]), Path(sys.argv[2]); sys.path.insert(0, str(repo))
import numpy as np, cv2, psutil
from perception.materials import surface_appearance as sa, room_surfaces as rs
from world_ir.camera import CameraIntrinsics
from engine.pipeline.facade import camera_from_pose_for_world

def q2R(q):
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def R2q(R):
    from scipy.spatial.transform import Rotation
    x,y,z,w = Rotation.from_matrix(R).as_quat(); return (w,x,y,z)

lines = [l for l in (ds/"sparse/images.txt").read_text().splitlines() if not l.startswith("#")]
poses, obs = {}, {}
for i in range(0, len(lines)-1, 2):
    p = lines[i].split()
    R = q2R([float(v) for v in p[1:5]]); t = np.array([float(v) for v in p[5:8]])
    poses[p[9]] = (R.T, -R.T@t)
    o = lines[i+1].split(); obs[p[9]] = {int(o[j]) for j in range(2, len(o), 3) if int(o[j]) > 0}
pts = {int(l.split()[0]): [float(v) for v in l.split()[1:4]] for l in (ds/"sparse/points3D.txt").read_text().splitlines() if l and l[0] != "#"}
names = sorted(set(poses) & {p.name for p in (ds/"images").glob("*.JPG")})[:20]
ids = sorted(set().union(*(obs[n] for n in names)) & set(pts)); P = np.array([pts[i] for i in ids])
up = -np.mean([poses[n][0][:,1] for n in names], axis=0); up /= np.linalg.norm(up)
# dominant near-vertical plane (RANSAC, fixed seed)
rng = np.random.default_rng(0); tol = 0.005*np.ptp(P, axis=0).max(); best = None
for _ in range(2000):
    a,b,c = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(b-a, c-a); L = np.linalg.norm(n)
    if L < 1e-9: continue
    n /= L
    if abs(n@up) > 0.2: continue
    inl = np.abs((P-a)@n) < tol
    if best is None or inl.sum() > best[0].sum(): best = (inl, n, a)
inl, n, a = best; Q = P[inl]
cam_c = np.mean([poses[m][1] for m in names], axis=0)
if (cam_c - a)@n < 0: n = -n
v = up - (up@n)*n; v /= np.linalg.norm(v); u = np.cross(v, n)
uv = np.stack([(Q-a)@u, (Q-a)@v], 1); c = np.median(uv, 0)
width = float(np.subtract(*np.percentile(uv[:,0], [90, 10]))); height = width*2.5/4
centre = a + c[0]*u + c[1]*v
s = 4.0/width   # model units -> patch units
poly = np.array([centre + du*u*width/2 + dv*v*height/2 for du,dv in ((-1,-1),(1,-1),(1,1),(-1,1))])*s
surface = sa.PlanarSurface(surface_id="facade", polygon=poly, kind="wall", interior_point=tuple(centre*s + n*width*s), up=tuple(up))

def views(img_w):
    out = []
    for name in names:
        img = cv2.cvtColor(cv2.imread(str(ds/"images"/name)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]; k = img_w/w
        if k != 1: img = cv2.resize(img, (img_w, round(h*k)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]; r = w/3072
        intr = CameraIntrinsics(fx=2559.68*r, fy=2559.68*r, cx=1536*r, cy=1152*h/2304, k1=-0.0204997, width=w, height=h)
        R, C = poses[name]
        shim = SimpleNamespace(evidence_id=name, position=tuple(C*s), rotation=R2q(R))
        out.append(sa.SurfaceView(name, camera_from_pose_for_world(intr, shim), img, None))
    return out

class Store:
    def __init__(self): self.n = 0
    def put(self, b): self.n = len(b); return "mem://a", "h"

proc = psutil.Process()
def peak(): return round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss)/2**20)
print(f"plane inliers {inl.sum()}/{len(P)}, photos {len(names)}, free RAM MB {psutil.virtual_memory().available//2**20}")
for img_w, texel in ((320, 0.02), (1024, 0.02), (320, 0.01), (1024, 0.01), (1024, None)):
    t0 = time.perf_counter(); V = views(img_w); load = time.perf_counter()-t0
    times, finish = [], []
    for _ in range(3):
        st = Store(); t0 = time.perf_counter()
        if texel:
            rep = sa.measure_surface_appearance([surface], V, artifact_store=st, texel_m=texel, max_texels=2048)
        else:
            rep, per = rs._measure_per_surface([surface], V, st, 2048, 0.01)
        times.append(time.perf_counter()-t0)
    ap = rep.appearances["facade"]
    print(f"photo width {img_w} texel {texel or 'choose_texel_m='+str(round(ap.texel_m,4))}: seconds {[round(x,2) for x in times]} (+load {load:.2f}) "
          f"atlas {ap.atlas_size} coverage {ap.observed_fraction if hasattr(ap,'observed_fraction') else ap.coverage:.2f} views {len(ap.views_used) if hasattr(ap,'views_used') else '?'} png bytes {st.n} process peak MB so far {peak()}", flush=True)
