"""
         ASCEND IRoC-U 2026 — FULL AUTONOMOUS PIPELINE           
                                                                  
  PHASES: 
   1. TAKEOFF     — STABILIZE → ARM → ramp → ALT_HOLD            
   2. ALIGN_BASE  — ArUco align [ALT_HOLD RC override]            
                    Drift-back recovery if marker lost (30s)      
   3. SETTLE      — Confirm stable hover                          
   4. SURVEY      — VO P-controller lawnmower [ALT_HOLD]          
   5. RETURN      — VO displacement reverse to base               
   6. LAND        — ArUco re-align + LAND mode corrections        
                                                                  
  Arena : 10m (X) x 8m (Y)   Base: left wall (X=0)              
  Strips: Y = 1, 3, 5, 7 m   Speed: 20 cm/s                     
  Control: full RC override throughout, RC_THR_N=1435             

"""

import time, math, threading, asyncio, argparse
import logging, os, json, base64, csv
import numpy as np
import cv2
import websockets
from pymavlink import mavutil
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

#  LOGGING
logging.basicConfig( level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger("ASCEND")

#  CONFIG — HARDWARE
PIXHAWK_PORT  = '/dev/ttyACM0'
PIXHAWK_BAUD  = 115200
CAMERA_INDEX  = 0
CAM_W, CAM_H  = 1920, 1080
CAL_DIR       = '/home/pi/calibration'
SEEDS_DIR     = './seeds'
RESULTS_DIR   = './detections'

#  CONFIG — FLIGHT
TARGET_HEIGHT  = 1.0    # metres 
MIN_BATTERY    = 20     

# Takeoff ramp
THR_START      = 1300
THR_MAX        = 1900
RAMP_HZ        = 10
STEP_1         = 6      # +60 PWM/s  ground phase
STEP_2         = 5      # +50 PWM/s  lifting phase
STEP_3         = 4      # +40 PWM/s  near-target
STAGE_1_END    = 0.20   # m — FAST → MED
STAGE_2_END    = 0.40   # m — MED  → SLOW
CLIMB_TIMEOUT  = 60     # s

# RC neutrals
RC_ROLL_N   = 1516
RC_PITCH_N  = 1519
RC_YAW_N    = 1508
RC_THR_N    = 1435

# Alignment signs (hardware confirmed)
SIGN_ROLL   = +1
SIGN_PITCH  = +1

#  CONFIG — CAMERA / CALIBRATION

FX     = 854.97476215
FY     = 853.42773805
CX_REF = 942.33772105
CY_REF = 542.72002604

K_CAM = np.array([
    [854.97476215,  0.0,          942.33772105],
    [  0.0,         853.42773805, 542.72002604],
    [  0.0,         0.0,          1.0         ]
], dtype=np.float64)

D_CAM = np.array([
    [-0.01874955],
    [-0.10134018],
    [ 0.21577723],
    [-0.12125598]
], dtype=np.float64)

#  CONFIG — ARUCO
MARKER_SIZE  = 0.20   # metres
HALF         = MARKER_SIZE / 2.0
OBJ_PTS      = np.array([
    [-HALF,  HALF, 0],
    [ HALF,  HALF, 0],
    [ HALF, -HALF, 0],
    [-HALF, -HALF, 0]
], dtype=np.float32)

ARUCO_DICT   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ARUCO_PARAMS = cv2.aruco.DetectorParameters()
ARUCO_DETECT = cv2.aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)

KP_ANGLE      = 60
MAX_CORR      = 25
ALIGN_TOL     = 0.10    # metres — slightly relaxed
ALIGN_CONSEC  = 15      # frames

#  CONFIG — SURVEY
ARENA_X       = 10.0    # metres forward
ARENA_Y       = 8.0     # metres sideways
STRIP_WIDTH   = 2.0     # metres
SURVEY_SPEED  = 0.20    # m/s  (20 cm/s)
SURVEY_ALT    = TARGET_HEIGHT

# Strip Y centres (within 8m, 2m apart)
STRIP_YS      = [1.0, 3.0, 5.0, 7.0]

#  CONFIG — GUIDED_NOGPS velocity
VEL_HZ        = 10      # velocity command rate Hz
VEL_TIMEOUT   = 1.5     # seconds before resend

#  CONFIG — PATTERN MATCHING
PROC_W, PROC_H   = 640, 360
CONF_THRESHOLD   = 0.42   
CONFIRM_FRAMES   = 8       
W_ORB_HOMO       = 0.55  
W_HIST           = 0.30
W_LBP            = 0.15
MIN_GOOD_MATCHES = 5
HOMO_THR         = 5.0
MIN_INLIER_RATIO = 0.25

#  CONFIG — VO
ORB_FEATURES  = 1000
MATCH_RATIO   = 0.72
CENTER_CROP   = 0.25
VO_MAX_SPEED  = 0.25    # m/s cap
VO_ALPHA      = 0.25
VO_SCALE      = 2.5
TRAIL_LEN     = 500

#  CONFIG — WEBSOCKET
CAM_WS_PORT   = 8766
MAV_WS_PORT   = 8765
CAM_FPS       = 20
CAM_QUALITY   = 55

#  CALIBRATION LOADER
def load_calibration():
    k_path = os.path.join(CAL_DIR, 'camera_K.npy')
    d_path = os.path.join(CAL_DIR, 'camera_D.npy')
    if os.path.exists(k_path) and os.path.exists(d_path):
        K = np.load(k_path)
        D = np.load(d_path)
        map1, map2 = cv2.fisheye.initUndistortRectifyMap( K, D, np.eye(3), K, (CAM_W, CAM_H), cv2.CV_16SC2)
        log.info(f"[CAL] Loaded  fx={K[0,0]:.2f}  fy={K[1,1]:.2f}")
        return map1, map2
    log.warning("[CAL] No calibration files — using hardcoded K/D")
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(K_CAM, D_CAM, np.eye(3), K_CAM, (CAM_W, CAM_H), cv2.CV_16SC2)
    return map1, map2

MAP1, MAP2 = load_calibration()

def undistort(frame):
    if MAP1 is not None:
        return cv2.remap(frame, MAP1, MAP2, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)
    return frame

#  MAV STATE
class MAVState:
    def __init__(self):
        self._lock               = threading.Lock()
        self.battery             = 100.0
        self.voltage             = 0.0
        self.roll                = 0.0
        self.pitch               = 0.0
        self.yaw                 = 0.0
        self.armed               = False
        self.mode                = 'UNKNOWN'
        self.rangefinder         = -1.0
        self.rangefinder_updated = 0.0

    def update(self, **kw):
        with self._lock:
            for k, v in kw.items():
                if hasattr(self, k):
                    setattr(self, k, v)

    def get_battery(self):
        with self._lock: return self.battery
    def get_attitude(self):
        with self._lock: return self.roll, self.pitch
    def get_yaw(self):
        with self._lock: return self.yaw
    def get_rangefinder(self):
        with self._lock:
            if time.time() - self.rangefinder_updated > 1.0:
                return -1.0
            return self.rangefinder
    def is_armed(self):
        with self._lock: return self.armed
    def get_mode(self):
        with self._lock: return self.mode

#  MAV READER THREAD
class MAVReader(threading.Thread):
    def __init__(self, mav, state):
        super().__init__(daemon=True, name='MAVLink')
        self.mav     = mav
        self.state   = state
        self.running = True
        self.count   = 0

    def run(self):
        log.info("[MAV] Reader started")
        while self.running:
            try:
                msg = self.mav.recv_match(blocking=True, timeout=0.5)
                if msg is None: continue
                self.count += 1
                t = msg.get_type()
                if t == 'HEARTBEAT':
                    self.state.update(
                        armed=bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED),
                        mode=self.mav.flightmode)
                elif t == 'SYS_STATUS':
                    if msg.battery_remaining >= 0:
                        self.state.update( battery=float(msg.battery_remaining), voltage=float(msg.voltage_battery)/1000.0)
                elif t == 'BATTERY_STATUS':
                    if msg.battery_remaining >= 0:
                        self.state.update(battery=float(msg.battery_remaining))
                elif t == 'ATTITUDE':
                    self.state.update( roll=math.degrees(msg.roll), pitch=math.degrees(msg.pitch), yaw=math.degrees(msg.yaw))
                elif t == 'DISTANCE_SENSOR':
                    dist = float(msg.current_distance) / 100.0
                    if 0.05 <= dist <= 40.0:
                        self.state.update( rangefinder=dist, rangefinder_updated=time.time())
            except Exception as e:
                log.warning(f"[MAV] Reader: {e}")
                time.sleep(0.05)

    def stop(self):
        self.running = False

#  CAMERA MANAGER
class CameraManager:
    def __init__(self, index=0):
        self.index        = index
        self.frame        = None
        self.lock         = threading.Lock()
        self.running      = False
        self.clients      = set()
        self.clients_lock = threading.Lock()

    def start(self):
        self.running = True
        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._ws_thread,    daemon=True).start()
        log.info(f"[CAM] Started  {CAM_W}x{CAM_H}  ws:{CAM_WS_PORT}")

    def _capture_loop(self):
        cap = cv2.VideoCapture(self.index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
        if not cap.isOpened():
            log.error(f"[CAM] Cannot open camera {self.index}"); return
        log.info(f"[CAM] Camera {self.index} opened")
        interval = 1.0 / CAM_FPS
        while self.running:
            t0 = time.time()
            ret, frame = cap.read()
            if ret:
                with self.lock:
                    self.frame = frame.copy()
            wait = interval - (time.time() - t0)
            if wait > 0: time.sleep(wait)
        cap.release()

    def get_frame(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def _ws_thread(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(self._ws_server())

    async def _ws_server(self):
        async def handler(ws):
            with self.clients_lock: self.clients.add(ws)
            try:    await ws.wait_closed()
            finally:
                with self.clients_lock: self.clients.discard(ws)
        await websockets.serve(handler, '0.0.0.0', CAM_WS_PORT)
        asyncio.ensure_future(self._broadcast_loop())
        await asyncio.Future()

    async def _broadcast_loop(self):
        interval = 1.0 / CAM_FPS
        while self.running:
            await asyncio.sleep(interval)
            frame = self.get_frame()
            if frame is None: continue
            with self.clients_lock:
                if not self.clients: continue
                snap = set(self.clients)
            _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, CAM_QUALITY])
            payload = 'CAM:' + base64.b64encode(buf).decode('ascii')
            dead = set()
            for ws in snap:
                try:    await ws.send(payload)
                except: dead.add(ws)
            with self.clients_lock: self.clients -= dead

    def stop(self):
        self.running = False

#  MAV BROADCASTER (WebSocket -- GCS dashboard)
class MAVBroadcaster:
    def __init__(self, mav_state):
        self.state        = mav_state
        self.clients      = set()
        self.clients_lock = threading.Lock()
        self.running      = False
        self.extra        = {}
        self.extra_lock   = threading.Lock()

    def set_extra(self, **kw):
        with self.extra_lock:
            self.extra.update(kw)

    def start(self):
        self.running = True
        threading.Thread(target=self._ws_thread, daemon=True).start()
        log.info(f"[MAV-WS] Started on port {MAV_WS_PORT}")

    def _ws_thread(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(self._ws_server())

    async def _ws_server(self):
        async def handler(ws):
            with self.clients_lock: self.clients.add(ws)
            log.info(f"[MAV-WS] Client: {ws.remote_address}")
            try:
                async for msg in ws:
                    try:
                        d = json.loads(msg)
                        log.info(f"[MAV-WS] CMD: {d.get('cmd','?')}")
                    except Exception: pass
            finally:
                with self.clients_lock: self.clients.discard(ws)
        await websockets.serve(handler, '0.0.0.0', MAV_WS_PORT)
        asyncio.ensure_future(self._broadcast_loop())
        await asyncio.Future()

    async def _broadcast_loop(self):
        s = self.state
        while self.running:
            await asyncio.sleep(0.1)
            with self.extra_lock:
                ex = dict(self.extra)
            payload = json.dumps({
                'type':       'pixhawk',
                'armed':      s.is_armed(),
                'mode':       s.get_mode(),
                'batt_pct':   s.get_battery(),
                'voltage':    s.voltage,
                'current':    0.0,
                'roll':       s.get_attitude()[0],
                'pitch':      s.get_attitude()[1],
                'rssi':       0,
                'ekf_ok':     True,
                'lidar_dist': s.get_rangefinder(),
                **ex                    
            })
            with self.clients_lock:
                if not self.clients: continue
                snap = set(self.clients)
            dead = set()
            for ws in snap:
                try:    await ws.send(payload)
                except: dead.add(ws)
            with self.clients_lock: self.clients -= dead

    def stop(self):
        self.running = False

#  VISUAL ODOMETRY
class VO:
    def __init__(self, K, map1, map2):
        self.K    = K
        self.map1 = map1
        self.map2 = map2
        self.fx   = float(K[0, 0])

        self.orb = cv2.ORB_create(  nfeatures=ORB_FEATURES, scaleFactor=1.2, nlevels=8, edgeThreshold=15, fastThreshold=8)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self._lock      = threading.Lock()
        self.x = self.y = 0.0
        self.yaw_offset = 0.0
        self.vx = self.vy = 0.0
        self.z    = 1.0
        self.conf = 1.0
        self.features = self.matches = 0
        self.fps      = 0.0
        self.dist     = 0.0
        self.frames   = 0
        self.trail: List[Tuple[float, float]] = [(0.0, 0.0)]

        self._prev_proc = None
        self._prev_kp   = None
        self._prev_des  = None
        self._init      = False

    #ArUco anchor: correct VO drift with known position 
    def anchor(self, world_x: float, world_y: float):
        with self._lock:
            self.x = world_x
            self.y = world_y
        log.info(f"[VO] Anchored to ({world_x:+.3f}, {world_y:+.3f})")

    def get_pos(self):
        with self._lock:
            return self.x, self.y

    def _undistort_gray(self, gray):
        return cv2.remap(gray, self.map1, self.map2, cv2.INTER_LINEAR)

    def _center_mask(self, h, w):
        mask = np.zeros((h, w), dtype=np.uint8)
        mx = int(w * CENTER_CROP)
        my = int(h * CENTER_CROP)
        mask[my:h-my, mx:w-mx] = 255
        return mask

    def _process_gray(self, gray):
        mean = max(float(np.mean(gray)), 1.0)
        g    = float(np.clip(np.log(128.0)/np.log(mean), 0.6, 1.8))
        lut  = np.array([((i/255.0)**(1.0/g))*255
                          for i in range(256)], dtype=np.uint8)
        out  = cv2.LUT(gray, lut)
        if np.std(out) < 35:
            cl  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            out = cl.apply(out)
        out  = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
        blur = cv2.GaussianBlur(out, (3, 3), 0)
        lap  = cv2.Laplacian(blur, cv2.CV_8U, ksize=3)
        return cv2.addWeighted(out, 0.7, lap, 0.3, 0)

    def _optical_flow(self, p1, p2, kp):
        if not kp or len(kp) < 10: return 0.0
        pts = np.float32([k.pt for k in kp[:200]]).reshape(-1, 1, 2)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(
            p1, p2, pts, None, winSize=(15, 15), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        if st is None: return 0.0
        gp = pts[st == 1]; gc = nxt[st == 1]
        return float(np.mean(np.linalg.norm(gc - gp, axis=1))) if len(gp) >= 5 else 0.0

    def process(self, frame, altitude=None, pixhawk_yaw=0.0):
        t0 = time.time()
        if altitude is not None:
            with self._lock: self.z = float(altitude)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = self._undistort_gray(gray)
        proc = self._process_gray(gray)

        h, w = proc.shape
        mask = self._center_mask(h, w)
        kp, des = self.orb.detectAndCompute(proc, mask)
        if kp:
            kp = sorted(kp, key=lambda k: k.response, reverse=True)[:300]
            kp, des = self.orb.compute(proc, kp)

        with self._lock:
            self.features = len(kp) if kp else 0
            self.frames  += 1

        if not self._init:
            self._prev_proc = proc
            self._prev_kp   = kp
            self._prev_des  = des
            self._init      = True
            return self._state()

        # Match
        good = []
        if des is not None and self._prev_des is not None:
            if len(des) >= 2 and len(self._prev_des) >= 2:
                try:
                    raw = self.matcher.knnMatch(self._prev_des, des, k=2)
                    good = [a for m in raw if len(m) == 2
                            for a, b in [m] if a.distance < MATCH_RATIO * b.distance]
                except cv2.error:
                    good = []

        with self._lock: self.matches = len(good)

        if len(good) >= 8:
            p1 = np.float32([self._prev_kp[m.queryIdx].pt for m in good])
            p2 = np.float32([kp[m.trainIdx].pt            for m in good])
            try:
                E, mask_e = cv2.findEssentialMat(
                    p1, p2, self.K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
                if E is not None:
                    inliers = int(mask_e.sum()) if mask_e is not None else 0
                    if inliers >= 5:
                        _, R, t, _ = cv2.recoverPose(E, p1, p2, self.K, mask=mask_e)
                        pd = self._optical_flow(self._prev_proc, proc, self._prev_kp)
                        if pd > 0.2:
                            with self._lock:
                                z  = self.z
                                yw = pixhawk_yaw
                            scale = (z / self.fx) * pd * VO_SCALE
                            cy = np.cos(yw); sy = np.sin(yw)
                            rdx = scale * (cy * t[0][0] - sy * t[2][0])
                            rdy = scale * (sy * t[0][0] + cy * t[2][0])
                            with self._lock:
                                fps_used = max(self.fps, 1.0)
                                dx = VO_ALPHA * rdx + (1 - VO_ALPHA) * (self.vx / fps_used)
                                dy = VO_ALPHA * rdy + (1 - VO_ALPHA) * (self.vy / fps_used)
                                self.vx = dx * fps_used
                                self.vy = dy * fps_used
                                spd = np.hypot(self.vx, self.vy)
                                if spd > VO_MAX_SPEED:
                                    self.vx *= VO_MAX_SPEED / spd
                                    self.vy *= VO_MAX_SPEED / spd
                                    dx = self.vx / fps_used
                                    dy = self.vy / fps_used
                                self.x    += dx
                                self.y    += dy
                                self.dist += np.hypot(dx, dy)
                                self.trail.append((self.x, self.y))
                                if len(self.trail) > TRAIL_LEN:
                                    self.trail.pop(0)
                        c = min(1.0, inliers / 50.0)
                        with self._lock:
                            self.conf = 0.7 * self.conf + 0.3 * c
            except cv2.error:
                pass

        elapsed = max(time.time() - t0, 1e-6)
        with self._lock:
            self.fps = 0.9 * self.fps + 0.1 / elapsed

        self._prev_proc = proc
        self._prev_kp   = kp
        self._prev_des  = des
        return self._state()

    def _state(self):
        with self._lock:
            return dict(x=self.x, y=self.y, z=self.z,
                        vx=self.vx, vy=self.vy, conf=self.conf,
                        features=self.features, matches=self.matches,
                        fps=self.fps, dist=self.dist, frames=self.frames)

    def reset(self):
        with self._lock:
            self.x = self.y = 0.0
            self.vx = self.vy = 0.0
            self.dist = 0.0
            self.conf = 1.0
            self.trail = [(0.0, 0.0)]
        log.info("[VO] Reset to origin")

#  LBP TEXTURE
def compute_lbp(gray: np.ndarray) -> np.ndarray:
    h, w  = gray.shape
    lbp   = np.zeros((h, w), dtype=np.uint8)
    pts   = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    for bit, (dy, dx) in enumerate(pts):
        y1=max(0,dy);  y2=min(h,h+dy)
        x1=max(0,dx);  x2=min(w,w+dx)
        sy1=max(0,-dy); sy2=min(h,h-dy)
        sx1=max(0,-dx); sx2=min(w,w-dx)
        lbp[sy1:sy2, sx1:sx2] += (
            (gray[y1:y2, x1:x2] >= gray[sy1:sy2, sx1:sx2]).astype(np.uint8) << bit)
    hist, _ = np.histogram(lbp.ravel(), bins=16, range=(0, 256))
    hist    = hist.astype(np.float32)
    hist   /= (hist.sum() + 1e-6)
    return hist

#  SEED LIBRARY
class SeedLibrary:
    def __init__(self):
        self.seeds = []
        self._orb  = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8, fastThreshold=6)
        os.makedirs(SEEDS_DIR, exist_ok=True)

    def load(self) -> int:
        self.seeds = []
        exts  = ('.jpg', '.jpeg', '.png', '.bmp')
        files = sorted([f for f in os.listdir(SEEDS_DIR)
                        if f.lower().endswith(exts)])
        if not files:
            log.warning(f"[SEED] No seed images in {SEEDS_DIR}/")
            return 0
        for i, fn in enumerate(files):
            path = os.path.join(SEEDS_DIR, fn)
            img  = cv2.imread(path)
            if img is None: continue
            seed = self._prepare(i, fn, img)
            self.seeds.append(seed)
            log.info(f"[SEED] {i+1}: {fn}  kp={len(seed['kp'])}")
        log.info(f"[SEED] {len(self.seeds)} seeds loaded")
        return len(self.seeds)

    def _prepare(self, idx, name, img):
        proc    = cv2.resize(img, (128, 128))
        gray    = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        kp, des = self._orb.detectAndCompute(gray_eq, None)
        hists   = []
        for ch in range(3):
            h = cv2.calcHist([proc], [ch], None, [32], [0, 256])
            cv2.normalize(h, h, 0, 1, cv2.NORM_MINMAX)
            hists.append(h)
        lbp = compute_lbp(cv2.resize(gray, (128, 128)))
        return dict(idx=idx, name=name, img=img, proc=proc,
                    gray=gray, gray_eq=gray_eq,
                    kp=kp if kp else [], des=des,
                    hists=hists, lbp=lbp)

#  PATTERN DETECTOR
@dataclass
class Detection:
    seed_id:    int
    seed_name:  str
    confidence: float
    x_pixel:    int
    y_pixel:    int
    world_x:    float   
    world_y:    float
    timestamp:  float
    frame:      Optional[np.ndarray] = None

class PatternDetector:
    def __init__(self, library: SeedLibrary):
        self.lib   = library
        self._orb  = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8, fastThreshold=6)
        self._bf   = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.all_detections: List[Detection] = []
        self._consec     = {}
        self.frame_count = 0
        self.last_scores = {}
        os.makedirs(RESULTS_DIR, exist_ok=True)

    def detect(self, proc_frame: np.ndarray,
               world_x: float, world_y: float) -> Optional[Detection]:
        if not self.lib.seeds: return None
        self.frame_count += 1

        gray    = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        kp_f, des_f = self._orb.detectAndCompute(gray, None)

        best_conf = 0.0; best_seed = -1
        best_loc  = (PROC_W//2, PROC_H//2)
        best_scores = {}

        for seed in self.lib.seeds:
            conf, loc, scores = self._score(
                proc_frame, gray, gray_eq, kp_f, des_f, seed)
            if conf > best_conf:
                best_conf = conf; best_seed = seed['idx']
                best_loc = loc;   best_scores = scores

        self.last_scores = best_scores

        if best_seed < 0:
            self._consec = {}; return None

        self._consec[best_seed] = self._consec.get(best_seed, 0) + 1
        for k in list(self._consec.keys()):
            if k != best_seed: self._consec[k] = 0

        confirmed = (best_conf >= CONF_THRESHOLD and
                     self._consec[best_seed] >= CONFIRM_FRAMES)
        if confirmed:
            seed_name = self.lib.seeds[best_seed]['name']
            # Suppress duplicate detection within 10s
            recent = [d for d in self.all_detections
                      if d.seed_id == best_seed
                      and time.time() - d.timestamp < 10.0]
            if not recent:
                det = Detection(
                    seed_id=best_seed, seed_name=seed_name,
                    confidence=best_conf,
                    x_pixel=best_loc[0], y_pixel=best_loc[1],
                    world_x=world_x, world_y=world_y,
                    timestamp=time.time(),
                    frame=proc_frame.copy())
                self.all_detections.append(det)
                self._save(det)
                log.info(f"[PAT] SEED FOUND! {seed_name} "
                         f"conf={best_conf:.2f} "
                         f"world=({world_x:.2f}, {world_y:.2f})")
                return det
        return None

    def _score_orb_homo(self, gray_frame, kp_f, des_f, seed):
        loc = (PROC_W//2, PROC_H//2)
        if (seed['des'] is None or des_f is None or
                len(seed['kp']) < 4 or len(kp_f) < 4):
            return 0.0, loc
        try:
            raw  = self._bf.knnMatch(seed['des'], des_f, k=2)
            good = [m for pair in raw if len(pair) == 2
                    for m, n in [pair] if m.distance < 0.75 * n.distance]
            if len(good) < MIN_GOOD_MATCHES:
                return min(0.3, len(good)/40.0), loc
            src = np.float32([seed['kp'][m.queryIdx].pt for m in good]).reshape(-1,1,2)
            dst = np.float32([kp_f[m.trainIdx].pt       for m in good]).reshape(-1,1,2)
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, HOMO_THR)
            if H is None or mask is None:
                return min(0.25, len(good)/40.0), loc
            inliers      = int(mask.sum())
            inlier_ratio = inliers / max(len(good), 1)
            if inlier_ratio < MIN_INLIER_RATIO: return 0.1, loc
            sh, sw = seed['gray'].shape
            c   = np.float32([[sw/2, sh/2]]).reshape(-1,1,2)
            prj = cv2.perspectiveTransform(c, H)
            if prj is not None:
                px, py = int(prj[0][0][0]), int(prj[0][0][1])
                if 0 <= px < PROC_W and 0 <= py < PROC_H:
                    loc = (px, py)
            score = min(1.0, inlier_ratio * min(1.0, inliers/20.0) * 2.0)
            return float(score), loc
        except Exception:
            return 0.0, loc

    def _score_hist(self, frame, seed):
        scores = []
        for ch in range(3):
            h2 = cv2.calcHist([frame], [ch], None, [32], [0, 256])
            cv2.normalize(h2, h2, 0, 1, cv2.NORM_MINMAX)
            s = cv2.compareHist(seed['hists'][ch], h2, cv2.HISTCMP_CORREL)
            scores.append(max(0.0, float(s)))
        return float(np.mean(scores))

    def _score_lbp(self, gray, seed):
        try:
            g128  = cv2.resize(gray, (128, 128))
            lbp2  = compute_lbp(g128)
            chi2  = float(np.sum((seed['lbp'] - lbp2)**2 /
                                 (seed['lbp'] + lbp2 + 1e-8)))
            return float(np.exp(-chi2 * 2.0))
        except Exception:
            return 0.0

    def _score(self, frame, gray, gray_eq, kp_f, des_f, seed):
        s_orb, loc = self._score_orb_homo(gray, kp_f, des_f, seed)
        s_hist     = self._score_hist(frame, seed)
        s_lbp      = self._score_lbp(gray, seed)
        conf = s_orb * W_ORB_HOMO + s_hist * W_HIST + s_lbp * W_LBP
        scores = dict(orb_homo=round(s_orb,3),
                      hist=round(s_hist,3),
                      lbp=round(s_lbp,3),
                      total=round(conf,3))
        return float(conf), loc, scores

    def _save(self, det: Detection):
        if det.frame is None: return
        fn = (f"{RESULTS_DIR}/seed{det.seed_id+1}_"
              f"conf{det.confidence:.2f}_{int(det.timestamp)}.jpg")
        cv2.imwrite(fn, det.frame)
        log.info(f"[PAT] Saved: {fn}")

    def all_found(self, n_seeds):
        found_ids = {d.seed_id for d in self.all_detections}
        return len(found_ids) >= n_seeds

    def get_summary(self):
        return [{'seed_id': d.seed_id+1, 'seed_name': d.seed_name,
                 'confidence': round(d.confidence, 3),
                 'world_x': round(d.world_x, 3),
                 'world_y': round(d.world_y, 3)}
                for d in self.all_detections]

#  ARUCO ALIGNMENT (returns offset + RC corrections)

_last_roll  = RC_ROLL_N
_last_pitch = RC_PITCH_N

def clamp(val, lo, hi):
    return max(lo, min(hi, int(val)))

def get_aruco_correction(frame):
    global _last_roll, _last_pitch
    corners, ids, _ = ARUCO_DETECT.detectMarkers(frame)
    if ids is None:
        _last_roll  = RC_ROLL_N
        _last_pitch = RC_PITCH_N
        # marker_detected=False — offsets meaningless
        return RC_ROLL_N, RC_PITCH_N, 0.0, 0.0, False, None, False

    image_pts = corners[0][0].astype(np.float32)
    ok, rvec, tvec = cv2.solvePnP(
        OBJ_PTS, image_pts, K_CAM, D_CAM, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return RC_ROLL_N, RC_PITCH_N, 0.0, 0.0, False, None, False

    offset_x = float(tvec[0, 0])
    offset_y = float(tvec[1, 0])
    offset_z = float(tvec[2, 0])

    # Deadband — zero out tiny offsets for correction math only
    corr_x = 0.0 if abs(offset_x) < 0.05 else offset_x
    corr_y = 0.0 if abs(offset_y) < 0.05 else offset_y

    angle_x = math.atan2(corr_x, offset_z)
    angle_y = math.atan2(corr_y, offset_z)

    roll_c  = clamp(RC_ROLL_N  + SIGN_ROLL  * KP_ANGLE * angle_x,
                    RC_ROLL_N  - MAX_CORR, RC_ROLL_N  + MAX_CORR)
    pitch_c = clamp(RC_PITCH_N + SIGN_PITCH * KP_ANGLE * angle_y,
                    RC_PITCH_N - MAX_CORR, RC_PITCH_N + MAX_CORR)

    roll_c  = int(np.clip(roll_c,  _last_roll  - 3, _last_roll  + 3))
    pitch_c = int(np.clip(pitch_c, _last_pitch - 3, _last_pitch + 3))

    centered = (abs(offset_x) < ALIGN_TOL and abs(offset_y) < ALIGN_TOL)
    _last_roll  = roll_c
    _last_pitch = pitch_c

    # Draw overlay
    vis = frame.copy()
    cv2.aruco.drawDetectedMarkers(vis, corners, ids)
    cx_img = int(image_pts[:, 0].mean())
    cy_img = int(image_pts[:, 1].mean())
    cv2.circle(vis, (cx_img, cy_img), 6, (0, 255, 0), -1)
    cv2.line(vis, (CAM_W//2, CAM_H//2), (cx_img, cy_img), (0, 165, 255), 2)
    cv2.putText(vis, f"cx:{offset_x:+.3f}m  cy:{offset_y:+.3f}m",
                (cx_img + 10, cy_img - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(vis, "ALIGNED" if centered else "ALIGNING",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 255, 0) if centered else (0, 100, 255), 2)

    # Return raw offsets (not deadbanded) so caller has full info
    # marker_detected=True always when ids is not None
    return roll_c, pitch_c, offset_x, offset_y, centered, vis, True

#  MAVLink HELPERS
def connect_pixhawk(port, baud):
    log.info(f"[MAV] Connecting: {port} @ {baud}...")
    mav = mavutil.mavlink_connection(port, baud=baud, source_system=255)
    mav.wait_heartbeat(timeout=30)
    log.info("[MAV] Pixhawk connected!")
    return mav

def request_streams(mav):
    for sid in range(8):
        mav.mav.request_data_stream_send(
            mav.target_system, mav.target_component, sid, 20, 1)
        time.sleep(0.05)
    log.info("[MAV] Streams requested")

def set_mode(mav, mode) -> bool:
    mid = mav.mode_mapping().get(mode.upper())
    if mid is None:
        log.error(f"[MAV] Mode not found: {mode}"); return False
    mav.mav.set_mode_send( mav.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mid)
    time.sleep(1)
    log.info(f"[MAV] Mode: {mode}")
    return True

def arm(mav, mav_state) -> bool:
    log.info("[MAV] Sending ARM...")
    for i in range(3):
        mav.mav.command_long_send( mav.target_system, mav.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            0, 1, 21196, 0, 0, 0, 0, 0)
        time.sleep(0.5)
    deadline = time.time() + 15
    while time.time() < deadline:
        if mav_state.is_armed():
            log.info("[MAV] ARMED!"); return True
        time.sleep(0.2)
    log.error("[MAV] Arm failed!"); return False

def rc_release(mav):
    for _ in range(3):
        mav.mav.rc_channels_override_send( mav.target_system, mav.target_component, 0, 0, 0, 0, 0, 0, 0, 0)
        time.sleep(0.1)

def disarm(mav):
    rc_release(mav); time.sleep(0.1)
    mav.mav.command_long_send( mav.target_system, mav.target_component, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,0, 0, 0, 0, 0, 0, 0, 0)
    log.info("[MAV] Disarmed")

def rc_thr(mav, thr):
    mav.mav.rc_channels_override_send( mav.target_system, mav.target_component, 65535, 65535, int(thr), 65535, 65535, 65535, 65535, 65535)

def rc_rpy(mav, roll, pitch, yaw=None):
    y = int(yaw) if yaw is not None else RC_YAW_N
    mav.mav.rc_channels_override_send( mav.target_system, mav.target_component, int(roll), int(pitch), RC_THR_N, y, 0, 0, 0, 0)

def send_velocity_ned(mav, vx_world, vy_world, vz=0.0, yaw_origin=0.0, current_yaw=0.0):
   
    # Relative yaw drift from arm heading
    relative_yaw = current_yaw - yaw_origin

    # Rotate world velocity into body frame
    vx_body =  vx_world * math.cos(relative_yaw) + vy_world * math.sin(relative_yaw)
    vy_body = -vx_world * math.sin(relative_yaw) + vy_world * math.cos(relative_yaw)

    mav.mav.set_position_target_local_ned_send(
        0,                          
        mav.target_system,
        mav.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
        0b0000111111000111,         # ignore position + accel, use velocity
        0, 0, 0,                    # x, y, z position (ignored)
        vx_body, vy_body, vz,       # rotated body-frame velocity
        0, 0, 0,                    # ax, ay, az accel (ignored)
        0, 0)                       # yaw, yaw_rate (ignored)

def hover_in_place(mav, yaw_origin=0.0, current_yaw=0.0):
    send_velocity_ned(mav, 0.0, 0.0, 0.0, yaw_origin, current_yaw)

#  SURVEY PATH GENERATOR
def build_survey_waypoints() -> List[Tuple[float, float]]:
    
    wps = []
    for i, y in enumerate(STRIP_YS):
        if i % 2 == 0:          # even strips → forward
            wps.append((0.0,    y))
            wps.append((ARENA_X, y))
        else:                    # odd strips → backward
            wps.append((ARENA_X, y))
            wps.append((0.0,    y))
    return wps

#  CONFIG — ALT_HOLD NAVIGATION

# ArUco alignment
KP_ARUCO       = 60     # PWM per radian — ArUco angle correction
MAX_ARUCO_CORR = 25     # max PWM deviation from neutral during alignment
ARUCO_RATE     = 3      # max PWM change per frame (gentle ramp)
ALIGN_TOL_M    = 0.10   # metres — centred when offset < this
ALIGN_CONSEC   = 15     # consecutive centred frames to confirm alignment
ALIGN_TIMEOUT  = 30     # seconds total alignment window
DRIFTBACK_DUR  = 30.0   # seconds to apply reverse correction when ArUco lost

# VO navigation
KP_NAV         = 30     # PWM per metre of VO position error
MAX_NAV_CORR   = 150    # max PWM deviation from neutral during navigation
NAV_RATE       = 2      # max PWM change per frame (gentle ramp)
ARRIVE_THRESH  = 0.30   # metres — waypoint reached
NAV_HZ         = 20     # navigation loop rate Hz

#  RC HELPER — ALT_HOLD full override

def rc_althold(mav, roll, pitch, yaw=None):
    y = int(yaw) if yaw is not None else RC_YAW_N
    mav.mav.rc_channels_override_send( mav.target_system, mav.target_component, int(roll), int(pitch), RC_THR_N, y, 0, 0, 0, 0)

def rc_neutral(mav):
    mav.mav.rc_channels_override_send( mav.target_system, mav.target_component,  RC_ROLL_N, RC_PITCH_N, RC_THR_N, RC_YAW_N, 0, 0, 0, 0)

#  MAIN PIPELINE

def run_pipeline(mav, mav_state, cam, vo, detector, broadcaster):

    n_seeds   = len(detector.lib.seeds)
    waypoints = build_survey_waypoints()

    log.info("\n" + "═"*60)
    log.info("  ASCEND FULL PIPELINE — IRoC-U 2026  [ALT_HOLD]")
    log.info("═"*60)
    log.info(f"  Arena         : {ARENA_X}m × {ARENA_Y}m")
    log.info(f"  Survey alt    : {TARGET_HEIGHT}m")
    log.info(f"  Survey speed  : {SURVEY_SPEED*100:.0f} cm/s")
    log.info(f"  Seeds to find : {n_seeds}")
    log.info(f"  KP_ARUCO={KP_ARUCO}  KP_NAV={KP_NAV}")
    log.info(f"  Calibration   : {'LOADED ✓' if MAP1 is not None else 'HARDCODED'}")
    log.info("  RC transmitter ON, throttle CENTER")
    log.info("  Ctrl+C = Emergency LAND")
    log.info("═"*60 + "\n")

    # Pre-flight 
    log.info("[PF] Pre-flight checks...")
    time.sleep(2)
    h    = mav_state.get_rangefinder()
    batt = mav_state.get_battery()
    log.info(f"  Rangefinder : {h:.3f}m")
    log.info(f"  Battery     : {batt:.0f}%")
    log.info(f"  Mode        : {mav_state.get_mode()}")
    if h < 0:
        log.error("Rangefinder not reading!"); return
    if batt < MIN_BATTERY:
        log.error("Battery too low!"); return

    if input("\nType YES to start mission: ").strip() != 'YES':
        log.info("Aborted."); return

    current_thr = THR_START

    # Shared gentle-ramp state 

    _cur_roll  = RC_ROLL_N
    _cur_pitch = RC_PITCH_N

    def ramp_rc(cur, target, max_step):
        diff = target - cur
        step = max(min(diff, max_step), -max_step)
        return cur + step

    try:
        #  PHASE 1 : TAKEOFF  (STABILIZE -- ramp -- ALT_HOLD)
        broadcaster.set_extra(phase='TAKEOFF')
        log.info("\n" + "─"*50)
        log.info("PHASE 1: TAKEOFF  [STABILIZE → ALT_HOLD]")
        log.info("─"*50)

        set_mode(mav, 'STABILIZE')
        time.sleep(0.5)
        if not arm(mav, mav_state):
            log.error("Arm failed!"); return
        time.sleep(1.5)

        # Throttle ramp
        current_thr = THR_START
        deadline    = time.time() + CLIMB_TIMEOUT
        reached     = False

        while time.time() < deadline and current_thr <= THR_MAX:
            rc_thr(mav, current_thr)
            h    = mav_state.get_rangefinder()
            batt = mav_state.get_battery()

            if   h < 0 or h < STAGE_1_END: step = STEP_1; stage = 'FAST'
            elif h < STAGE_2_END:           step = STEP_2; stage = 'MED '
            else:                           step = STEP_3; stage = 'SLOW'

            log.info(f"  [{stage}] THR:{current_thr}  h:{h:.3f}m  Batt:{batt:.0f}%")

            if current_thr > 1650 and h > 0 and h < 0.20:
                log.error(f"SAFETY STOP! THR={current_thr} h={h:.3f}m")
                rc_release(mav); disarm(mav); return

            if h > 0 and h >= TARGET_HEIGHT:
                log.info(f"  TARGET REACHED!  h:{h:.3f}m")
                reached = True; break

            current_thr += step
            time.sleep(1.0 / RAMP_HZ)

        if not reached:
            log.error("Could not reach target height!")
            rc_release(mav); disarm(mav); return

        # Switch to ALT_HOLD
        log.info("[PH1] Switching to ALT_HOLD...")
        set_mode(mav, 'ALT_HOLD')
        alt_ok = False
        t_end  = time.time() + 5
        while time.time() < t_end:
            rc_thr(mav, current_thr)   # hold throttle during confirm
            if mav_state.get_mode().upper() == 'ALT_HOLD':
                alt_ok = True; break
            time.sleep(0.1)
        if not alt_ok:
            raise RuntimeError("ALT_HOLD not engaged")

        # Hold current throttle 0.5s then hand to ALT_HOLD neutral
        t_end = time.time() + 0.5
        while time.time() < t_end:
            rc_thr(mav, current_thr); time.sleep(0.05)

        # Switch to neutral — ALT_HOLD manages altitude from here
        rc_neutral(mav)
        _cur_roll  = RC_ROLL_N
        _cur_pitch = RC_PITCH_N
        log.info(f"[PH1] ALT_HOLD engaged  h={mav_state.get_rangefinder():.2f}m")
        time.sleep(1.5)   # settle

        #  PHASE 2 : ARUCO ALIGNMENT
        broadcaster.set_extra(phase='ALIGN_BASE')
        log.info("\n" + "─"*50)
        log.info("PHASE 2: ARUCO ALIGNMENT  [ALT_HOLD RC override]")
        log.info(f"  KP_ARUCO={KP_ARUCO}  MAX_CORR={MAX_ARUCO_CORR}  "
                 f"RATE={ARUCO_RATE}PWM/frame")
        log.info(f"  Drift-back duration: {DRIFTBACK_DUR:.0f}s")
        log.info("─"*50)

        aligned_count    = 0
        align_start      = time.time()
        last_log         = 0.0

        # Drift-back state
        last_seen_ox     = 0.0   # last known X offset when marker was visible
        last_seen_oy     = 0.0   # last known Y offset when marker was visible
        last_seen_time   = 0.0   # when marker was last visible
        driftback_active = False

        # Gentle ramp state for alignment
        _cur_roll  = RC_ROLL_N
        _cur_pitch = RC_PITCH_N

        while time.time() - align_start < ALIGN_TIMEOUT:
            now   = time.time()
            frame = cam.get_frame()

            if frame is None:
                rc_neutral(mav)
                time.sleep(0.05); continue

            roll_c, pitch_c, ox, oy, centered, vis, marker_detected = get_aruco_correction(frame)

            if marker_detected:
                # Marker visible: angle-based correction 
                driftback_active = False
                last_seen_ox     = ox
                last_seen_oy     = oy
                last_seen_time   = now

                # Gently ramp toward computed correction
                _cur_roll  = ramp_rc(_cur_roll,  roll_c,  ARUCO_RATE)
                _cur_pitch = ramp_rc(_cur_pitch, pitch_c, ARUCO_RATE)
                rc_althold(mav, _cur_roll, _cur_pitch)

                aligned_count = aligned_count + 1 if centered else 0

                if aligned_count >= ALIGN_CONSEC:
                    vo.anchor(0.0, 0.0)
                    log.info(f"[PH2] ALIGNED ✓  "
                             f"offset=({ox:+.3f}, {oy:+.3f})  "
                             f"consec={aligned_count}")
                    break

            else:
                #  Marker lost
                aligned_count = 0
                elapsed_since = now - last_seen_time

                if last_seen_time > 0 and elapsed_since < DRIFTBACK_DUR:
                    # Gentle reverse: push opposite to last known offset
                    # This nudges the drone back toward where it last saw marker
                    if not driftback_active:
                        driftback_active = True
                        log.info(f"[PH2] Marker lost — drift-back active  "
                                 f"last=({last_seen_ox:+.2f}, {last_seen_oy:+.2f})")

                    # Reverse direction: if ox was negative (marker left of center)
                    # → roll right to move left, back into frame
                    # Use a small fixed gentle correction
                    DRIFTBACK_CORR = 8   # gentle PWM nudge
                    roll_db  = RC_ROLL_N  - SIGN_ROLL  * int(
                        math.copysign(DRIFTBACK_CORR, last_seen_ox))
                    pitch_db = RC_PITCH_N - SIGN_PITCH * int(
                        math.copysign(DRIFTBACK_CORR, last_seen_oy))

                    _cur_roll  = ramp_rc(_cur_roll,  roll_db,  ARUCO_RATE)
                    _cur_pitch = ramp_rc(_cur_pitch, pitch_db, ARUCO_RATE)
                    rc_althold(mav, _cur_roll, _cur_pitch)

                    if now - last_log > 3.0:
                        remaining = DRIFTBACK_DUR - elapsed_since
                        log.info(f"  [DRIFTBACK] nudging back  "
                                 f"roll={_cur_roll}  pitch={_cur_pitch}  "
                                 f"remaining={remaining:.0f}s")
                        last_log = now
                else:
                    # Drift-back expired or never seen — hold neutral
                    driftback_active = False
                    _cur_roll  = ramp_rc(_cur_roll,  RC_ROLL_N,  ARUCO_RATE)
                    _cur_pitch = ramp_rc(_cur_pitch, RC_PITCH_N, ARUCO_RATE)
                    rc_althold(mav, _cur_roll, _cur_pitch)

                    if now - last_log > 3.0:
                        log.info("  [PH2] Marker not visible — holding neutral")
                        last_log = now

            if marker_detected and now - last_log > 2.0:
                log.info(f"  [ARUCO] offset=({ox:+.3f}, {oy:+.3f})  "
                         f"centered={centered}  "
                         f"consec={aligned_count}/{ALIGN_CONSEC}  "
                         f"roll={_cur_roll}  pitch={_cur_pitch}")
                last_log = now

            time.sleep(1.0 / NAV_HZ)

        # Back to neutral after alignment
        rc_neutral(mav)
        _cur_roll  = RC_ROLL_N
        _cur_pitch = RC_PITCH_N
        log.info("[PH2] Alignment complete — hovering neutral")
        time.sleep(1.0)

        #  PHASE 3 : SETTLE + STATUS LOG
        broadcaster.set_extra(phase='READY')
        log.info("\n" + "─"*50)
        log.info("PHASE 3: SETTLED — ready for survey")
        log.info(f"  h={mav_state.get_rangefinder():.2f}m  "
                 f"mode={mav_state.get_mode()}  "
                 f"batt={mav_state.get_battery():.0f}%")
        log.info("─"*50)
        rc_neutral(mav)
        time.sleep(1.0)

        #  PHASE 4 : SURVEY  (ALT_HOLD + VO navigation)
        broadcaster.set_extra(phase='SURVEY')
        log.info("\n" + "─"*50)
        log.info("PHASE 4: SURVEY — lawnmower 4 strips  [ALT_HOLD VO nav]")
        log.info(f"  Waypoints: {waypoints}")
        log.info(f"  KP_NAV={KP_NAV}  MAX_NAV_CORR={MAX_NAV_CORR}  "
                 f"RATE={NAV_RATE}PWM/frame")
        log.info("─"*50)

        vo.reset()
        vo.anchor(0.0, 0.0)

        # CSV logger
        ts       = time.strftime('%Y%m%d_%H%M%S')
        csv_fn   = f"survey_{ts}.csv"
        csv_f    = open(csv_fn, 'w', newline='')
        csv_wr   = csv.writer(csv_f)
        csv_wr.writerow(['time','vo_x','vo_y','alt',
                         'vo_conf','features','matches',
                         'roll_pwm','pitch_pwm',
                         'batt','mode','detections'])
        t_survey = time.time()

        # Navigation ramp state — persists across waypoints
        nav_roll  = RC_ROLL_N
        nav_pitch = RC_PITCH_N

        def fly_to_waypoint_althold(target_x: float, target_y: float) -> bool:
         
           
            nonlocal nav_roll, nav_pitch

            log.info(f"  → WP ({target_x:.1f}, {target_y:.1f})")
            t_wp  = time.time()
            # Timeout = generous 3× theoretical travel time
            WP_TIMEOUT = (math.hypot(ARENA_X, ARENA_Y) / SURVEY_SPEED) * 3.0
            last_log   = 0.0

            while time.time() - t_wp < WP_TIMEOUT:
                now   = time.time()
                frame = cam.get_frame()

                #  VO update 
                alt = mav_state.get_rangefinder()
                alt = alt if alt > 0.1 else TARGET_HEIGHT
                if frame is not None:
                    vo_st = vo.process(frame, altitude=alt, pixhawk_yaw=math.radians(mav_state.get_yaw()))

                vo_x, vo_y = vo.get_pos()

                # Position error in world frame 
                ex = target_x - vo_x   # error in X (forward)
                ey = target_y - vo_y   # error in Y (sideways)
                dist = math.hypot(ex, ey)

                # Arrival check 
                if dist < ARRIVE_THRESH:
                    log.info(f"     Arrived  VO=({vo_x:.2f},{vo_y:.2f})  "
                             f"err={dist:.2f}m")
                    rc_neutral(mav)
                    nav_roll  = RC_ROLL_N
                    nav_pitch = RC_PITCH_N
                    return True

                #  P-controller: error -- PWM correction 
                # Scale error: KP_NAV PWM per metre, clamped to MAX_NAV_CORR
                # Roll  controls Y motion (sideways)
                # Pitch controls X motion (forward)
                roll_target  = int(np.clip(
                    RC_ROLL_N  + SIGN_ROLL  * KP_NAV * ey,
                    RC_ROLL_N  - MAX_NAV_CORR,
                    RC_ROLL_N  + MAX_NAV_CORR))
                pitch_target = int(np.clip(
                    RC_PITCH_N + SIGN_PITCH * KP_NAV * ex,
                    RC_PITCH_N - MAX_NAV_CORR,
                    RC_PITCH_N + MAX_NAV_CORR))

                # Gentle ramp toward target
                nav_roll  = ramp_rc(nav_roll,  roll_target,  NAV_RATE)
                nav_pitch = ramp_rc(nav_pitch, pitch_target, NAV_RATE)

                rc_althold(mav, nav_roll, nav_pitch)

                # Pattern detection 
                if frame is not None:
                    min_travel = math.hypot(vo_x, vo_y) > 0.5
                    if min_travel:
                        proc = cv2.resize(frame, (PROC_W, PROC_H))
                        det  = detector.detect(proc, vo_x, vo_y)
                        if det is not None:
                            broadcaster.set_extra(
                                phase='SURVEY',
                                vo_x=round(vo_x, 3),
                                vo_y=round(vo_y, 3),
                                detections=detector.get_summary(),
                                trail=[[round(p[0],2), round(p[1],2)]
                                       for p in vo.trail[-100:]])

                #  Dashboard update every 200ms 
                if now - getattr(fly_to_waypoint_althold,'_last_dash',0) > 0.2:
                    broadcaster.set_extra(
                        phase='SURVEY',
                        vo_x=round(vo_x,3),
                        vo_y=round(vo_y,3),
                        detections=detector.get_summary(),
                        trail=[[round(p[0],2), round(p[1],2)]
                               for p in vo.trail[-100:]])
                    fly_to_waypoint_althold._last_dash = now

                #  CSV log 
                if not csv_f.closed:
                    csv_wr.writerow([
                        f"{now-t_survey:.2f}",
                        f"{vo_x:.4f}", f"{vo_y:.4f}",
                        f"{alt:.3f}",
                        f"{vo_st.get('conf',0):.3f}" if frame is not None else '0',
                        str(vo_st.get('features',0)) if frame is not None else '0',
                        str(vo_st.get('matches',0))  if frame is not None else '0',
                        str(nav_roll), str(nav_pitch),
                        f"{mav_state.get_battery():.0f}",
                        mav_state.get_mode(),
                        str(len(detector.all_detections))
                    ])

                #  Periodic log 
                if now - last_log > 2.0:
                    log.info(
                        f"  VO=({vo_x:+.2f},{vo_y:+.2f})  "
                        f"err=({ex:+.2f},{ey:+.2f})  dist={dist:.2f}m  "
                        f"roll={nav_roll}  pitch={nav_pitch}  "
                        f"h={alt:.2f}m")
                    last_log = now

                #  Early exit if all seeds found 
                if detector.all_found(n_seeds) and n_seeds > 0:
                    log.info("[SURVEY] All seeds found — ending survey early")
                    rc_neutral(mav)
                    nav_roll  = RC_ROLL_N
                    nav_pitch = RC_PITCH_N
                    return True

                time.sleep(1.0 / NAV_HZ)

            log.warning(f"  Waypoint timeout ({target_x:.1f},{target_y:.1f})")
            rc_neutral(mav)
            nav_roll  = RC_ROLL_N
            nav_pitch = RC_PITCH_N
            return False

        fly_to_waypoint_althold._last_dash = 0.0

        # Move to strip 1 entry
        log.info("[SURVEY] Moving to strip 1 start (0.0, 1.0m)...")
        fly_to_waypoint_althold(0.0, STRIP_YS[0])

        # Lawnmower
        survey_done = False
        for i, (wx, wy) in enumerate(waypoints):
            if survey_done: break
            log.info(f"[SURVEY] WP {i+1}/{len(waypoints)}: ({wx:.1f}, {wy:.1f})")
            result = fly_to_waypoint_althold(wx, wy)
            if detector.all_found(n_seeds) and n_seeds > 0:
                log.info("[SURVEY] All seeds found — ending survey")
                survey_done = True; break

        rc_neutral(mav)
        if not csv_f.closed:
            csv_f.close()
        log.info(f"[SURVEY] Complete. Found {len(detector.all_detections)}/{n_seeds}")

        
        #  PHASE 5 : RETURN TO BASE  (VO displacement reverse)
        
        broadcaster.set_extra(phase='RETURN')
        log.info("\n" + "─"*50)
        log.info("PHASE 5: RETURN TO BASE")
        log.info("─"*50)

        vo_x, vo_y = vo.get_pos()
        log.info(f"  Current VO: ({vo_x:.2f}, {vo_y:.2f})  "
                 f"→ Base (0.0, 0.0)")

        # Two-stage return: clear Y then X
        fly_to_waypoint_althold(vo_x, 0.0)
        fly_to_waypoint_althold(0.0,  0.0)

        rc_neutral(mav)
        log.info("[PH5] Back at base vicinity")
        time.sleep(1.0)

        
        #  PHASE 6 : PRECISION LAND
        #  Re-align over ArUco then LAND mode with corrections
        
        broadcaster.set_extra(phase='PRECISION_LAND')
        log.info("\n" + "─"*50)
        log.info("PHASE 6: PRECISION LAND — ArUco re-align then LAND")
        log.info("─"*50)

        # Re-alignment over base marker (same logic as Phase 2)
        aligned_count    = 0
        align_start      = time.time()
        last_log         = 0.0
        last_seen_ox     = 0.0
        last_seen_oy     = 0.0
        last_seen_time   = 0.0
        driftback_active = False
        _cur_roll        = RC_ROLL_N
        _cur_pitch       = RC_PITCH_N

        while time.time() - align_start < ALIGN_TIMEOUT:
            now   = time.time()
            frame = cam.get_frame()
            if frame is None:
                rc_neutral(mav); time.sleep(0.05); continue

            roll_c, pitch_c, ox, oy, centered, vis, marker_detected = get_aruco_correction(frame)

            if marker_detected:
                driftback_active = False
                last_seen_ox   = ox
                last_seen_oy   = oy
                last_seen_time = now
                _cur_roll  = ramp_rc(_cur_roll,  roll_c,  ARUCO_RATE)
                _cur_pitch = ramp_rc(_cur_pitch, pitch_c, ARUCO_RATE)
                rc_althold(mav, _cur_roll, _cur_pitch)
                aligned_count = aligned_count + 1 if centered else 0
                if aligned_count >= ALIGN_CONSEC:
                    log.info(f"[PH6] Re-aligned   "
                             f"offset=({ox:+.3f},{oy:+.3f})")
                    break
            else:
                aligned_count = 0
                elapsed_since = now - last_seen_time
                if last_seen_time > 0 and elapsed_since < DRIFTBACK_DUR:
                    DRIFTBACK_CORR = 8
                    roll_db  = RC_ROLL_N  - SIGN_ROLL  * int(
                        math.copysign(DRIFTBACK_CORR, last_seen_ox))
                    pitch_db = RC_PITCH_N - SIGN_PITCH * int(
                        math.copysign(DRIFTBACK_CORR, last_seen_oy))
                    _cur_roll  = ramp_rc(_cur_roll,  roll_db,  ARUCO_RATE)
                    _cur_pitch = ramp_rc(_cur_pitch, pitch_db, ARUCO_RATE)
                    rc_althold(mav, _cur_roll, _cur_pitch)
                else:
                    _cur_roll  = ramp_rc(_cur_roll,  RC_ROLL_N,  ARUCO_RATE)
                    _cur_pitch = ramp_rc(_cur_pitch, RC_PITCH_N, ARUCO_RATE)
                    rc_neutral(mav)

            if now - last_log > 2.0:
                log.info(f"  [PH6] ArUco: vis={marker_detected}  "
                         f"offset=({ox:+.3f},{oy:+.3f})  "
                         f"consec={aligned_count}/{ALIGN_CONSEC}")
                last_log = now
            time.sleep(1.0 / NAV_HZ)

        # Switch to LAND — maintain ArUco corrections during descent
        rc_release(mav)
        set_mode(mav, 'LAND')
        land_ok = False
        t_end   = time.time() + 5
        while time.time() < t_end:
            if mav_state.get_mode().upper() == 'LAND':
                land_ok = True; break
            time.sleep(0.1)
        if not land_ok:
            raise RuntimeError("LAND mode not engaged")
        log.info("[PH6] LAND mode active — ArUco corrections during descent")

        deadline = time.time() + 60
        last_log = 0.0
        _cur_roll  = RC_ROLL_N
        _cur_pitch = RC_PITCH_N

        while time.time() < deadline:
            h   = mav_state.get_rangefinder()
            now = time.time()

            # Stop corrections close to ground
            if h > 0 and h < 0.25:
                rc_release(mav)
                log.info(f"  Ground contact (h={h:.2f}m) — releasing")
                break

            frame = cam.get_frame()
            if frame is not None and h > 0.30:
                roll_c, pitch_c, ox, oy, centered, _, marker_detected = get_aruco_correction(frame)
                if ox != 0.0 or oy != 0.0:
                    _cur_roll  = ramp_rc(_cur_roll,  roll_c,  ARUCO_RATE)
                    _cur_pitch = ramp_rc(_cur_pitch, pitch_c, ARUCO_RATE)
                    rc_althold(mav, _cur_roll, _cur_pitch)

            if now - last_log > 1.0:
                log.info(f"  Descending  h:{h:.3f}m  mode:{mav_state.get_mode()}")
                last_log = now
            time.sleep(0.05)

        rc_release(mav)
        time.sleep(2)
        disarm(mav)

        # Mission summary 
        broadcaster.set_extra(phase='COMPLETE',  detections=detector.get_summary())
        log.info("\n" + "═"*60)
        log.info("  MISSION COMPLETE!")
        log.info(f"  Seeds found: {len(detector.all_detections)}/{n_seeds}")
        for d in detector.all_detections:
            log.info(f"    Seed {d.seed_id+1}: {d.seed_name}  "
                     f"conf={d.confidence:.2f}  "
                     f"world=({d.world_x:.2f}, {d.world_y:.2f})")
        log.info("═"*60)

        fn = f"mission_result_{int(time.time())}.json"
        with open(fn, 'w') as f:
            json.dump(detector.get_summary(), f, indent=2)
        log.info(f"[RESULT] Saved: {fn}")

    except KeyboardInterrupt:
        print("\n\n   EMERGENCY STOP!")
        rc_release(mav); time.sleep(0.1)
        set_mode(mav, 'LAND')
        log.info("Emergency LAND initiated...")
        time.sleep(5); disarm(mav)

    except Exception as e:
        log.error(f"Exception in pipeline: {e}")
        import traceback; traceback.print_exc()
        rc_release(mav)
        set_mode(mav, 'LAND')
        log.info("Emergency LAND initiated")
        time.sleep(5); disarm(mav)

#  ENTRY POINT

def main():
    global TARGET_HEIGHT, CAMERA_INDEX, KP_ANGLE, SURVEY_SPEED

    ap = argparse.ArgumentParser(description='ASCEND Full Pipeline IRoC-U 2026')
    ap.add_argument('--port',    default=PIXHAWK_PORT)
    ap.add_argument('--baud',    type=int,   default=PIXHAWK_BAUD)
    ap.add_argument('--height',  type=float, default=TARGET_HEIGHT,
                    help='Survey altitude (1.0 for test, 2.0 for final)')
    ap.add_argument('--camera',  type=int,   default=CAMERA_INDEX)
    ap.add_argument('--kp',      type=float, default=KP_ANGLE)
    ap.add_argument('--speed',   type=float, default=SURVEY_SPEED,
                    help='Survey speed m/s (default 0.20)')
    args = ap.parse_args()

    TARGET_HEIGHT = args.height
    CAMERA_INDEX  = args.camera
    KP_ANGLE      = args.kp
    SURVEY_SPEED  = args.speed

    log.info(f"[INIT] Height={TARGET_HEIGHT}m  Speed={SURVEY_SPEED}m/s  Camera={CAMERA_INDEX}")

    # Camera
    cam = CameraManager(CAMERA_INDEX)
    cam.start()
    time.sleep(1)

    # MAV state + broadcaster
    mav_state   = MAVState()
    broadcaster = MAVBroadcaster(mav_state)
    broadcaster.start()

    # Seeds + detector
    lib = SeedLibrary()
    lib.load()
    detector = PatternDetector(lib)

    try:
        mav = connect_pixhawk(args.port, args.baud)
        request_streams(mav)

        reader = MAVReader(mav, mav_state)
        reader.start()

        log.info("[INIT] Waiting for telemetry...")
        time.sleep(3)
        log.info(f"[INIT] MAVLink: {reader.count} msgs | "
                 f"Mode: {mav_state.get_mode()} | "
                 f"MTF: {mav_state.get_rangefinder():.3f}m | "
                 f"Batt: {mav_state.get_battery():.0f}%")

        # VO
        vo = VO(K_CAM, MAP1, MAP2)

        # Run
        run_pipeline(mav, mav_state, cam, vo, detector, broadcaster)

    except Exception as e:
        log.error(f"[FATAL] {e}")
        import traceback; traceback.print_exc()
    finally:
        cam.stop()
        broadcaster.stop()
        log.info("[INIT] Shutdown complete")

if __name__ == '__main__':
    main()