import time
import numpy as np

SPIN_DRAG =.45
SPIN_FRICTION = .18
SWIPE_GAIN = 4.0  # rad/s per image-height/second of fingertip motion.
MAX_SPIN_SPEED = 9.0
DEFAULT_SPIN_SPEED = -1.2
POSE_GRACE = .2  # Bridge brief landmark/pose dropouts.


def palm_size(points):
    return max(np.linalg.norm(points[0] - points[9]), .025)


def detect_pinches(hands, aspect, pinching):
    active = {}
    current = {}
    for label, points in hands.items():
        p = np.asarray(points)[:, :2]
        metric = p * [aspect, 1]
        gap = np.linalg.norm(metric[4]-metric[8]) / palm_size(metric)
        threshold = .50 if pinching.get(label, False) else .35
        current[label] = gap < threshold
        if current[label]:
            active[label] = (p[4] + p[8]) / 2
    return active, current


def two_fingers_up(points, aspect):
    p = np.asarray(points)[:, :2] * [aspect, 1]
    palm = palm_size(p)
    return all(
        np.linalg.norm(p[tip] - p[0]) > 1.08 * np.linalg.norm(p[joint] - p[0])
        and p[tip, 1] < p[joint, 1] - .03 * palm
        for tip, joint in ((8, 6), (12, 10))
    )


class Controls:
    def __init__(self):
        self.reset()

    def reset(self):
        self.visible = False
        self.armed = False
        self.yaw, self.pitch = 0.0, 0.12
        self.center = np.array([.5, .5])
        self.diameter = .25
        self.pinching = {}
        self.last_time = None
        self.spin_speed = 0.0
        self.swipe_anchor = None
        self.last_pose_time = -float("inf")
        self.pose_pincher = None

    @property
    def spinning(self):
        return self.spin_speed < 0

    def update(self, hands, aspect=16/9, now=None):
        now = time.perf_counter() if now is None else now
        dt = 0.0 if self.last_time is None else max(0.0, now-self.last_time)
        self.last_time = now
        active, self.pinching = detect_pinches(hands, aspect, self.pinching)
        if len(active) == 2:
            self._update_globe(active, aspect)
            return
        self.armed = False
        self._update_spin(hands, active, aspect, now, dt)

    def _update_globe(self, active, aspect):
        self.spin_speed = 0.0
        self.last_pose_time = -float("inf")
        self.pose_pincher = None
        self.swipe_anchor = None
        a,b = active.values()
        distance = float(np.linalg.norm((a-b)*[aspect,1]))
        if not self.visible:
            if distance < .18:
                self.armed = True
            if self.armed and distance > .25:
                self.visible = True
                self.center = (a+b)/2
                self.diameter = distance*.85
        else:
            self.center += ((a+b)/2-self.center)*.35
            self.diameter += (distance*.85-self.diameter)*.35

    def coast(self, dt):
        speed = abs(self.spin_speed)
        if speed == 0 or dt <= 0:
            return
        offset = SPIN_FRICTION/SPIN_DRAG
        stop_time = np.log1p(speed/offset)/SPIN_DRAG
        elapsed = min(dt, stop_time)
        decay = np.exp(-SPIN_DRAG*elapsed)
        self.yaw -= (speed+offset)*(1-decay)/SPIN_DRAG-offset*elapsed
        self.spin_speed = 0.0 if dt >= stop_time else -((speed+offset)*decay-offset)

    def _update_spin(self, hands, active, aspect, now, dt):
        pointer = next((label for label,p in hands.items()
                        if label not in active and two_fingers_up(p,aspect)),None)
        swipe_speed = None
        valid_pose = self.visible and len(active) == 1 and pointer is not None
        if valid_pose:
            self.last_pose_time = now
            self.pose_pincher = next(iter(active))
            x = float(np.asarray(hands[pointer])[[8,12],0].mean())*aspect
            if self.swipe_anchor is not None and self.swipe_anchor[0] == pointer:
                dx = x-self.swipe_anchor[1]
                if 0 < dt <= .15 and -.15 < dx < 0:
                    velocity = dx/dt
                    if velocity < -.08:
                        swipe_speed = max(-MAX_SPIN_SPEED, SWIPE_GAIN*velocity)
            self.swipe_anchor = (pointer,x)
        else:
            self.swipe_anchor = None
        if self.visible:
            sustain = valid_pose or (len(active) == 1 and self.pose_pincher in active
                                     and now-self.last_pose_time <= POSE_GRACE)
            if sustain:
                if swipe_speed is not None:
                    self.spin_speed = swipe_speed
                elif abs(self.spin_speed) < .08:
                    self.spin_speed = DEFAULT_SPIN_SPEED
                self.yaw += self.spin_speed*min(dt,.15)
            else:
                self.coast(dt)
