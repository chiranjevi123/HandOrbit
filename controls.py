
import time
import numpy as np

# ==================================================
# CONFIGURATION
# ==================================================

SPIN_DRAG = 0.45
SPIN_FRICTION = 0.18

SWIPE_GAIN = 4.0
MAX_SPIN_SPEED = 9.0
DEFAULT_SPIN_SPEED = -1.2

POSE_GRACE = 0.2
LANDMARK_GRACE = 0.12
GESTURE_COOLDOWN = 1.0
GESTURE_HOLD = 0.8

PITCH_LIMIT = 1.35

MIN_DIAMETER = 0.12
MAX_DIAMETER = 0.85

POSITION_SMOOTHING = 0.35
ZOOM_SMOOTHING = 0.35

VERTICAL_GAIN = 3.0
PAUSE_GESTURE_TIME = 0.8


# ==================================================
# HAND UTILITIES
# ==================================================

def palm_size(points):
    return max(
        np.linalg.norm(points[0] - points[9]),
        0.025
    )


def detect_pinches(hands, aspect, pinching):
    active = {}
    current = {}

    for label, points in hands.items():

        p = np.asarray(points)[:, :2]

        metric = p * [aspect, 1]

        gap = (
            np.linalg.norm(metric[4] - metric[8])
            / palm_size(metric)
        )

        threshold = (
            0.50 if pinching.get(label, False)
            else 0.35
        )

        current[label] = gap < threshold

        if current[label]:
            active[label] = (
                p[4] + p[8]
            ) / 2

    return active, current


def two_fingers_up(points, aspect):
    p = np.asarray(points)[:, :2] * [aspect, 1]

    palm = palm_size(p)

    return all(
        np.linalg.norm(p[tip] - p[0])
        > 1.08 * np.linalg.norm(p[joint] - p[0])

        and p[tip, 1] < p[joint, 1] - 0.03 * palm

        for tip, joint in (
            (8, 6),
            (12, 10)
        )
    )


def open_palm(points):
    """Return true for a spread hand with all four fingers extended."""
    p = np.asarray(points)[:, :2]
    wrist = p[0]
    return all(
        np.linalg.norm(p[tip] - wrist) > 1.12 * np.linalg.norm(p[joint] - wrist)
        for tip, joint in ((8, 6), (12, 10), (16, 14), (20, 18))
    )


def closed_fist(points):
    """Return true when all fingertips are curled close to the palm."""
    p = np.asarray(points)[:, :2]
    palm = (p[5] + p[9] + p[13] + p[17]) / 4
    palm_length = max(np.linalg.norm(p[0] - p[9]), 0.025)
    return all(np.linalg.norm(p[tip] - palm) < 0.65 * palm_length
               for tip in (8, 12, 16, 20))


# ==================================================
# MAIN CONTROLLER
# ==================================================

class Controls:

    def __init__(self):
        self.reset()

    # ----------------------------------------------
    # RESET
    # ----------------------------------------------

    def reset(self):

        self.visible = False
        self.armed = False

        self.paused = False

        self.yaw = 0.0
        self.pitch = 0.12

        self.center = np.array(
            [0.5, 0.5],
            dtype=float
        )

        self.diameter = 0.25

        self.pinching = {}

        self.last_time = None

        self.spin_speed = 0.0

        self.swipe_anchor = None
        self.vertical_anchor = None

        self.last_pose_time = -float("inf")
        self.pose_pincher = None

        self.pause_start = None
        self.pause_latched = False
        self._last_hands = {}
        self._hand_seen = {}
        self._gesture_start = None
        self._gesture_latched = False
        self._gesture_cooldown_until = -float("inf")
        self._camera_flight = None

    # ----------------------------------------------
    # STATE
    # ----------------------------------------------

    @property
    def spinning(self):
        return self.spin_speed < 0

    def toggle_pause(self):
        self.paused = not self.paused

        if self.paused:
            self.spin_speed = 0.0
            self.swipe_anchor = None
            self.vertical_anchor = None

        return self.paused

    def fly_to(self, yaw, pitch, center=(0.5, 0.52), diameter=0.62,
               duration=1.35, now=None):
        """Smoothly move the visible globe toward a requested camera view."""
        now = time.perf_counter() if now is None else float(now)
        yaw = self.yaw + ((float(yaw) - self.yaw + np.pi) % (2 * np.pi) - np.pi)
        self._camera_flight = {
            "start_time": now,
            "duration": max(0.05, float(duration)),
            "start": (self.yaw, self.pitch, self.center.copy(), self.diameter),
            "target": (
                yaw,
                float(np.clip(pitch, -PITCH_LIMIT, PITCH_LIMIT)),
                np.asarray(center, dtype=float).copy(),
                float(np.clip(diameter, MIN_DIAMETER, MAX_DIAMETER)),
            ),
        }
        self.visible = True
        self.spin_speed = 0.0
        self.swipe_anchor = self.vertical_anchor = None

    def _advance_camera_flight(self, now):
        flight = self._camera_flight
        if flight is None:
            return
        progress = float(np.clip(
            (now - flight["start_time"]) / flight["duration"], 0.0, 1.0
        ))
        eased = progress * progress * (3 - 2 * progress)
        start_yaw, start_pitch, start_center, start_diameter = flight["start"]
        end_yaw, end_pitch, end_center, end_diameter = flight["target"]
        self.yaw = start_yaw + (end_yaw - start_yaw) * eased
        self.pitch = start_pitch + (end_pitch - start_pitch) * eased
        self.center = start_center + (end_center - start_center) * eased
        self.diameter = start_diameter + (end_diameter - start_diameter) * eased
        if progress >= 1.0:
            self.yaw, self.pitch = end_yaw, end_pitch
            self.center = end_center.copy()
            self.diameter = end_diameter
            self._camera_flight = None

    # ----------------------------------------------
    # MAIN UPDATE
    # ----------------------------------------------

    def update(self, hands, aspect=16 / 9, now=None):

        now = (
            time.perf_counter()
            if now is None else now
        )

        dt = (
            0.0
            if self.last_time is None
            else max(0.0, now - self.last_time)
        )

        self.last_time = now

        # Brief tracking dropouts reuse the last landmarks to avoid gesture
        # flicker. Expired samples are discarded before gesture evaluation.
        for label, points in hands.items():
            self._last_hands[label] = np.asarray(points)
            self._hand_seen[label] = now
        stable_hands = ({
            label: points
            for label, points in self._last_hands.items()
            if now - self._hand_seen.get(label, -float("inf")) <= LANDMARK_GRACE
        } if hands else {})
        self._last_hands = stable_hands
        self._hand_seen = {label: self._hand_seen[label] for label in stable_hands}

        active, self.pinching = detect_pinches(
            stable_hands,
            aspect,
            self.pinching
        )

        # Pause freezes globe controls.
        if self.paused:
            self._update_intent_gesture(stable_hands, now)
            return

        self._update_intent_gesture(stable_hands, now)
        if self.paused:
            return
        if not self.visible:
            if self._dismiss_requested:
                self._dismiss_requested = False
                self.armed = False
                self._camera_flight = None
                return

        if len(active) == 2:
            self._camera_flight = None

        # Two pinches control globe position and size.
        if len(active) == 2:

            self._update_globe(active, aspect)

            return

        self.armed = False

        if self._camera_flight is not None:
            self._advance_camera_flight(now)
            return

        self._update_spin(
            stable_hands,
            active,
            aspect,
            now,
            dt
        )

        # Always constrain vertical rotation.
        self.pitch = float(
            np.clip(
                self.pitch,
                -PITCH_LIMIT,
                PITCH_LIMIT
            )
        )

        # Keep zoom within safe limits.
        self.diameter = float(
            np.clip(
                self.diameter,
                MIN_DIAMETER,
                MAX_DIAMETER
            )
        )

    # ----------------------------------------------
    # GLOBE CREATION / POSITION / ZOOM
    # ----------------------------------------------


    def _update_globe(self, active, aspect):
        self.spin_speed = 0.0
        self.last_pose_time = -float("inf")
        self.pose_pincher = None
        self.swipe_anchor = None
        self.vertical_anchor = None

        a, b = active.values()

        distance = float(
        np.linalg.norm((a - b) * [aspect, 1])
        )

        midpoint = (a + b) / 2

        if not self.visible:
            if distance < 0.18:
                self.armed = True

            if self.armed and distance > 0.25:
                self.visible = True
                self.center = midpoint.copy()
                self.diameter = distance * 0.85

        else:
        # Smoothly follow both hands.
        # Faster response makes positioning more noticeable.
            smoothing = 0.42

            self.center += (
                midpoint - self.center
            ) * smoothing

            # Keep the globe reachable while allowing a small portion to
            # move beyond the frame edge for a natural screen boundary.
            radius_y = self.diameter / 2
            radius_x = radius_y * aspect
            self.center[0] = np.clip(self.center[0], -radius_x * 0.25, 1 + radius_x * 0.25)
            self.center[1] = np.clip(self.center[1], -radius_y * 0.25, 1 + radius_y * 0.25)

            self.diameter += (
            distance * 0.85 - self.diameter
            ) * smoothing

        # Keep globe size within reasonable limits.
            self.diameter = float(
                np.clip(
                    self.diameter,
                    MIN_DIAMETER,
                    MAX_DIAMETER,
                )
            )

    def _update_intent_gesture(self, hands, now):
        """Require a deliberate held pose and apply a cooldown to UI gestures."""
        if len(hands) == 2 and all(open_palm(points) for points in hands.values()):
            if self._gesture_start is None:
                self._gesture_start = now
            if (not self._gesture_latched and now - self._gesture_start >= GESTURE_HOLD
                    and now >= self._gesture_cooldown_until):
                self.paused = not self.paused
                if self.paused:
                    self.spin_speed = 0.0
                self.swipe_anchor = self.vertical_anchor = None
                self._gesture_cooldown_until = now + GESTURE_COOLDOWN
                self._gesture_latched = True
        else:
            self._gesture_start = None
            self._gesture_latched = False

        self._dismiss_requested = False
        if self.visible and len(hands) == 1 and all(closed_fist(p) for p in hands.values()):
            if self.pause_start is None:
                self.pause_start = now
            elif (now - self.pause_start >= GESTURE_HOLD
                  and now >= self._gesture_cooldown_until):
                self.visible = False
                self.armed = False
                self.spin_speed = 0.0
                self._dismiss_requested = True
                self._gesture_cooldown_until = now + GESTURE_COOLDOWN
                self.pause_start = now
        else:
            self.pause_start = None


    # ----------------------------------------------
    # SPIN PHYSICS
    # ----------------------------------------------

    def coast(self, dt):

        speed = abs(self.spin_speed)

        if speed == 0 or dt <= 0:
            return

        offset = SPIN_FRICTION / SPIN_DRAG

        stop_time = (
            np.log1p(speed / offset)
            / SPIN_DRAG
        )

        elapsed = min(dt, stop_time)

        decay = np.exp(
            -SPIN_DRAG * elapsed
        )

        self.yaw -= (
            (speed + offset)
            * (1 - decay)
            / SPIN_DRAG
            - offset * elapsed
        )

        if dt >= stop_time:

            self.spin_speed = 0.0

        else:

            self.spin_speed = -(
                (speed + offset) * decay
                - offset
            )

    # ----------------------------------------------
    # ROTATION AND GESTURES
    # ----------------------------------------------

    def _update_spin(
        self,
        hands,
        active,
        aspect,
        now,
        dt
    ):

        pointer = next(
            (
                label
                for label, points in hands.items()
                if label not in active
                and two_fingers_up(points, aspect)
            ),
            None
        )

        swipe_speed = None
        vertical_speed = None

        valid_pose = (
            self.visible
            and len(active) == 1
            and pointer is not None
        )

        if valid_pose:

            self.last_pose_time = now

            self.pose_pincher = next(
                iter(active)
            )

            points = np.asarray(
                hands[pointer]
            )

            # Track average raised fingertip position.
            x = float(
                points[[8, 12], 0].mean()
            ) * aspect

            y = float(
                points[[8, 12], 1].mean()
            )

            if (
                self.swipe_anchor is not None
                and self.swipe_anchor[0] == pointer
            ):

                dx = x - self.swipe_anchor[1]

                if (
                    0 < dt <= 0.15
                    and -0.15 < dx < 0
                ):

                    velocity = dx / dt

                    if velocity < -0.08:

                        swipe_speed = max(
                            -MAX_SPIN_SPEED,
                            SWIPE_GAIN * velocity
                        )

                elif (
                    0 < dt <= 0.15
                    and 0 < dx < 0.15
                ):

                    velocity = dx / dt

                    if velocity > 0.08:

                        swipe_speed = min(
                            MAX_SPIN_SPEED,
                            SWIPE_GAIN * velocity
                        )

            if (
                self.vertical_anchor is not None
                and self.vertical_anchor[0] == pointer
            ):

                dy = y - self.vertical_anchor[1]

                if 0 < dt <= 0.15:

                    vertical_speed = (
                        -dy / dt
                    ) * VERTICAL_GAIN

            self.swipe_anchor = (
                pointer,
                x
            )

            self.vertical_anchor = (
                pointer,
                y
            )

        else:

            self.swipe_anchor = None
            self.vertical_anchor = None

        if self.visible:

            sustain = (
                valid_pose
                or (
                    len(active) == 1
                    and self.pose_pincher in active
                    and now - self.last_pose_time
                    <= POSE_GRACE
                )
            )

            if sustain:

                if swipe_speed is not None:
                    self.spin_speed = swipe_speed

                elif abs(self.spin_speed) < 0.08:
                    self.spin_speed = DEFAULT_SPIN_SPEED

                self.yaw += (
                    self.spin_speed
                    * min(dt, 0.15)
                )

                if vertical_speed is not None:

                    self.pitch += (
                        vertical_speed
                        * min(dt, 0.15)
                    )

            else:

                self.coast(dt)

        self.pitch = float(
            np.clip(
                self.pitch,
                -PITCH_LIMIT,
                PITCH_LIMIT
            )
        )
