"""Simple ball tracker: orange mask -> Hough circles -> 2-frame lock -> in-box decision.

Per frame:
  1. Orange mask   HSV hue 6-25, and either very saturated (sat >= 235, value >= 100)
                   or saturated and bright (sat >= 160, value >= 150).
  2. Hough circles HoughCircles on the blurred mask (radius 2-60 px).
  3. Lock          SEARCHING -> LOCKING (1 sighting) -> LOCKED (2nd sighting nearby).
                   While locked, take the circle nearest the constant-velocity
                   prediction, inside a gate that grows with speed. Unseen for
                   LOST_SECONDS -> back to SEARCHING.
  4. In box        The catch box is found by measure_ball.find_catch_box (dark blob
                   with the blue tape). The ball is in the box if it is seen inside
                   the box outline, or if it vanishes just above/inside it.
  5. 3D position   measure_ball.locate: depth patch, else apparent size.

No background model, no recovery search, no size/3D consistency checks.
"""
import math

import measure_ball as mb
from track_ball import Detection

HUE = (6, 25)
STRICT = (235, 100)          # (sat_min, value_min)
LOOSE = (160, 150)
BLUR = 5
HOUGH_PARAM1 = 100           # Canny high threshold on the (binary, blurred) mask
HOUGH_PARAM2 = 8             # accumulator votes; tuned on the recordings
MIN_RADIUS_PX, MAX_RADIUS_PX = 2, 60
LOCK_FRAMES = 2
LOCKING_GATE_PX = 80         # second sighting must be this close to the first
LOST_SECONDS = 0.25
IN_BOX_GRACE_SECONDS = 0.1   # unseen this long at the box -> it went in
BOX_TOP_MARGIN_PX = 40       # a ball this far above the box top can drop in
BOX_KEEP_SECONDS = 1.0


def orange_mask(cv2, np, image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue = (h >= HUE[0]) & (h <= HUE[1])
    mask = hue & (((s >= STRICT[0]) & (v >= STRICT[1])) | ((s >= LOOSE[0]) & (v >= LOOSE[1])))
    return mask.astype(np.uint8) * 255


def hough_circles(cv2, np, mask):
    blurred = cv2.GaussianBlur(mask, (BLUR, BLUR), 0)
    found = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=10, param1=HOUGH_PARAM1,
                             param2=HOUGH_PARAM2, minRadius=MIN_RADIUS_PX, maxRadius=MAX_RADIUS_PX)
    return [] if found is None else [tuple(map(float, c)) for c in found[0]]


class SimpleTracker:
    def __init__(self, rs, cv2, np, intrinsics, max_distance_m=math.inf, tape=True):
        self.rs, self.cv2, self.np, self.intrinsics = rs, cv2, np, intrinsics
        self.max_distance = max_distance_m
        self.tape = mb.TAPE if tape else None
        self.state = 'SEARCHING'
        self.last = None            # (u, v, r, t) of the last accepted sighting
        self.velocity = (0.0, 0.0)  # px/s
        self.ball_id = 0
        self.in_box = False
        self.box, self.box_seen = None, -math.inf
        self.events = []

    # -- helpers ---------------------------------------------------------
    def _predict(self, now):
        u, v, _, t = self.last
        dt = min(now - t, 0.2)
        return u + self.velocity[0] * dt, v + self.velocity[1] * dt

    def _gate(self, now):
        dt = min(now - self.last[3], 0.2)
        return max(25.0, 3 * self.last[2]) + 0.5 * math.hypot(*self.velocity) * dt

    def _inside_box(self, u, v, top_margin=0.0, side_margin=0.0):
        if self.box is None:
            return False
        u0, v0, u1, v1 = self.box
        return u0 - side_margin <= u <= u1 + side_margin and v0 - top_margin <= v <= v1

    def _accept(self, c, now):
        u, v, r = c
        if self.last is not None:
            dt = max(now - self.last[3], 1e-3)
            self.velocity = ((u - self.last[0]) / dt, (v - self.last[1]) / dt)
        self.last = (u, v, r, now)

    # -- per frame -------------------------------------------------------
    def process(self, image, depth, now):
        cv2, np = self.cv2, self.np
        self.mask = orange_mask(cv2, np, image)
        self.circles = hough_circles(cv2, np, self.mask)

        if depth is not None:
            depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * depth.get_units()
            box = mb.find_catch_box(cv2, np, image, depth_m, self.intrinsics.fx, self.box, self.tape,
                                    style='taped')  # data/videos: the old printed box
            if box is not None:
                self.box, self.box_seen = box[0], now
            elif now - self.box_seen > BOX_KEEP_SECONDS:
                self.box = None

        chosen = None
        if self.state == 'LOCKED' or self.state == 'LOCKING':
            pu, pv = self._predict(now)
            gate = self._gate(now) if self.state == 'LOCKED' else LOCKING_GATE_PX
            near = [c for c in self.circles if math.hypot(c[0] - pu, c[1] - pv) <= gate]
            if near:
                chosen = min(near, key=lambda c: math.hypot(c[0] - pu, c[1] - pv))
        if chosen is not None:
            self._accept(chosen, now)
            if self.state == 'LOCKING':
                self.state = 'LOCKED'
                self.ball_id += 1
                self.events.append(f'LOCKED #{self.ball_id}')
            if self._inside_box(chosen[0], chosen[1]):
                if not self.in_box:
                    self.events.append(f'#{self.ball_id} seen in the box')
                self.in_box = True
            elif self.state == 'LOCKED' and self.in_box and not self._inside_box(
                    chosen[0], chosen[1], BOX_TOP_MARGIN_PX, chosen[2]):
                self.in_box = False   # it came back out
        else:
            if self.state == 'LOCKED':
                unseen = now - self.last[3]
                lu, lv, lr, _ = self.last
                if (not self.in_box and unseen >= IN_BOX_GRACE_SECONDS
                        and self._inside_box(lu, lv, BOX_TOP_MARGIN_PX, lr)):
                    self.in_box = True
                    self.events.append(f'#{self.ball_id} vanished into the box')
                    self.state, self.last, self.velocity = 'SEARCHING', None, (0.0, 0.0)
                elif unseen >= LOST_SECONDS:
                    self.events.append(f'#{self.ball_id} lost')
                    self.state, self.last, self.velocity = 'SEARCHING', None, (0.0, 0.0)
            elif self.state == 'LOCKING':
                # Locking needs 2 consecutive sightings: start again from this frame.
                self.state, self.last, self.velocity = 'SEARCHING', None, (0.0, 0.0)
            if self.state == 'SEARCHING' and self.circles:
                # Start locking on the largest circle (closest ball).
                c = max(self.circles, key=lambda c: c[2])
                self.state, self.last, self.velocity = 'LOCKING', None, (0.0, 0.0)
                self._accept(c, now)

        position = None
        if self.state == 'LOCKED' and chosen is not None:
            u, v, r = chosen
            found, _ = mb.locate(self.rs, np, depth, self.intrinsics,
                                 Detection(int(round(u)), int(round(v)), r), self.max_distance)
            position = None if found is None else found.position
        return dict(state=self.state, ball=list(chosen) if (chosen is not None and self.state == 'LOCKED') else None,
                    position=position, in_box=self.in_box, box=self.box)
