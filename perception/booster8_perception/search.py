"""Look-around search for a lost person: the lost-person states of the follow controller.

Plain Python: no ROS, sockets, threads or clock reads. The caller steps it once
per control cycle with the time and its latest measurements, and gets back the
state, a velocity command and head targets.

    search = PersonSearch()
    out = search.step(now, frame=Frame(t, tracker.update(...), width=640, fx=480, head_yaw=...),
                      head_yaw=..., head_pitch=..., joint_time=..., body_yaw=..., body_time=...,
                      track_yaw_rate=...)
    if out.state is State.TRACK:
        ...  # the follow control law drives the velocity (head still from out)

Angles are radians, positive to the robot's left. All times share one clock.
States, inputs, outputs and settings are described in perception/README.md.
"""
import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from booster8_perception.detector import Detection

_FUTURE_TOLERANCE_S = 0.1  # timestamps further ahead of `now` than this are not believed
_MAX_HEAD_DT_S = 0.1  # longest step the head rate limit integrates, so a stalled caller can't make the head jump


class State(Enum):
    TRACK = "track"
    COAST = "coast"
    WAIT = "wait"
    HEAD_SEARCH = "head_search"
    BODY_SEARCH = "body_search"
    FOUND = "found"
    GIVE_UP = "give_up"


@dataclass(frozen=True)
class SearchSettings:
    coast_s: float = 0.5  # a person missing this long (frame time) counts as lost
    search_delay_s: float = 10.0  # time since the person was last seen before searching
    lost_target_head_delay_s: float = 2.5  # time since the person was last seen before the head is centered
    budget_s: float = 90.0  # overall search time before giving up
    stale_s: float = 0.5  # older frames or joint/body readings stop everything

    min_score: float = 0.6  # a box below this never starts a resume
    confirm_frames: int = 5  # consecutive frames needed to accept a person
    match_rad: float = 0.25  # same person if the bearing moved less than this between frames

    head_yaw_limit: float = 0.8
    head_rate: float = 0.8  # rad/s, for the head targets returned
    head_angles: tuple[float, ...] = (0.0, 0.4, 0.8)  # 0, 23, 46 degrees; mirrored for the other side
    head_tol: float = 0.1  # measured head this close to the target counts as there
    head_timeout_s: float = 4.0  # go on to the next angle if the head has not arrived by then
    dwell_s: float = 0.6
    dwell_max_s: float = 2.0  # a dwell is extended up to this while a person is being confirmed

    turn_rate: float = 0.6  # rad/s; 0.3 barely turns the default policy
    turn_angle: float = math.pi / 2
    settle_s: float = 0.5
    max_turns: int = 3

    found_stop_rad: float = 0.1  # Found stops turning inside this bearing...
    found_restart_rad: float = 0.2  # ...and starts again outside this one

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "head_angles":
                ok = len(value) > 0 and all(math.isfinite(a) and a >= 0 for a in value)
            elif name == "max_turns":
                ok = isinstance(value, int) and value >= 0
            elif name == "confirm_frames":
                ok = isinstance(value, int) and value >= 1
            else:
                ok = math.isfinite(value) and value > 0
            if not ok:
                raise ValueError(f"bad search setting {name}={value!r}")
        if max(self.head_angles) > self.head_yaw_limit:
            raise ValueError("head_angles must be within head_yaw_limit")
        if self.found_restart_rad < self.found_stop_rad:
            raise ValueError("found_restart_rad must be at least found_stop_rad")


@dataclass(frozen=True)
class Frame:
    """One camera frame's `Tracker` output. `fx` and `cx` are in pixels.

    head_yaw/body_yaw are the readings from when the frame was taken; without
    them the current readings are used. `cx` defaults to the image center.
    """

    time: float
    detections: Sequence[Detection]
    width: float
    fx: float
    cx: float | None = None
    head_yaw: float | None = None
    body_yaw: float | None = None

    def valid(self):
        numbers = [self.time, self.width, self.fx]
        numbers += [v for v in (self.cx, self.head_yaw, self.body_yaw) if v is not None]
        for d in self.detections:
            numbers += [d.confidence, *d.xyxy]
        return _finite(*numbers) and self.width > 0 and self.fx > 0

    def camera_bearing(self, detection):
        cx = self.cx if self.cx is not None else self.width / 2
        return -math.atan2((detection.xyxy[0] + detection.xyxy[2]) / 2 - cx, self.fx)


@dataclass(frozen=True)
class SearchOutput:
    state: State
    vx: float
    vy: float
    yaw_rate: float
    head_yaw: float
    head_pitch: float
    stale: bool  # stale or invalid input: holding still, search paused
    target_id: int | None  # track ID being followed; in Found, of the person being turned toward
    target_bearing: float | None  # body bearing of the person, in Track and Found


@dataclass
class _Sighting:
    """One person across consecutive frames, matched by heading (IDs change while the head moves)."""

    heading: float  # body yaw + body bearing, so it stays put while the robot turns
    bearing: float  # body bearing when last seen
    track_id: int
    count: int = 1


def wrap(angle):
    """Angle wrapped to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def _finite(*values):
    return all(math.isfinite(v) for v in values)


def _clamp(value, limit):
    return max(-limit, min(limit, value))


def _approach(value, target, step):
    return value + _clamp(target - value, step)


class PersonSearch:
    """Lost-person state machine. Starts in Wait, as if a person was last seen at the first step.

    Timers run on a clock that only advances on steps with good input, so stale
    input pauses the search, including the search delay and the overall budget.
    """

    def __init__(self, settings=None):
        self.settings = settings or SearchSettings()
        self._head_yaw = self._head_pitch = None  # last commanded
        self.state = State.WAIT
        self._settle_left = 0.0
        self.reset()

    def reset(self):
        """Operator call: forget everyone and start over in Wait (the only way out of Give up).

        Also call it whenever the Tracker is reset, because its IDs start again.
        The head command is kept so that the head does not jump.
        """
        self._now = None  # caller's time at the last step
        self._clock = 0.0
        self._frame_time = None
        self._body_yaw = None
        self._target_id = None
        self._heading = None
        self._last_seen = 0.0
        self._side = 1.0  # side the person was last seen on
        self._coast_rate = 0.0
        self._enter(State.WAIT)
        self._start_new_search()
        self._clear_sightings()

    def select(self, track_id):
        """Operator call: follow this track ID now, in Track, without searching first.

        Starts over like reset(). If the person is missing, Track goes on to Coast and Wait as usual.
        """
        self.reset()
        self._target_id = track_id
        self._enter(State.TRACK)

    def step(self, now, *, frame, head_yaw, head_pitch, joint_time, body_yaw, body_time, track_yaw_rate=0.0):
        """Advance to time `now`.

        frame: newest `Frame`, or None; passing the same frame again is fine.
        joint_time/body_time: when the head and body yaw readings were taken.
        track_yaw_rate: yaw rate last commanded while tracking, faded out in Coast.
        """
        if self._head_yaw is None and _finite(head_yaw, head_pitch):
            self._head_yaw, self._head_pitch = _clamp(head_yaw, self.settings.head_yaw_limit), head_pitch

        dt, new_frame = self._check(now, frame, head_yaw, head_pitch, joint_time, body_yaw, body_time)
        if dt is None:
            self._clear_sightings()  # frames are no longer consecutive
            self._coast_rate = 0.0
            if self.state is State.TRACK:
                self._enter(State.COAST)  # so the caller's control law does not keep driving
            return self._output(0.0, stale=True)

        self._clock += min(dt, self.settings.stale_s)
        turned = 0.0 if self._body_yaw is None else wrap(body_yaw - self._body_yaw)
        self._body_yaw = body_yaw
        if new_frame:
            self._see(now, frame, head_yaw, head_pitch, body_yaw, track_yaw_rate)
        yaw_rate, head_target = self._act(min(dt, self.settings.stale_s), turned, head_yaw, head_pitch)
        head_step = self.settings.head_rate * min(dt, _MAX_HEAD_DT_S)
        self._head_yaw = _clamp(_approach(self._head_yaw, head_target, head_step), self.settings.head_yaw_limit)
        pitch_target = self._head_pitch if self._settle_left > 0 else 0.0
        self._head_pitch = _approach(self._head_pitch, pitch_target, head_step)
        return self._output(yaw_rate, stale=False)

    # Input checks

    def _check(self, now, frame, head_yaw, head_pitch, joint_time, body_yaw, body_time):
        """(time since the last step, is the frame new), or (None, False) if any input is stale or invalid."""
        bad = None, False
        if not _finite(now):
            return bad
        dt = 0.0 if self._now is None else now - self._now
        self._now = now
        if dt < 0:
            self._frame_time = None  # the clock jumped back: old frame times mean nothing now
            return bad
        new_frame = False
        if frame is not None:
            if not frame.valid() or not self._fresh(now, frame.time):
                return bad
            new_frame = self._frame_time is None or frame.time > self._frame_time
        frame_time = frame.time if new_frame else self._frame_time
        if not _finite(head_yaw, head_pitch, body_yaw, joint_time, body_time):
            return bad
        if frame_time is None or not all(self._fresh(now, t) for t in (frame_time, joint_time, body_time)):
            return bad
        if new_frame:
            if self._frame_time is not None and frame.time - self._frame_time > self.settings.stale_s:
                self._clear_sightings()
            self._frame_time = frame_time
        return dt, new_frame

    def _fresh(self, now, t):
        return -_FUTURE_TOLERANCE_S <= now - t <= self.settings.stale_s

    # Seeing people

    def _clear_sightings(self):
        if self.state is not State.FOUND:  # Found keeps its person, and no longer counts frames
            self._sightings = []

    def _see(self, now, frame, head_yaw, head_pitch, body_yaw, track_yaw_rate):
        """Update the target and the sightings from a new frame."""
        if self.state is State.GIVE_UP:
            return
        head = head_yaw if frame.head_yaw is None else frame.head_yaw
        body = body_yaw if frame.body_yaw is None else frame.body_yaw
        seen_at = self._clock - max(0.0, now - frame.time)
        people, unsure = [], []  # at least min_score, and below it
        for d in frame.detections:
            if d.class_name != "person" or d.track_id is None:
                continue
            bearing = head + frame.camera_bearing(d)
            s = _Sighting(wrap(body + bearing), bearing, d.track_id)
            (people if d.confidence >= self.settings.min_score else unsure).append(s)
        boxes = people + unsure

        if self.state is State.FOUND:  # stay with the chosen person, at any score
            self._found_in_view = any(s is self._found for s in self._match(boxes))
            if self._found_in_view:
                self._seen(self._found, seen_at)
            return
        target = next((s for s in boxes if s.track_id == self._target_id), None)
        if target is not None and self.state in (State.TRACK, State.COAST, State.WAIT):
            self._seen(target, seen_at)
            if self.state is State.TRACK:
                return
            if self._head_centered(head_yaw, head_pitch):
                self._enter(State.TRACK)
            else:
                self._found, self._sightings = target, boxes
                self._enter(State.FOUND)
            return
        if self.state is State.TRACK:
            rate = track_yaw_rate if _finite(track_yaw_rate) else 0.0
            self._coast_rate = _clamp(rate, self.settings.turn_rate)
            self._enter(State.COAST)
        if self.state is State.COAST:
            return  # only the original ID counts here

        sure = [s for s in self._match(people) if s.count >= self.settings.confirm_frames]
        if sure:
            expected = body if self._heading is None else self._heading
            self._found = min(sure, key=lambda s: abs(wrap(s.heading - expected)))
            self._seen(self._found, seen_at)
            self._sightings += unsure
            self._enter(State.FOUND)

    def _match(self, people):
        """Continue each earlier sighting with the nearest person. Returns the sightings in this frame.

        Sightings without a person are dropped, except in Found: there they are
        kept, and track IDs go before distance, so that another person close by
        is not taken for the chosen one.
        """
        found = self.state is State.FOUND
        pairs = sorted((not (found and p.track_id == s.track_id), abs(wrap(p.heading - s.heading)), i, j)
                       for i, s in enumerate(self._sightings) for j, p in enumerate(people))
        old_used, new_used = set(), set()
        matched = list(people)
        for by_heading, distance, i, j in pairs:
            if (by_heading and distance > self.settings.match_rad) or i in old_used or j in new_used:
                continue
            old_used.add(i)
            new_used.add(j)
            s, p = self._sightings[i], people[j]
            s.heading, s.bearing, s.track_id, s.count = p.heading, p.bearing, p.track_id, s.count + 1
            matched[j] = s
        missing = [s for i, s in enumerate(self._sightings) if i not in old_used] if found else []
        self._sightings = matched + missing
        return matched

    def _seen(self, sighting, seen_at):
        self._heading = sighting.heading
        self._last_seen = seen_at
        if sighting.bearing:
            self._side = math.copysign(1.0, sighting.bearing)

    # States

    def _enter(self, state):
        previous, self.state = self.state, state
        self._elapsed = 0.0  # time in the current phase
        if state is State.TRACK:
            self._start_new_search()
            self._clear_sightings()
        elif state is State.HEAD_SEARCH:
            a = self.settings.head_angles
            self._targets = [self._side * x for x in a] + [-self._side * x for x in a if x]
            self._index = 0
            self._arrived = False
        elif state is State.BODY_SEARCH:
            self._turn_side = self._side
            self._turned = 0.0
            self._phase = "center"
        elif state is State.FOUND:
            self._found_in_view = True
            self._found_turning = True
            self._found_resume = State.HEAD_SEARCH if previous in (State.HEAD_SEARCH, State.BODY_SEARCH) else State.WAIT
            if self._search_start is None:
                self._search_start = self._clock
        if previous is State.FOUND:
            self._settle_left = self.settings.settle_s  # hold the head until the body has come to rest
            self._clear_sightings()
        elif state is State.FOUND:
            self._settle_left = 0.0

    def _start_new_search(self):
        self._search_start = None  # clock time the search, or a Found before it, began
        self._turns = 0

    def _missing(self):
        return self._clock - self._last_seen

    def _head_centered(self, head_yaw, head_pitch):
        """The head command is exactly centered (so it won't move again) and the measured head has arrived."""
        return (abs(self._head_yaw) <= 1e-6 and abs(self._head_pitch) <= 1e-6
                and abs(head_yaw) <= self.settings.head_tol and abs(head_pitch) <= self.settings.head_tol)

    def _act(self, dt, turned, head_yaw, head_pitch):
        """Run the current state. Returns (yaw_rate, head yaw target before rate limiting)."""
        s = self.settings
        if self.state is State.COAST and self._missing() > s.coast_s:
            self._enter(State.WAIT)
        if self.state is State.FOUND and self._missing() > s.coast_s:
            self._enter(self._found_resume)  # budget and turns kept
        head_delay = s.search_delay_s if self._target_id is None else s.lost_target_head_delay_s
        if self.state is State.WAIT and self._missing() >= head_delay:
            if self._search_start is None:
                self._search_start = self._clock
            self._enter(State.HEAD_SEARCH)
        if (self.state is not State.GIVE_UP and self._search_start is not None
                and self._clock - self._search_start >= s.budget_s):
            self._enter(State.GIVE_UP)

        if self.state is State.COAST:
            return self._coast_rate * max(0.0, 1.0 - self._missing() / s.coast_s), 0.0
        if self.state is State.FOUND:
            return self._act_found(head_yaw, head_pitch)
        if self.state is State.BODY_SEARCH and self._phase == "turn":
            self._turned += turned  # also while holding: the body may still be coming to rest
        if self._settle_left > 0 and self.state is not State.TRACK:
            self._settle_left -= dt
            return 0.0, self._head_yaw
        if self.state is State.HEAD_SEARCH:
            self._act_head_search(dt, head_yaw)
        elif self.state is State.BODY_SEARCH:
            self._act_body_search(dt, head_yaw, head_pitch)
        if self.state is State.HEAD_SEARCH:
            return 0.0, self._targets[self._index]
        if self.state is State.BODY_SEARCH and self._phase == "turn":
            return self._turn_side * s.turn_rate, 0.0
        return 0.0, 0.0

    def _act_head_search(self, dt, head_yaw):
        s = self.settings
        self._elapsed += dt
        if not self._arrived:
            target = self._targets[self._index]
            if abs(head_yaw - target) <= s.head_tol and abs(self._head_yaw - target) <= 1e-6:
                self._arrived, self._elapsed = True, 0.0
                return
            if self._elapsed < s.head_timeout_s:
                return
        elif self._elapsed < (s.dwell_max_s if self._sightings else s.dwell_s):
            return
        self._arrived, self._elapsed = False, 0.0
        if self._index + 1 < len(self._targets):
            self._index += 1
        else:
            self._enter(State.BODY_SEARCH if self._turns < s.max_turns else State.GIVE_UP)

    def _act_body_search(self, dt, head_yaw, head_pitch):
        """Center the head, turn with it centered, then let the body settle."""
        s = self.settings
        self._elapsed += dt
        if self._phase == "center":
            if self._missing() >= s.search_delay_s and self._head_centered(head_yaw, head_pitch):
                self._phase = "turn"
                self._turns += 1
        elif self._phase == "turn":
            if self._turn_side * self._turned >= s.turn_angle:
                self._phase, self._elapsed = "settle", 0.0
        elif self._elapsed >= s.settle_s:
            self._enter(State.HEAD_SEARCH)

    def _act_found(self, head_yaw, head_pitch):
        s = self.settings
        error = wrap(self._heading - self._body_yaw)
        self._found_turning = abs(error) > (s.found_stop_rad if self._found_turning else s.found_restart_rad)
        if self._found_turning:  # the head recenters as the body turns, no faster than keeps the person in view
            return math.copysign(s.turn_rate, error), _clamp(error, abs(self._head_yaw))
        if self._found_in_view and self._head_centered(head_yaw, head_pitch):
            self._target_id = self._found.track_id
            self._enter(State.TRACK)
        return 0.0, 0.0

    def _output(self, yaw_rate, stale):
        showing = self.state in (State.TRACK, State.FOUND) and self._body_yaw is not None
        target_id = self._found.track_id if self.state is State.FOUND else self._target_id
        return SearchOutput(
            state=self.state, vx=0.0, vy=0.0, yaw_rate=yaw_rate,
            head_yaw=self._head_yaw or 0.0, head_pitch=self._head_pitch or 0.0,
            stale=stale, target_id=target_id,
            target_bearing=wrap(self._heading - self._body_yaw) if showing else None)
