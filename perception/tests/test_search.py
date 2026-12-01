"""Search logic tests against a simulated robot whose head and body respond slowly."""
import math
import subprocess
import sys

import pytest

from booster8_perception.detector import Detection
from booster8_perception.search import Frame, PersonSearch, SearchSettings, State, wrap

DT = 0.02
WIDTH, FX = 640, 480.0  # about 67 degrees across
SEARCHING = (State.HEAD_SEARCH, State.BODY_SEARCH)
MOVING = (State.COAST, State.BODY_SEARCH, State.FOUND)
LIMIT = 0.8


class Person:
    def __init__(self, heading, track_id, score=0.9):
        self.heading, self.track_id, self.score = heading, track_id, score


class Sim:
    """Closed loop at 50 Hz with 15 fps frames that arrive 0.1 s late; checks the safety rules on every step."""

    def __init__(self, yaw=0.0, latency=0.1, fps=15, **settings):
        self.search = PersonSearch(SearchSettings(**settings))
        self.t = 100.0
        self.yaw, self.rate = yaw, 0.0  # true, unwrapped
        self.head = 0.0
        self.people = []
        self.head_stuck = self.body_stuck = self.camera_off = False
        self.frames = []  # taken but not delivered yet
        self.frame, self.next_frame = None, self.t
        self.latency, self.fps = latency, fps
        self.overrides = {}
        self.out = None
        self.log = []

    def detections(self):
        result = []
        for p in self.people:
            b = wrap(p.heading - self.yaw - self.head)
            u = WIDTH / 2 - FX * math.tan(b) if abs(b) < 1.5 else 1e9
            if 0 <= u <= WIDTH:
                result.append(Detection(0, "person", p.score, (u - 40, 50.0, u + 40, 350.0), p.track_id))
        return result

    def step(self):
        self.t += DT
        assert self.t < 1000, f"stuck in {self.out.state}"
        if self.t >= self.next_frame and not self.camera_off:
            self.next_frame += 1 / self.fps
            self.frames.append(Frame(self.t, self.detections(), WIDTH, FX, head_yaw=self.head,
                                     body_yaw=wrap(self.yaw)))
        while self.frames and self.frames[0].time <= self.t - self.latency:
            self.frame = self.frames.pop(0)
        kwargs = dict(frame=self.frame, head_yaw=self.head, head_pitch=0.0, joint_time=self.t,
                      body_yaw=wrap(self.yaw), body_time=self.t, track_yaw_rate=0.4)
        kwargs.update(self.overrides)
        before, o = self.out, self.search.step(self.t, **kwargs)
        self.out = o
        assert o.vx == 0 and o.vy == 0
        assert abs(o.head_yaw) <= LIMIT and abs(o.yaw_rate) <= 0.6
        if before is not None:  # head and body motion are kept apart, except in Found
            head_moved = abs(o.head_yaw - before.head_yaw) > 1e-9
            if o.state is State.TRACK:  # the follow control law may walk
                assert o.head_yaw == o.head_pitch == 0 and not head_moved
                if before.state is not State.TRACK:
                    assert abs(self.head) <= 0.1 and abs(kwargs["head_pitch"]) <= 0.1
            elif o.yaw_rate and o.state is not State.FOUND:
                assert o.head_yaw == 0 and not head_moved and abs(self.head) <= 0.1
            elif o.state is not State.FOUND and head_moved:
                assert abs(self.rate) < 0.1  # the body has settled
        assert o.yaw_rate == 0 or (o.state in MOVING and not o.stale)
        if before is not None:
            assert abs(o.head_yaw - before.head_yaw) <= 0.8 * DT + 1e-9
        self.log.append((self.t, o, self.yaw))
        if not self.body_stuck:
            self.rate += (o.yaw_rate - self.rate) * DT / 0.2
            self.yaw += self.rate * DT
        if not self.head_stuck:
            self.head += (o.head_yaw - self.head) * DT / 0.1
        return o

    def run(self, seconds):
        for _ in range(round(seconds / DT)):
            self.step()
        return self.out

    def until(self, *states, timeout=200.0):
        end = self.t + timeout
        while self.t < end:
            if self.step().state in states:
                return self.out
        raise AssertionError(f"still {self.out.state} after {timeout} s, wanted {states}")

    def track(self, bearing=0.0, track_id=1):
        """Get into Track, then have the person at this bearing."""
        p = Person(wrap(self.yaw), track_id)
        self.people = [p]
        assert self.until(State.TRACK, timeout=5).target_id == track_id
        p.heading = wrap(self.yaw + bearing)
        self.run(0.5)
        assert self.out.state is State.TRACK
        return p

    def lose(self, bearing=0.3):
        self.track(bearing)
        self.people = []
        self.lost_at = self.t
        return self

    def searching(self, state=State.HEAD_SEARCH, side=1):
        self.lose(0.3 * side).until(state)
        return self

    def turning(self):
        while not self.step().yaw_rate:
            assert self.out.state is State.BODY_SEARCH
        return self

    def states(self):
        seen = []
        for _, o, _ in self.log:
            if not seen or seen[-1] != o.state:
                seen.append(o.state)
        return seen


def test_no_search_before_ten_seconds_and_coast_fades():
    sim = Sim().lose()
    sim.until(State.COAST, timeout=1)
    rates = [sim.out.yaw_rate]
    while sim.step().state is State.COAST:
        rates.append(sim.out.yaw_rate)
    assert 0 < rates[0] <= 0.4 and rates == sorted(rates, reverse=True) and rates[-1] < 0.05
    assert sim.out.state is State.WAIT and sim.t - sim.lost_at == pytest.approx(0.5, abs=0.12)
    while sim.t < sim.lost_at + 9.85:
        o = sim.step()
        assert o.state is State.WAIT and o.yaw_rate == 0 and o.head_yaw == 0
    sim.until(State.HEAD_SEARCH, timeout=0.3)


def test_search_delay_is_a_setting():
    sim = Sim(search_delay_s=3.0).lose()
    sim.until(State.HEAD_SEARCH)
    assert sim.t - sim.lost_at == pytest.approx(3.0, abs=0.12)


@pytest.mark.parametrize("side", [1, -1])
def test_head_search_order_dwells_and_turn_side(side):
    sim = Sim().searching(side=side)
    start = len(sim.log)
    sim.until(State.BODY_SEARCH)
    heads = [o.head_yaw for _, o, _ in sim.log[start:] if o.state is State.HEAD_SEARCH]
    stops = []  # angles held for at least the dwell time
    for i in range(len(heads) - 30):
        if len(set(heads[i:i + 30])) == 1 and (not stops or stops[-1] != heads[i]):
            stops.append(heads[i])
    assert stops == pytest.approx([0, 0.4 * side, 0.8 * side, -0.4 * side, -0.8 * side])
    assert sim.out.yaw_rate == 0
    assert sim.turning().out.yaw_rate == 0.6 * side


def test_dwell_starts_when_measured_head_arrives():
    sim = Sim().searching()
    sim.run(0.7)
    sim.head_stuck = True  # at 0, before reaching 0.4
    sim.head = 0.0
    sim.run(2.5)  # longer than the dwell, shorter than the head timeout
    assert sim.out.head_yaw == pytest.approx(0.4)


@pytest.mark.parametrize("yaw", [0.0, 2.5, -2.5, 3.1])
@pytest.mark.parametrize("side", [1, -1])
def test_body_turn_ends_on_measured_yaw_across_wrap(yaw, side):
    sim = Sim(yaw=yaw).searching(State.BODY_SEARCH, side).turning()
    start = sim.yaw
    while sim.step().yaw_rate:
        assert sim.out.yaw_rate == 0.6 * side
        before = sim.yaw
    assert side * (before - start) == pytest.approx(math.pi / 2, abs=0.05)
    stopped = sim.t
    sim.until(State.HEAD_SEARCH)
    assert sim.t - stopped >= 0.5 - DT


def test_slow_body_turns_until_the_measured_yaw_not_for_a_time():
    sim = Sim().searching(State.BODY_SEARCH).turning()
    sim.body_stuck = True
    sim.run(30)
    assert sim.out.state is State.BODY_SEARCH and sim.out.yaw_rate == 0.6
    sim.body_stuck = False
    sim.run(2)
    assert sim.out.yaw_rate == 0.6


def test_full_search_fits_the_budget_then_gives_up_until_reset():
    sim = Sim().searching()
    start = sim.t
    sim.until(State.GIVE_UP)
    assert sim.t - start < 85
    assert sim.states().count(State.BODY_SEARCH) == 3 and sim.states().count(State.HEAD_SEARCH) == 4
    sim.people = [Person(sim.yaw, 1)]  # even the original ID
    sim.run(5)
    assert sim.out.state is State.GIVE_UP and sim.out.yaw_rate == 0 and sim.out.head_yaw == 0
    sim.search.reset()
    assert sim.until(State.TRACK, timeout=2).target_id == 1


def test_gives_up_when_the_budget_runs_out():
    sim = Sim(budget_s=12.0).searching()
    start = sim.t
    sim.until(State.GIVE_UP)
    assert sim.t - start == pytest.approx(12.0, abs=0.1)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("yaw", [0.0, 3.1, -3.1])
def test_found_with_the_head_turned_turns_the_right_way_and_resumes(side, yaw):
    sim = Sim(yaw=yaw).searching(side=side)
    heading = sim.yaw + 1.1 * side
    sim.people = [Person(heading, 7)]
    o = sim.until(State.FOUND)
    assert sim.head * side > 0.2 and o.yaw_rate == 0.6 * side
    assert o.target_id == 7 and o.target_bearing == pytest.approx(1.1 * side, abs=0.03)
    o = sim.until(State.TRACK, timeout=10)
    assert o.target_id == 7 and abs(wrap(heading - sim.yaw)) < 0.25 and abs(sim.head) < 0.15
    sim.run(3)
    assert sim.out.state is State.TRACK


@pytest.mark.parametrize("bearing", [0.25, -0.25])
def test_image_side_opposite_to_the_head_still_uses_the_body_bearing(bearing):
    """Head at +-0.8, person on the other half of the image: turn toward the head's side."""
    sim = Sim().searching(side=math.copysign(1, bearing))
    while abs(sim.head) < 0.75:
        sim.step()
    sim.people = [Person(sim.yaw + bearing, 7)]
    assert sim.until(State.FOUND).yaw_rate == math.copysign(0.6, bearing)


def test_found_during_a_body_turn():
    sim = Sim().searching(State.BODY_SEARCH).turning()
    sim.people = [Person(sim.yaw + 1.4, 7)]
    sim.until(State.FOUND, timeout=6)
    assert sim.states()[-2] is State.BODY_SEARCH
    assert sim.until(State.TRACK).target_id == 7


def test_automatic_resume_in_wait_needs_five_good_frames():
    sim = Sim().lose()
    sim.run(2)
    p = Person(sim.yaw, 2, score=0.59)
    sim.people = [p]
    sim.run(3)
    assert sim.out.state is State.WAIT
    p.score = 0.6
    start = sim.t
    sim.until(State.FOUND, State.TRACK)
    assert sim.t - start > 4 / 15
    assert sim.until(State.TRACK, timeout=2).target_id == 2


def test_four_frames_are_not_enough():
    sim = Sim().lose()
    sim.run(2)
    while sim.t < sim.lost_at + 8:
        sim.people = [Person(sim.yaw, 2)] if int((sim.t - sim.lost_at) * 5) % 2 else []  # 0.2 s = 3 frames
        sim.step()
    assert sim.out.state is State.WAIT


def test_inconsistent_bearing_is_not_one_person():
    sim = Sim().lose()
    sim.run(2)
    frame_no = None
    while sim.t < sim.lost_at + 6:
        if frame_no != sim.next_frame:
            frame_no = sim.next_frame
            sim.people = [Person(sim.yaw + (0.4 if not sim.people or sim.people[0].heading < sim.yaw else -0.4), 2)]
        sim.step()
        assert sim.out.state is State.WAIT


def test_changing_ids_still_match_by_bearing():
    sim = Sim().searching()
    p = Person(sim.yaw + 1.0, 10)
    sim.people = [p]
    while sim.out.state is not State.FOUND:
        sim.step()
        p.track_id += 1
        assert sim.t < sim.lost_at + 20
    p.track_id = 5
    assert sim.until(State.TRACK, timeout=10).target_id == 5


@pytest.mark.parametrize("state", [State.COAST, State.WAIT])
def test_original_id_returns_to_track_at_once(state):
    sim = Sim(latency=0.0)
    sim.lose().until(state)
    sim.people = [Person(sim.yaw + sim.head, 1, score=0.3), Person(sim.yaw + sim.head + 0.2, 8)]
    sim.until(State.TRACK, timeout=0.15)
    assert sim.out.target_id == 1


@pytest.mark.parametrize("state", SEARCHING)
def test_original_id_needs_five_good_frames_while_searching(state):
    sim = Sim(latency=0.0).searching(state)
    if state is State.BODY_SEARCH:
        sim.turning()  # head centered
    p = Person(sim.yaw + 0.3, 1, score=0.3)
    sim.people = [p]
    sim.run(0.7)
    assert sim.out.state is state
    p.score = 0.9
    start = sim.t
    sim.until(State.FOUND, timeout=1)
    assert sim.t - start > 4 / 15
    assert sim.until(State.TRACK, timeout=10).target_id == 1


def test_head_and_body_motion_are_kept_apart():
    """Sim.step checks the rule on every step of every test; here, the order within a body search."""
    sim = Sim().searching(State.BODY_SEARCH)
    while not sim.out.yaw_rate:  # the body waits for the head
        assert sim.out.state is State.BODY_SEARCH
        sim.step()
    assert abs(sim.head) <= 0.1 and sim.out.head_yaw == 0
    while sim.step().yaw_rate:
        assert sim.out.head_yaw == 0
    while sim.out.state is State.BODY_SEARCH:
        assert sim.out.head_yaw == 0
        sim.step()
    while sim.out.head_yaw == 0:  # the head waits for the body
        sim.step()
    assert abs(sim.rate) < 0.1


def off_center(sim):
    while abs(sim.head) < 0.75:
        sim.step()
    sim.head_stuck = True
    return sim


def test_head_that_cannot_center_holds_the_body_until_the_budget():
    sim = off_center(Sim().searching())
    began = sim.lost_at + 10
    start = len(sim.log)
    sim.until(State.GIVE_UP)
    assert sim.t - began == pytest.approx(90, abs=0.3)
    assert all(o.yaw_rate == 0 for _, o, _ in sim.log[start:])
    assert sim.states()[-2:] == [State.BODY_SEARCH, State.GIVE_UP] and sim.states().count(State.BODY_SEARCH) == 1


def test_turn_held_for_the_head_is_not_counted():
    sim = off_center(Sim(max_turns=1).searching())
    sim.until(State.BODY_SEARCH)
    sim.run(6)
    assert sim.out.state is State.BODY_SEARCH and sim.out.yaw_rate == 0
    sim.people = [Person(sim.yaw + sim.head, 9)]
    sim.until(State.FOUND, timeout=1)
    sim.people, sim.head_stuck = [], False
    assert sim.until(State.HEAD_SEARCH, State.GIVE_UP).state is State.HEAD_SEARCH
    assert sim.until(State.BODY_SEARCH, State.GIVE_UP).state is State.BODY_SEARCH
    assert sim.turning().out.yaw_rate
    sim.until(State.HEAD_SEARCH)
    assert sim.until(State.BODY_SEARCH, State.GIVE_UP).state is State.GIVE_UP


@pytest.mark.parametrize("joint", ["yaw", "pitch"])
def test_no_track_until_the_head_is_centered(joint):
    sim = Sim().lose()
    sim.run(2)
    if joint == "yaw":
        sim.head_stuck, sim.head = True, 0.3
    else:
        sim.overrides = dict(head_pitch=0.3)
    sim.people = [Person(sim.yaw + 0.1, 1)]
    sim.until(State.FOUND, timeout=1)
    for _ in range(200):
        assert sim.step().state is State.FOUND
    sim.head_stuck, sim.overrides = False, {}
    sim.until(State.TRACK, timeout=2)


def test_bystander_does_not_replace_the_target_in_track_or_coast():
    sim = Sim()
    sim.track(0.1)
    other = Person(sim.yaw - 0.2, 2)
    sim.people.append(other)
    sim.run(3)
    assert sim.out.state is State.TRACK and sim.out.target_id == 1
    assert sim.out.target_bearing == pytest.approx(0.1, abs=0.02)
    sim.people = [other]
    while sim.until(State.COAST, State.WAIT).state is State.COAST:
        pass


@pytest.mark.parametrize("seen_in_wait", [False, True])  # frames from before Track must not count
def test_bystander_is_accepted_in_wait_after_coast(seen_in_wait):
    sim = Sim()
    p = sim.track(0.1)
    other = Person(sim.yaw - 0.2, 2)
    if seen_in_wait:
        sim.people = []
        sim.until(State.WAIT)
        sim.people = [other]
        sim.run(0.26)
    sim.people = [p, other]
    assert sim.until(State.TRACK, State.FOUND).state is State.TRACK
    sim.run(1)
    sim.people = [other]
    left = sim.t
    assert sim.until(State.COAST, State.FOUND).state is State.COAST
    assert sim.until(State.WAIT, State.FOUND).state is State.WAIT
    sim.until(State.FOUND)
    assert 0.5 + 4 / 15 < sim.t - left < 1.2
    assert sim.until(State.TRACK, timeout=3).target_id == 2


@pytest.mark.parametrize("state", [State.WAIT, *SEARCHING])
@pytest.mark.parametrize("side", [1, -1])
def test_several_people_the_one_nearest_the_last_heading_is_chosen(state, side):
    sim = Sim().lose(0.3 * side)
    last = sim.yaw + 0.3 * side
    sim.until(state)
    sim.run(0.1)
    if state is State.BODY_SEARCH:
        sim.turning()  # both are in view then
    sim.people = [Person(last - 0.3 * side, 11), Person(last + 0.1 * side, 12)]
    assert sim.until(State.FOUND, timeout=2).target_id == 12
    assert sim.until(State.TRACK, timeout=10).target_id == 12
    sim.run(3)
    assert sim.out.state is State.TRACK and sim.out.target_id == 12


@pytest.mark.parametrize("yaw", [0.0, 3.1])
def test_several_people_nobody_seen_yet_the_one_straight_ahead_is_chosen(yaw):
    sim = Sim(yaw=yaw)
    sim.people = [Person(yaw + 0.4, 11), Person(yaw - 0.2, 12)]
    assert sim.until(State.FOUND, timeout=2).target_id == 12
    assert sim.until(State.TRACK, timeout=5).target_id == 12


def test_several_unconfirmed_people_do_not_block_the_search():
    sim = Sim().lose()
    sim.run(2)
    sim.people = [Person(sim.yaw + 0.2, 11, score=0.5), Person(sim.yaw - 0.2, 12, score=0.5)]
    sim.until(State.HEAD_SEARCH)
    assert sim.t - sim.lost_at == pytest.approx(10, abs=0.2)


def found(sim):
    """In Found on ID 9, which needs a long turn."""
    sim.lose().until(State.HEAD_SEARCH)
    p = Person(sim.yaw + 1.1, 9)
    sim.people = [p]
    sim.until(State.FOUND)
    return p


@pytest.mark.parametrize("track_id", [1, 4])  # the original ID is one of the others now
def test_another_person_does_not_interrupt_found(track_id):
    sim = Sim()
    p = found(sim)
    sim.people = [Person(p.heading - 0.3, track_id), p]
    while sim.step().state is State.FOUND:
        assert sim.out.target_id == 9
    assert sim.out.state is State.TRACK and sim.out.target_id == 9


def test_found_stays_with_the_person_at_a_low_score():
    sim = Sim()
    p = found(sim)
    p.score = 0.2
    sim.people.append(Person(p.heading - 0.2, 4))
    while sim.step().state is State.FOUND:
        assert sim.out.target_id == 9
    assert sim.out.state is State.TRACK and sim.out.target_id == 9


@pytest.mark.parametrize("bystander_too", [False, True])
def test_found_does_not_switch_when_the_person_is_briefly_hidden(bystander_too):
    sim = Sim()
    p = found(sim)
    other = Person(p.heading - 0.15, 4)
    sim.people = [p, other]
    sim.run(0.3)
    sim.people = [] if bystander_too else [other]
    sim.run(0.15)
    sim.people = [other]
    sim.run(0.15)
    sim.people = [p, other]
    while sim.step().state is State.FOUND:
        assert sim.out.target_id == 9
    assert sim.out.state is State.TRACK and sim.out.target_id == 9


@pytest.mark.parametrize("score", [0.9, 0.5])
def test_found_does_not_switch_when_the_person_is_hidden_in_its_first_frame(score):
    search = PersonSearch()

    def step(i, *people):
        t = i / 15
        boxes = [Detection(0, "person", conf, (u - 40, 0, u + 40, 300), track_id)
                 for track_id, bearing, conf in people for u in [WIDTH / 2 - FX * math.tan(bearing)]]
        return search.step(t, frame=Frame(t, boxes, WIDTH, FX), head_yaw=0.0, head_pitch=0.0, joint_time=t,
                           body_yaw=0.0, body_time=t)

    chosen, other = (9, 0.3, 0.9), (4, 0.45, score)
    i = 0
    while (o := step(i, chosen, other)).state is not State.FOUND:
        i += 1
        assert i < 10
    assert o.target_id == 9
    step(i + 1, other)
    for n in range(2, 6):
        o = step(i + n, chosen, other)
        assert o.state is State.FOUND and o.target_id == 9 and o.target_bearing == pytest.approx(0.3)


def test_found_does_not_switch_when_people_cross():
    sim = Sim()
    p = found(sim)
    other = Person(p.heading - 0.2, 4)
    sim.people = [p, other]
    for _ in range(60):
        p.heading -= 0.25 * DT
        other.heading += 0.25 * DT
        sim.step()
    while sim.out.state is State.FOUND:
        assert sim.out.target_id == 9
        sim.step()
    assert sim.out.state is State.TRACK and sim.out.target_id == 9


def test_found_follows_a_changing_id():
    sim = Sim()
    p = found(sim)
    sim.run(0.2)
    p.track_id = 20
    assert sim.until(State.TRACK, timeout=5).target_id == 20


def test_reset_in_found_holds_the_head_until_the_body_stops():
    sim = Sim()
    found(sim)
    sim.run(0.4)
    sim.people, sim.frames = [], []
    sim.search.reset()
    head, rate = sim.out.head_yaw, sim.rate
    assert head > 0.3 and rate > 0.4
    for _ in range(20):
        o = sim.step()
        assert o.state is State.WAIT and o.yaw_rate == 0 and o.head_yaw == head
    sim.search.reset()  # again, while still holding
    sim.step()
    assert sim.out.head_yaw == head
    sim.run(2)
    assert sim.out.state is State.WAIT and sim.out.head_yaw == 0


def test_losing_the_person_in_found_keeps_the_budget():
    sim = Sim(budget_s=25.0).searching()
    start = sim.t
    while sim.t < start + 20:
        sim.people = [Person(sim.yaw + sim.head + 0.5, 9)]
        sim.until(State.FOUND, timeout=10)
        sim.people = []
        sim.until(State.HEAD_SEARCH, timeout=2)
    sim.until(State.GIVE_UP)
    assert sim.t - start == pytest.approx(25, abs=0.1)
    assert State.WAIT not in sim.states()[sim.states().index(State.HEAD_SEARCH):]


def test_losing_the_person_in_found_before_any_search_waits_again():
    sim = Sim().lose()
    sim.run(2)
    sim.people = [Person(sim.yaw + 0.5, 9)]
    sim.until(State.FOUND, timeout=2)
    sim.people = []
    assert sim.until(State.WAIT, State.HEAD_SEARCH).state is State.WAIT


def test_budget_starts_at_found_and_is_not_restarted_before_track():
    sim = Sim(budget_s=25.0).lose()
    sim.run(2)
    start = None
    while sim.out.state is not State.GIVE_UP:
        sim.people = [Person(sim.yaw + 0.5, 9)]
        sim.until(State.FOUND, State.GIVE_UP, timeout=5)
        start = start or sim.t
        sim.people = []
        sim.until(State.WAIT, State.GIVE_UP, timeout=2)
        for _ in range(200):
            if sim.step().state is State.GIVE_UP:
                break
    assert sim.t - start == pytest.approx(25, abs=0.1)
    assert State.HEAD_SEARCH not in sim.states()


def test_head_search_goes_on_past_angles_the_head_does_not_reach():
    sim = Sim().searching()
    sim.head_stuck = True  # centered
    start, began = len(sim.log), sim.t
    sim.until(State.BODY_SEARCH)
    assert sim.t - began == pytest.approx(0.6 + 4 * 4, abs=0.5)
    commanded = {round(o.head_yaw, 6) for _, o, _ in sim.log[start:]}
    assert {0.4, 0.8, -0.4, -0.8} <= commanded


def test_stuck_body_turn_gives_up_on_the_budget():
    sim = Sim().searching()
    sim.body_stuck = True
    start = sim.t
    sim.until(State.BODY_SEARCH)
    sim.turning()
    while sim.step().state is State.BODY_SEARCH:
        assert sim.out.yaw_rate == 0.6
    assert sim.out.state is State.GIVE_UP and sim.out.yaw_rate == 0
    assert sim.t - start == pytest.approx(90, abs=0.1)


@pytest.mark.parametrize("state", [State.WAIT, State.HEAD_SEARCH])
def test_stuck_body_in_found_gives_up_on_the_budget(state):
    sim = Sim()
    sim.lose().until(state)
    start = sim.t
    sim.body_stuck = True
    sim.people = [Person(sim.yaw + 0.5, 9)]
    sim.until(State.FOUND)
    if state is State.WAIT:
        start = sim.t
    while sim.step().state is State.FOUND:
        pass
    assert sim.out.state is State.GIVE_UP and sim.out.yaw_rate == 0
    assert sim.t - start == pytest.approx(90, abs=0.1)


NAN, INF = math.nan, math.inf
BAD_INPUTS = [dict(head_yaw=NAN), dict(head_pitch=INF), dict(body_yaw=NAN), dict(joint_time=0.0), dict(body_time=0.0),
              dict(joint_time=NAN), dict(body_time=1e6), dict(frame=Frame(NAN, [], WIDTH, fx=FX)), "camera", "box",
              "camera model"]


@pytest.mark.parametrize("bad", BAD_INPUTS, ids=str)
@pytest.mark.parametrize("state", [State.TRACK, State.COAST, State.WAIT, State.HEAD_SEARCH, State.BODY_SEARCH, State.FOUND])
def test_bad_input_stops_and_pauses(state, bad):
    sim = Sim()
    if state is State.FOUND:
        sim.searching()
        sim.people = [Person(sim.yaw + 1.1, 9)]
        sim.until(State.FOUND)
    elif state is State.TRACK:
        sim.track()
    else:
        sim.lose().until(state)
    sim.run(0.1)
    if bad == "camera":
        sim.camera_off = True
        sim.run(0.7)
        state = sim.out.state
    elif bad == "box":
        sim.overrides = dict(frame=Frame(sim.t, [Detection(0, "person", 0.9, (NAN, 0, 1, 1), 1)], WIDTH, fx=FX))
    elif bad == "camera model":
        sim.overrides = dict(frame=Frame(sim.t, [], WIDTH, fx=0.0))
    else:
        sim.overrides = bad
    if bad != "camera" and state is State.TRACK:
        state = State.COAST  # the follow control law must not keep driving
    head = sim.out.head_yaw
    for _ in range(round(100 / DT)):  # longer than the delay plus the budget
        o = sim.step()
        assert o.stale and o.yaw_rate == 0 and o.head_yaw == head and o.state is state
    sim.overrides, sim.camera_off, sim.next_frame = {}, False, sim.t
    sim.run(0.3)
    assert not sim.out.stale and sim.out.state is not State.GIVE_UP


def test_coast_does_not_resume_turning_after_stale_input():
    sim = Sim()
    sim.track(0.1)
    sim.overrides = dict(body_yaw=NAN)
    sim.people = []
    sim.run(1)
    sim.overrides = {}
    start = len(sim.log)
    sim.run(2)
    assert all(o.yaw_rate == 0 for _, o, _ in sim.log[start:])


def test_bad_time_and_clock_jump_back():
    sim = Sim().searching()
    head = sim.out.head_yaw
    kwargs = dict(frame=sim.frame, head_yaw=0.0, head_pitch=0.0, joint_time=sim.t, body_yaw=0.0, body_time=sim.t)
    for t in (NAN, INF, sim.t - 50):
        o = sim.search.step(t, **kwargs)
        assert o.stale and o.yaw_rate == 0 and o.head_yaw == head
    t = sim.t - 49.9
    frame = Frame(t, [], WIDTH, fx=FX)
    assert not sim.search.step(t, **{**kwargs, "frame": frame, "joint_time": t, "body_time": t}).stale


def test_nothing_moves_before_the_first_good_input():
    o = PersonSearch().step(0.0, frame=None, head_yaw=NAN, head_pitch=0.0, joint_time=0.0, body_yaw=0.0, body_time=0.0)
    assert o.stale and o.state is State.WAIT and (o.yaw_rate, o.head_yaw, o.head_pitch) == (0, 0, 0)


def test_head_starts_from_the_measured_position():
    sim = Sim()
    sim.head = 0.5
    sim.step()
    assert sim.out.head_yaw == pytest.approx(0.5, abs=0.8 * DT)


def test_a_repeated_frame_counts_once():
    search = PersonSearch()
    frame = Frame(0.0, [Detection(0, "person", 0.9, (280, 0, 360, 300), 1)], WIDTH, fx=FX)
    for i in range(20):
        t = i * DT
        o = search.step(t, frame=frame, head_yaw=0.0, head_pitch=0.0, joint_time=t, body_yaw=0.0, body_time=t)
    assert o.state is State.WAIT


def test_current_head_yaw_is_used_when_the_frame_has_none():
    search = PersonSearch()
    for i in range(6):
        t = i * DT
        frame = Frame(t, [Detection(0, "person", 0.9, (280, 0, 360, 300), 1)], WIDTH, fx=FX)
        o = search.step(t, frame=frame, head_yaw=-0.5, head_pitch=0.0, joint_time=t, body_yaw=0.0, body_time=t)
    assert o.state is State.FOUND and o.target_bearing == pytest.approx(-0.5) and o.yaw_rate == -0.6


def test_other_classes_are_ignored():
    search = PersonSearch()
    for i in range(20):
        t = i * DT
        frame = Frame(t, [Detection(56, "chair", 0.9, (280, 0, 360, 300), 1)], WIDTH, fx=FX)
        o = search.step(t, frame=frame, head_yaw=0.0, head_pitch=0.0, joint_time=t, body_yaw=0.0, body_time=t)
    assert o.state is State.WAIT


@pytest.mark.parametrize("bad", [dict(budget_s=0), dict(turn_rate=NAN), dict(max_turns=-1), dict(confirm_frames=0),
                                 dict(head_angles=()), dict(head_angles=(0, 1.0)), dict(found_restart_rad=0.01)])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        SearchSettings(**bad)


def test_import_is_light():
    code = ("import sys, booster8_perception.search; "
            "print([m for m in ('ultralytics', 'torch', 'cv2', 'rclpy') if m in sys.modules])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
