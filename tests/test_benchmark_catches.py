import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('benchmark_catches', Path(__file__).parents[1] / 'scripts/benchmark_catches.py')
bc = importlib.util.module_from_spec(spec); spec.loader.exec_module(bc)
CENTER = np.array([.49, .01, .30])
G = np.array([0, 0, -9.81])


def throw(bench, t0, aim, flight=.5, seen_until=.35, caught=False, rate=30):
    """Camera frames of a lob landing at `aim` after `flight` s; tracked until `seen_until`."""
    v0 = np.array([-2., .3, 0.]); v0[2] = (aim[2] - (aim - v0 * flight)[2] - .5 * G[2] * flight ** 2) / flight
    p0 = aim - v0 * flight - .5 * G * flight ** 2
    t = 0.
    while t < flight + 3:
        now = t0 + t
        if t <= seen_until:
            bench.ball(now, p0 + v0 * t + .5 * G * t ** 2, None)
            bench.status(now, 2)
        else:
            bench.status(now, 0 if caught and flight < t < flight + 2 else -1)
        bench.in_box(now, 1 if caught and flight < t < flight + 2 else 0)
        bench.tick(now)
        t += 1 / rate
    return t0 + t + 2


def test_counts_sphere_entries_and_catches():
    bench, t = bc.Benchmark(CENTER, .2), 0.
    t = throw(bench, t, CENTER, caught=True)                    # caught; camera loses it at 0.35 s
    t = throw(bench, t, CENTER + [0, .05, 0])                   # through the sphere, missed
    t = throw(bench, t, CENTER + [0, .45, -.1])                 # wide: never reachable
    t = throw(bench, t, CENTER, caught=True, seen_until=.02)    # caught, barely seen
    bench.ball(t, CENTER + [1, 1, 1]); bench.tick(t + 2)        # one false detection
    s = bench.summary()
    assert [r['caught'] for r in bench.throws] == [True, False, False, True]
    assert [r['entered_sphere'] for r in bench.throws] == [True, True, False, True]
    assert bench.throws[1]['entered_by'] == 'predicted'         # lost before the sphere, fit says in
    assert bench.throws[3]['entered_by'] == 'caught'
    assert (s['throws'], s['entered_sphere'], s['caught_inside_sphere'], s['missed_inside_sphere'],
            s['ignored_short_detections']) == (4, 3, 2, 1, 1)
    assert s['catch_rate_inside_sphere'] == round(2 / 3, 3)


def test_short_in_box_flicker_is_not_a_catch():
    bench = bc.Benchmark(CENTER, .2, confirm_in_s=.5)
    for k in range(5):
        bench.ball(k / 30, CENTER + [.3 - .05 * k, 0, 0])
    for k in range(10):
        bench.in_box(.2 + k / 30, 1)                            # 0.3 s only
    bench.in_box(.6, 0); bench.tick(5.)
    assert bench.throws[0]['caught'] is False
