"""The gaussian backend on ray-cast depth: the model built from four views of the resting scene has the right
primitives, and the head camera then tracks a jar rolling across the table (position, velocity, axis)."""
import time

import numpy as np

from pglpa.perception.apriltag import TableSpec
from pglpa.perception.gaussian import GaussianPerception, SceneModel
import synth

AT = (0.45, 0.3, 0.0)
JAR = ("cylinder", (0.04, 0.06))
R_JAR = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)        # local z (the axis) along W x: lying
BOX = ("box", (0.025, 0.015, 0.02))


def scene(jar_p):
    return [(*JAR, synth.pose(jar_p, R_JAR)), (*BOX, synth.pose((0.3, 0.48, 0.02)))]


def test_build_then_track_a_rolling_jar():
    table = TableSpec(synth.TAG, 0.06, synth.CORNERS)
    views = [synth.look_at(e, AT) for e in ((-0.5, 0.3, 0.6), (0.45, -0.5, 0.6), (1.4, 0.3, 0.6), (0.45, 1.1, 0.6))]
    model = SceneModel.build([synth.frame(T, scene((0.5, 0.2, 0.04))) for T in views], table)
    kinds = sorted((o.geom.kind, abs(o.T_rest[2, 2]) < 0.5) for o in model.objects.values())
    assert kinds == [("box", False), ("cylinder", True)], [(o.geom, o.fit_rms) for o in model.objects.values()]
    jar = next(o for o in model.objects.values() if o.geom.kind == "cylinder")
    assert abs(jar.geom.size[0] - 0.04) < 0.004 and abs(jar.geom.size[1] - 0.06) < 0.008, jar.geom

    per = GaussianPerception(model, table)
    head = synth.look_at((-0.6, 0.3, 0.55), AT)
    v = 0.3
    secs = []
    for k in range(12):
        t = k / 30
        p = np.array([0.5, 0.2 + v * t, 0.04])
        f = synth.frame(head, scene(p), t)
        t0 = time.perf_counter()
        b = per.update(f)
        secs.append(time.perf_counter() - t0)
    o = b.by_id(jar.id)
    assert o is not None and len(b.objects) == 2
    assert np.linalg.norm(o.p - p) < 0.01, (o.p, p)
    assert abs(o.v[1] - v) < 0.05 and abs(o.v[0]) < 0.05, o.v
    assert abs(o.T_WO[2, 2]) < 0.2                                   # its axis still lies flat
    print("update s: median", np.median(secs[1:]))
