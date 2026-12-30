import argparse, bisect, functools, gzip, os, re
from datetime import datetime
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

SETS = {
    "dry": ("hum", "dry", [0, 0, 30, 50]), "optimal": ("hum", "optimal", [40, 55, 70]), "wet": ("hum", "wet", [60, 80, 100, 100]),
    "safe": ("thr", "safe", [0, 0, 10, 30]), "danger": ("thr", "danger", [20, 60, 100, 100]),
    "f_short": ("frest", "short", [1, 3, 5]), "f_normal": ("frest", "normal", [4, 5, 7]), "f_long": ("frest", "long", [6, 8, 10]),
    "cold": ("wt", "cold", [0, 0, 20]), "w_optimal": ("wt", "optimal", [18, 22, 26]), "hot": ("wt", "hot", [24, 30, 50, 50]),
    "p_short": ("prest", "short", [5, 5, 15]), "p_medium": ("prest", "medium", [10, 20, 30]), "p_long": ("prest", "long", [25, 45, 45]),
}
LEFT, RIGHT = ("dry", "safe", "cold"), ("wet", "danger", "hot")
FAN_W, PUMP_W, PUMP_STANDBY_W = 58.04, 35.28, 2.93
FAN_ON_S, PUMP_ON_S, MAX_GAP_S = 15, 180, 120


def rule_base(source, shift=()):
    body = re.search(r"^def build\(\):\n.*?return fan, pump, .*?\n", source, re.S | re.M).group(0)
    delta = dict(shift)
    for key, (var, term, pts) in SETS.items():
        pat = re.compile(r'(%s\["%s"\]\s*=\s*fuzz\.\w+\(%s\.universe, )\[([^\]]*)\]' % (var, term, var))
        found = [float(v) for v in pat.search(body).group(2).split(",")]
        assert found == [float(v) for v in pts], key
        if key in delta:
            fixed = {0, 1} if key in LEFT else {len(pts) - 2, len(pts) - 1} if key in RIGHT else set()
            moved = [p if i in fixed and pts[min(fixed)] == pts[max(fixed)] else p + delta[key] for i, p in enumerate(pts)]
            body = pat.sub(lambda m: m.group(1) + str(moved), body)
    scope = {"np": np, "fuzz": fuzz, "ctrl": ctrl}
    exec(body, scope)
    fan, pump, _ = scope["build"]()

    @functools.lru_cache(None)
    def fan_rest(rh, threat=0.0):
        fan.input["humidity"] = float(min(100, max(0, rh)))
        fan.input["yolo_threat"] = float(threat)
        try:
            fan.compute()
            return float(fan.output["fan_rest"])
        except Exception:
            return float("nan")

    @functools.lru_cache(None)
    def pump_rest(temp):
        pump.input["water_t"] = float(min(50, max(0, temp)))
        try:
            pump.compute()
            return float(pump.output["pump_rest"])
        except Exception:
            return float("nan")

    return fan_rest, pump_rest


def load(folder, name):
    out = []
    with gzip.open(os.path.join(folder, name + ".csv.gz"), "rt") as f:
        next(f)
        for line in f:
            a = line.split(",")
            if len(a) == 3 and a[1] == "location_2":
                out.append((datetime.fromisoformat(a[0]).replace(tzinfo=None).timestamp(), float(a[2])))
    return sorted(out)


def simulate(series, on_s, rest_of):
    on = covered = 0.0
    running, mark, rest = False, series[0][0], rest_of(series[0][1])
    rests = [rest]
    for (t0, _), (t1, v1) in zip(series, series[1:]):
        dt = t1 - t0
        if dt <= 0 or dt > MAX_GAP_S:
            running, mark = False, t1
            continue
        covered += dt
        if running:
            on += dt
            if t1 - mark >= on_s:
                running, mark, rest = False, t1, rest_of(v1)
                rests.append(rest)
        elif t1 - mark >= rest * 60:
            running, mark = True, t1
    return on, covered, np.array(rests)


def evaluate(fan_rest, pump_rest, rh, temp):
    fan_on, _, fan_rests = simulate(rh, FAN_ON_S, fan_rest)
    pump_on, cov, pump_rests = simulate(temp, PUMP_ON_S, pump_rest)
    kwh = (FAN_W * fan_on + PUMP_W * pump_on + PUMP_STANDBY_W * (cov - pump_on)) / 3.6e6
    return dict(kwh=kwh, pump_h=pump_on / 3600, fan=fan_rests, pump=pump_rests, days=cov / 86400)


def delayed(series, delay):
    ts = [t for t, _ in series]
    out = []
    for t, v in series:
        j = bisect.bisect_right(ts, t - delay) - 1
        out.append((t, series[j][1] if j >= 0 else v, v, j >= 0 and t - delay - ts[j] <= MAX_GAP_S))
    return out


def send_on_delta(series, delta, heartbeat=300):
    last = sent_at = None
    out = []
    for i, (t, v) in enumerate(series):
        if last is None or abs(v - last) >= delta or t - sent_at >= heartbeat or t - series[i - 1][0] > MAX_GAP_S:
            last, sent_at = v, t
        out.append((t, last))
    return out


def summary(err):
    return "mean %.3f  p99 %.2f  max %.2f min" % (err.mean(), np.percentile(err, 99), err.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="code/fuzzy_controller_v2.py")
    ap.add_argument("--data", default="data/environmental")
    a = ap.parse_args()
    source = open(a.controller, encoding="utf-8").read()
    rh, temp = load(a.data, "humidity"), load(a.data, "nutrient_temp")
    rh_ok, temp_ok = [x for x in rh if 0 <= x[1] <= 100], [x for x in temp if x[1] > -50]
    rh_values, temp_values = sorted({v for _, v in rh_ok}), sorted({v for _, v in temp_ok})
    fan0, pump0 = rule_base(source)
    base = evaluate(fan0, pump0, rh, temp)
    change = lambda r: 100 * (r["kwh"] / base["kwh"] - 1)
    print("base %.3f kWh over %.1f days, mean rest fan %.2f pump %.2f min" % (base["kwh"], base["days"], base["fan"].mean(), base["pump"].mean()))

    print("\nmembership shifts: mean rest change fan, pump; largest local change fan, pump; energy")
    cases = [("humidity", ("dry", "optimal", "wet"), d) for d in (-5, -2, 2, 5)]
    cases += [("nutrient temperature", ("cold", "w_optimal", "hot"), d) for d in (-2, -1, 1, 2)]
    cases += [("fan output", ("f_short", "f_normal", "f_long"), d) for d in (-0.5, 0.5)]
    cases += [("pump output", ("p_short", "p_medium", "p_long"), d) for d in (-2, 2)]
    for name, keys, d in cases:
        f, p = rule_base(source, [(k, d) for k in keys])
        r = evaluate(f, p, rh, temp)
        print("%-22s %+5.1f  %+.2f %+.2f  %.2f %.2f  %+.1f%%" % (
            name, d, r["fan"].mean() - base["fan"].mean(), r["pump"].mean() - base["pump"].mean(),
            max(abs(f(v) - fan0(v)) for v in rh_values), np.nanmax([abs(p(v) - pump0(v)) for v in temp_values]), change(r)))

    print("\ninput delay")
    for s in (10, 45, 300, 900):
        for name, series, fn in (("fan", rh_ok, fan0), ("pump", temp_ok, pump0)):
            print("%4d s %-5s" % (s, name), summary(np.array([abs(fn(x) - fn(y)) for _, x, y, ok in delayed(series, s) if ok])))
        r = evaluate(fan0, pump0, [(t, v) for t, v, _, _ in delayed(rh, s)], [(t, v) for t, v, _, _ in delayed(temp, s)])
        print("       energy %+.2f%%" % change(r))

    print("\nevent-triggered publication, 0.5 %RH and 0.1 degC, 300 s heartbeat")
    rh_e, temp_e = send_on_delta(rh_ok, 0.5), send_on_delta(temp_ok, 0.1)
    print("fan  ", summary(np.array([abs(fan0(x[1]) - fan0(y[1])) for x, y in zip(rh_e, rh_ok)])))
    print("pump ", summary(np.array([abs(pump0(x[1]) - pump0(y[1])) for x, y in zip(temp_e, temp_ok)])))
    print("energy %+.2f%%" % change(evaluate(fan0, pump0, rh_e, temp_e)))
    lookup, sent, last = dict(temp_ok), 0, None
    pairs = [(t, h, lookup[t]) for t, h in rh_ok if t in lookup]
    previous = pairs[0][0]
    for t, h, n in pairs:
        if last is None or abs(h - last[1]) >= 0.5 or abs(n - last[2]) >= 0.1 or t - last[0] >= 300 or t - previous > MAX_GAP_S:
            last, sent = (t, h, n), sent + 1
        previous = t
    print("messages saved %.1f%%" % (100 * (1 - sent / len(pairs))))

    print("\nfalse data held throughout")
    span = [pump0(v) for v in np.arange(0, 50.1, 0.25)]
    for name, f, p in (("shortest rests", lambda v: 3.0, lambda v: min(span)), ("longest rests", lambda v: 8.0, lambda v: max(span)), ("false threat", lambda v: 3.0, pump0)):
        r = evaluate(f, p, rh, temp)
        print("%-15s energy %+.1f%%  pump %.0f h" % (name, change(r), r["pump_h"]))


if __name__ == "__main__":
    main()
