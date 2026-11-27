
"""Actuator-energy comparison: fuzzy vs tuned fixed vs standard fixed.

Answers Reviewer 1 #2 and Reviewer 2 #8. Replays the LOGGED farm conditions
through three control laws and reports commanded actuator ON-time, from which
energy is computed as MEASURED device power x replayed runtime - replacing the
original rated-power x estimated-time calculation.

The 'tuned' mode is the reviewer's own challenge made explicit: a fixed schedule
set to the MEAN rest interval that the fuzzy controller produced over the same
data. If fuzzy and tuned come out equal, we report that.

The fuzzy rule base is imported from the DEPLOYED fuzzy_controller_v2.py, so the
replayed controller is the controller that ran.

  python3 replay_energy.py --logs ~/Logs --start 2026-02-10 --end 2026-03-12 \
      --fan-on-w 18.0 --fan-off-w 0.0 --pump-on-w 25.0 --pump-standby-w 1.5
"""
import argparse, csv, glob, importlib.util, os, statistics as st, sys
from datetime import datetime

FAN_ON_S, PUMP_ON_S = 180, 180

def load_build(path):
    src = os.path.expanduser(path)
    if not os.path.exists(src):
        sys.exit(f'deployed controller not found: {src}')
    sys.path.insert(0, os.path.dirname(os.path.abspath(src)))
    spec = importlib.util.spec_from_file_location('fc2', src)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.build

def read_series(d, start, end):
    """Return [(datetime, value)] sorted, from daily CSVs 'iso,value'."""
    out = []
    for f in sorted(glob.glob(os.path.join(d, '*.csv'))):
        day = os.path.basename(f).rsplit('_', 1)[-1][:10]
        if not (start <= day <= end):
            continue
        for line in open(f):
            line = line.strip()
            if not line or line[0].isalpha():
                continue
            try:
                ts, v = line.split(',')[:2]
                out.append((datetime.fromisoformat(ts.replace('Z', '')), float(v)))
            except Exception:
                continue
    out.sort(key=lambda r: r[0])
    return out

def simulate(series, on_s, rest_fn, max_gap_s=120):
    """Duty-cycle state machine over a real timestamp series.
    Returns (on_seconds, switches, rest_intervals_used, covered_seconds)."""
    on_total, switches, rests, covered = 0.0, 0, [], 0.0
    state, t_change, rest = 'OFF', series[0][0], rest_fn(series[0][1])
    rests.append(rest)
    for (t0, _), (t1, v1) in zip(series, series[1:]):
        dt = (t1 - t0).total_seconds()
        if dt <= 0 or dt > max_gap_s:
            state, t_change, = 'OFF', t1
            continue
        covered += dt
        if state == 'ON':
            on_total += dt
            if (t1 - t_change).total_seconds() >= on_s:
                state, t_change = 'OFF', t1
                switches += 1
                rest = rest_fn(v1)
                rests.append(rest)
        else:
            if (t1 - t_change).total_seconds() >= rest * 60.0:
                state, t_change = 'ON', t1
                switches += 1
    return on_total, switches, rests, covered

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logs', default=os.path.expanduser('~/Logs'))
    ap.add_argument('--controller', default=os.path.expanduser('~/kria_services/fuzzy_controller_v2.py'))
    ap.add_argument('--start', required=True)
    ap.add_argument('--end', required=True)
    ap.add_argument('--threat', type=float, default=0.0,
                    help='crop-threat input held constant for the energy comparison')
    ap.add_argument('--fan-on-w', type=float, required=True)
    ap.add_argument('--fan-off-w', type=float, default=0.0)
    ap.add_argument('--pump-on-w', type=float, required=True)
    ap.add_argument('--pump-standby-w', type=float, default=0.0)
    ap.add_argument('--fixed-fan-min', type=float, default=5.0,
                    help='naive fixed fan rest (standard on/off controller)')
    ap.add_argument('--fixed-pump-min', type=float, default=20.0)
    ap.add_argument('--fan-on-s', type=float, default=180.0,
                    help='fan ON seconds per cycle, as deployed (logs say 180)')
    ap.add_argument('--grower-fan-on-s', type=float, default=180.0,
                    help="grower practice: scheduled circulation, ON seconds")
    ap.add_argument('--grower-fan-rest-min', type=float, default=10.0,
                    help="grower practice: scheduled circulation, OFF minutes")
    ap.add_argument('--out', default=os.path.expanduser('~/greenhouse_logs/energy_replay.csv'))
    a = ap.parse_args()

    build = load_build(a.controller)
    fan_sim, pump_sim, V = build()

    def fuzzy_fan(hum):
        fan_sim.input['humidity'] = float(min(100, max(0, hum)))
        fan_sim.input['yolo_threat'] = a.threat
        fan_sim.compute()
        return float(fan_sim.output['fan_rest'])

    def fuzzy_pump(wt):
        pump_sim.input['water_t'] = float(min(50, max(0, wt)))
        pump_sim.compute()
        return float(pump_sim.output['pump_rest'])

    hum = read_series(os.path.join(a.logs, 'zone2', 'humidity'), a.start, a.end)
    nut = read_series(os.path.join(a.logs, 'zone2', 'nutrient_temp'), a.start, a.end)
    if not hum or not nut:
        sys.exit('no data in that date range')
    print(f'humidity  samples {len(hum):7d}  {hum[0][0]} .. {hum[-1][0]}')
    print(f'nutrient  samples {len(nut):7d}  {nut[0][0]} .. {nut[-1][0]}')

    _, _, fan_rests, _ = simulate(hum, a.fan_on_s, fuzzy_fan)
    _, _, pump_rests, _ = simulate(nut, PUMP_ON_S, fuzzy_pump)
    tuned_fan = st.mean(fan_rests)
    tuned_pump = st.mean(pump_rests)
    print(f'\nfuzzy fan  rest: mean {tuned_fan:.2f} min  '
          f'median {st.median(fan_rests):.2f}  min {min(fan_rests):.2f}  max {max(fan_rests):.2f}')
    print(f'fuzzy pump rest: mean {tuned_pump:.2f} min  '
          f'median {st.median(pump_rests):.2f}  min {min(pump_rests):.2f}  max {max(pump_rests):.2f}')
    print('-> "tuned fixed" uses these means, which is the reviewer\'s challenge\n')

    modes = {
        'fuzzy':       (fuzzy_fan, fuzzy_pump, a.fan_on_s),
        'tuned_fixed': (lambda v: tuned_fan, lambda v: tuned_pump, a.fan_on_s),
        'fixed':       (lambda v: a.fixed_fan_min, lambda v: a.fixed_pump_min, a.fan_on_s),

        'grower_schedule': (lambda v: a.grower_fan_rest_min,
                            lambda v: a.fixed_pump_min, a.grower_fan_on_s),
    }

    rows = []
    print(f"{'mode':<13}{'fan_on_h':>10}{'fan_sw':>8}{'pump_on_h':>11}{'pump_sw':>9}"
          f"{'fan_kWh':>10}{'pump_kWh':>10}{'standby_kWh':>12}{'total_kWh':>11}")
    for name, (ff, pf, fan_on_s) in modes.items():
        f_on, f_sw, _, cov = simulate(hum, fan_on_s, ff)
        p_on, p_sw, _, cov_p = simulate(nut, PUMP_ON_S, pf)
        f_kwh = (a.fan_on_w * f_on + a.fan_off_w * (cov - f_on)) / 3.6e6
        p_kwh = (a.pump_on_w * p_on) / 3.6e6
        sb_kwh = (a.pump_standby_w * (cov_p - p_on)) / 3.6e6
        tot = f_kwh + p_kwh + sb_kwh
        rows.append(dict(mode=name, fan_ON_seconds_per_cycle=fan_on_s,
                         fan_duty_pct=round(100*f_on/cov, 2),
                         fan_on_s=round(f_on), fan_switches=f_sw,
                         pump_on_s=round(p_on), pump_switches=p_sw,
                         covered_s=round(cov), fan_kWh=round(f_kwh, 4),
                         pump_kWh=round(p_kwh, 4), standby_kWh=round(sb_kwh, 4),
                         total_kWh=round(tot, 4)))
        print(f"{name:<13}{f_on/3600:>10.2f}{f_sw:>8}{p_on/3600:>11.2f}{p_sw:>9}"
              f"{f_kwh:>10.4f}{p_kwh:>10.4f}{sb_kwh:>12.4f}{tot:>11.4f}")

    base = next(r for r in rows if r['mode'] == 'fixed')['total_kWh']
    tun = next(r for r in rows if r['mode'] == 'tuned_fixed')['total_kWh']
    fuz = next(r for r in rows if r['mode'] == 'fuzzy')['total_kWh']
    grw = next(r for r in rows if r['mode'] == 'grower_schedule')['total_kWh']
    print(f"\nfuzzy vs naive fixed    : {100*(base-fuz)/base:+.1f}%")
    print(f"fuzzy vs tuned fixed    : {100*(tun-fuz)/tun:+.1f}%   <- THE number the reviewer asked for")
    print(f"fuzzy vs grower schedule: {100*(grw-fuz)/grw:+.1f}%")
    print("  !! the grower-schedule comparison is NOT like-for-like: its fan ON")
    print("     time is longer, so it delivers MORE air movement. Any saving")
    print("     against it is partly reduced ventilation, not pure efficiency.")
    print("     Report the fan DUTY CYCLE column alongside the energy.")
    print(f"observation window   : {rows[0]['covered_s']/86400:.1f} days of valid logged data")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f'\nwrote {a.out}')

    hv = [v for _, v in hum]; nv = [v for _, v in nut]
    print(f"\nLogged conditions over the window (OPEN LOOP - identical in every mode,")
    print(f"so time-in-range CANNOT be compared between modes from a replay):")
    print(f"  humidity  mean {st.mean(hv):.1f}%  in 40-70% band: "
          f"{100*sum(40<=v<=70 for v in hv)/len(hv):.1f}% of samples")
    print(f"  nutrient  mean {st.mean(nv):.2f}C  in 18-26C band: "
          f"{100*sum(18<=v<=26 for v in nv)/len(nv):.1f}% of samples")

if __name__ == '__main__':
    main()
