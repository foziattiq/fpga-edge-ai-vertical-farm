
"""
Mamdani fuzzy environmental controller - v2  (KR260 processing system)

Rules are IDENTICAL to the deployed v1 controller. What is new is everything
needed to answer the reviewers:

  * CROP-THREAT MAPPING IS EXPLICIT (R1-5, R3-3)
      v1 scanned the YOLO text for keywords and emitted 80 or 0, so classes such
      as Aphids / Whitefly / Curl Virus never raised the threat. v2 accepts a
      JSON detection summary, maps class -> threat weight from a declared table,
      scales by detection confidence and takes the maximum over the frame.
  * OFFLINE POLICY IS DECLARED AND LOGGED (R3-6)
      If no vision update arrives for VISION_TIMEOUT_S the state becomes
      OFFLINE and the threat input falls back to THREAT_WHEN_OFFLINE, i.e. the
      fan is driven by humidity alone. Every row records the vision state, so
      any decision can be audited afterwards.
  * CONTROL MODES FOR THE ENERGY COMPARISON (R1-2, R2-3, R2-8)
      --mode fuzzy | fixed | tuned    Same actuators, same ON times, only the
      rest interval differs, so the three can be compared on equal terms.
  * PER-CYCLE DECISION LOG (R1-2, R1-6)
      CSV per day: inputs, defuzzified outputs, actuator state, vision state and
      the fuzzy compute time in ms.
  * Authenticated MQTT, paho-mqtt 2.x API, graceful shutdown (relays off).

Usage
  source ~/phd-venv/bin/activate
  python3 fuzzy_controller_v2.py --mode fuzzy
  python3 fuzzy_controller_v2.py --mode fixed  --fan-rest 3  --pump-rest 10
  python3 fuzzy_controller_v2.py --mode tuned  --fan-rest 5.1 --pump-rest 20
  python3 fuzzy_controller_v2.py --plot-mf          # write membership PNGs and exit
"""
import argparse, csv, json, os, signal, sys, threading, time
from datetime import datetime
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import paho.mqtt.client as mqtt

BROKER, PORT = "localhost", 1883
MQTT_USER = os.environ.get("MQTT_USER", "kria_services")
MQTT_PASS = os.environ.get("MQTT_PASS", "")

T_SENSOR = "hydro/data/esp32b/all"
T_VISION = "hydro/ai/yolo"
T_FAN    = "hydro/cmd/esp32b/fan"
T_PUMP   = "hydro/cmd/esp32b/pump"
T_STATUS = "hydro/vis/system_status"
T_DIAG   = "hydro/vis/diagnostics"
T_CTRL   = "hydro/state/control"
T_PLOT   = "hydro/cmd/fuzzy/plot"

LOG_DIR  = "/home/ubuntu/greenhouse_logs/control"
PLOT_DIR = "/home/ubuntu/node_red_static"

FAN_ON_S, PUMP_ON_S = 15, 180

VISION_FRESH_S      = 45
VISION_STALE_S      = 300
THREAT_WHEN_OFFLINE = 0.0
CONF_MIN            = 0.35
LOG_PERIOD_S        = 10
PRINT_PERIOD_S      = 5

PLOT_PERIOD_S       = 0

THREAT_WEIGHTS = {
    "healthy": 0, "healthy cotton crop": 0, "dead_leaf": 0, "marble": 0,
    "aphids": 100, "armyworm": 100, "cotton-whitefly": 100, "thrips": 100,
    "jassid": 100, "cotton leafhopper": 100, "mealybug": 100,
    "bacterial blight": 100, "xanthomonas campestris pv": 100,
    "curl virus": 100, "leaf curl": 100, "fusarium wilt": 100,
    "grey milddew": 100, "grey mildew": 100, "powdery mildew": 100,
    "leaf spot": 100, "target spot on leaf": 100, "sooty mold": 100,
    "verticillium wilt": 100, "potassium deficiency": 60,
}

def vpd_kpa(t_air_c, rh_pct, leaf_offset_c=0.0):
    """Vapour-pressure deficit in kPa (Tetens equation).

    VPD is the standard horticultural driver of transpiration: the same RH means
    very different evaporative demand at 20 C and at 30 C, so commercial climate
    control targets VPD rather than RH alone. It is LOGGED ONLY here - the
    deployed fan rule still uses RH, exactly as in the evaluated system - but it
    gives an agronomically meaningful variable for the dashboard and the basis
    for VPD-driven rules in future work.

    leaf_offset_c lets leaf temperature be offset from air temperature (leaves
    are typically 1-2 C cooler than air under transpiration); 0 = air VPD.
    """
    if t_air_c is None or rh_pct is None:
        return None
    t_leaf = t_air_c + leaf_offset_c
    svp_leaf = 0.61078 * np.exp((17.27 * t_leaf) / (t_leaf + 237.3))
    svp_air  = 0.61078 * np.exp((17.27 * t_air_c) / (t_air_c + 237.3))
    avp      = svp_air * (rh_pct / 100.0)
    return round(float(svp_leaf - avp), 3)

def vpd_band(v):
    """Common horticultural guidance bands for vegetative/fruiting crops."""
    if v is None:  return "n/a"
    if v < 0.4:    return "too_low_disease_risk"
    if v < 0.8:    return "low_propagation"
    if v <= 1.2:   return "optimal_vegetative"
    if v <= 1.6:   return "high_fruiting"
    return "too_high_stress"

def build():
    hum   = ctrl.Antecedent(np.arange(0, 101, 1), "humidity")
    thr   = ctrl.Antecedent(np.arange(0, 101, 1), "yolo_threat")
    frest = ctrl.Consequent(np.arange(1, 11, 1), "fan_rest")
    hum["dry"]     = fuzz.trapmf(hum.universe, [0, 0, 30, 50])
    hum["optimal"] = fuzz.trimf(hum.universe, [40, 55, 70])
    hum["wet"]     = fuzz.trapmf(hum.universe, [60, 80, 100, 100])
    thr["safe"]    = fuzz.trapmf(thr.universe, [0, 0, 10, 30])
    thr["danger"]  = fuzz.trapmf(thr.universe, [20, 60, 100, 100])
    frest["short"] = fuzz.trimf(frest.universe, [1, 3, 5])
    frest["normal"]= fuzz.trimf(frest.universe, [4, 5, 7])
    frest["long"]  = fuzz.trimf(frest.universe, [6, 8, 10])
    fan = ctrl.ControlSystemSimulation(ctrl.ControlSystem([
        ctrl.Rule(hum["wet"] | thr["danger"], frest["short"]),
        ctrl.Rule(hum["optimal"] & thr["safe"], frest["normal"]),
        ctrl.Rule(hum["dry"] & thr["safe"], frest["long"])]))

    wt    = ctrl.Antecedent(np.arange(0, 51, 1), "water_t")
    prest = ctrl.Consequent(np.arange(5, 46, 1), "pump_rest")
    wt["cold"]     = fuzz.trimf(wt.universe, [0, 0, 20])
    wt["optimal"]  = fuzz.trimf(wt.universe, [18, 22, 26])
    wt["hot"]      = fuzz.trapmf(wt.universe, [24, 30, 50, 50])
    prest["short"] = fuzz.trimf(prest.universe, [5, 5, 15])
    prest["medium"]= fuzz.trimf(prest.universe, [10, 20, 30])
    prest["long"]  = fuzz.trimf(prest.universe, [25, 45, 45])
    pump = ctrl.ControlSystemSimulation(ctrl.ControlSystem([
        ctrl.Rule(wt["hot"], prest["short"]),
        ctrl.Rule(wt["optimal"], prest["medium"]),
        ctrl.Rule(wt["cold"], prest["long"])]))
    return fan, pump, (hum, thr, frest, wt, prest)

def plot_mf(vars_):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(PLOT_DIR, exist_ok=True)
    hum, thr, frest, wt, prest = vars_
    for fname, items in [("fuzzy_fan_live.png", [hum, thr, frest]),
                         ("fuzzy_pump_live.png", [wt, prest])]:
        fig, axes = plt.subplots(len(items), 1, figsize=(7, 2.2 * len(items)))
        for ax, v in zip(np.atleast_1d(axes), items):
            for lbl in v.terms:
                ax.plot(v.universe, v[lbl].mf, label=lbl)
            ax.set_title(v.label); ax.legend(fontsize=7); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, fname), dpi=110); plt.close(fig)
    print("membership plots written to", PLOT_DIR)

def mamdani_fan(hum_v, thr_v, V):
    hum, thr, frest = V[0], V[1], V[2]
    mu = lambda var, lbl, x: fuzz.interp_membership(var.universe, var[lbl].mf, x)
    w_short  = max(mu(hum,"wet",hum_v), mu(thr,"danger",thr_v))
    w_normal = min(mu(hum,"optimal",hum_v), mu(thr,"safe",thr_v))
    w_long   = min(mu(hum,"dry",hum_v),     mu(thr,"safe",thr_v))
    agg = np.fmax(np.fmax(np.fmin(w_short,  frest["short"].mf),
                          np.fmin(w_normal, frest["normal"].mf)),
                          np.fmin(w_long,   frest["long"].mf))
    return agg, {"short": w_short, "normal": w_normal, "long": w_long}

def mamdani_pump(wt_v, V):
    wt, prest = V[3], V[4]
    mu = lambda var, lbl, x: fuzz.interp_membership(var.universe, var[lbl].mf, x)
    w_s, w_m, w_l = mu(wt,"hot",wt_v), mu(wt,"optimal",wt_v), mu(wt,"cold",wt_v)
    agg = np.fmax(np.fmax(np.fmin(w_s, prest["short"].mf),
                          np.fmin(w_m, prest["medium"].mf)),
                          np.fmin(w_l, prest["long"].mf))
    return agg, {"short": w_s, "medium": w_m, "long": w_l}

def plot_live(V, hum_v, thr_v, wt_v, fan_min, pump_min, stamp):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(PLOT_DIR, exist_ok=True)
    hum, thr, frest, wt, prest = V

    def draw_input(ax, var, value, title, unit):
        for lbl in var.terms:
            ax.plot(var.universe, var[lbl].mf, lw=1.4, label=lbl)
            m = fuzz.interp_membership(var.universe, var[lbl].mf, value)
            if m > 0.01:
                ax.plot([value], [m], "ko", ms=4)
        ax.axvline(value, color="k", ls="--", lw=1.2)
        ax.set_title(f"{title}  =  {value:.1f} {unit}", fontsize=9)
        ax.set_ylim(-0.05, 1.05); ax.legend(fontsize=6, loc="upper right"); ax.grid(alpha=.3)

    def draw_output(ax, var, agg, crisp, title, unit):
        for lbl in var.terms:
            ax.plot(var.universe, var[lbl].mf, lw=0.8, ls=":", color="grey")
        ax.fill_between(var.universe, 0, agg, alpha=.45, color="tab:orange",
                        label="aggregated output")
        ax.axvline(crisp, color="k", lw=2, label=f"centroid = {crisp:.2f} {unit}")
        ax.set_title(f"{title}  ->  {crisp:.2f} {unit}", fontsize=9)
        ax.set_ylim(-0.05, 1.05); ax.legend(fontsize=6, loc="upper right"); ax.grid(alpha=.3)

    agg_f, _ = mamdani_fan(hum_v, thr_v, V)
    fig, ax = plt.subplots(3, 1, figsize=(6.2, 6.4))
    draw_input(ax[0], hum, hum_v, "humidity", "%")
    draw_input(ax[1], thr, thr_v, "yolo_threat", "")
    draw_output(ax[2], frest, agg_f, fan_min, "fan_rest", "min")
    fig.suptitle(f"Fan branch - live Mamdani inference   {stamp}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(PLOT_DIR, "fuzzy_fan_live.png"), dpi=105); plt.close(fig)

    agg_p, _ = mamdani_pump(wt_v, V)
    fig, ax = plt.subplots(2, 1, figsize=(6.2, 4.4))
    draw_input(ax[0], wt, wt_v, "nutrient solution temperature", "C")
    draw_output(ax[1], prest, agg_p, pump_min, "pump_rest", "min")
    fig.suptitle(f"Pump branch - live Mamdani inference   {stamp}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(PLOT_DIR, "fuzzy_pump_live.png"), dpi=105); plt.close(fig)

def threat_from_payload(payload: str):
    """Returns (threat 0-100, label, n_detections). Accepts the new JSON summary
    and, for compatibility, the v1 plain-text message."""
    payload = payload.strip()
    if payload.startswith("{"):
        try:
            d = json.loads(payload)
        except json.JSONDecodeError:
            return 0.0, "parse_error", 0
        dets = d.get("detections", [])
        best, label = 0.0, "none"
        for det in dets:
            cls  = str(det.get("class", "")).strip().lower()
            conf = float(det.get("conf", 0))
            if conf < CONF_MIN:
                continue
            w = THREAT_WEIGHTS.get(cls)
            if w is None:
                print(f"[threat] unknown class {cls!r} - add it to THREAT_WEIGHTS")
                continue
            score = w * conf
            if score > best:
                best, label = score, cls
        return min(best, 100.0), label, len(dets)

    low = payload.lower()
    for cls, w in THREAT_WEIGHTS.items():
        if cls in low and w > 0:
            return float(w), cls, 1
    return 0.0, "healthy" if "healthy" in low else "unknown", 1 if low else 0

class Controller:
    def __init__(self, args):
        self.args = args
        self.fan_sim, self.pump_sim, self.vars = build()
        self.st = dict(h=60.0, nt=22.0, t=None, lx=None, co2=None,
                       threat=0.0, vlabel="init", vstate="OFFLINE", ndet=0, vision_age_s=0,
                       last_vision=0.0, fan_rest=300, pump_rest=1200,
                       fan_mode="OFF", pump_mode="OFF",
                       fan_next=time.time(), pump_next=time.time(),
                       fan_ms=0.0, pump_ms=0.0, vpd=None, vpd_band="n/a")
        self.last_log = 0.0
        self.last_print = 0.0
        self.last_plot = 0.0
        self.plotting = False
        self.plot_request = False
        self.cycles = 0
        os.makedirs(LOG_DIR, exist_ok=True)
        self.cli = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                               client_id="kria_fuzzy_v2", clean_session=True)
        if MQTT_PASS:
            self.cli.username_pw_set(MQTT_USER, MQTT_PASS)
        self.cli.on_connect = self.on_connect
        self.cli.on_message = self.on_message

    def on_connect(self, c, u, flags, rc, props=None):
        if rc == 0:
            print("MQTT connected"); c.subscribe([(T_SENSOR, 0), (T_VISION, 0), (T_PLOT, 0)])
        else:
            print("MQTT connect failed:", rc)

    def on_message(self, c, u, msg):
        p = msg.payload.decode(errors="replace")
        if msg.topic == T_SENSOR:
            try: d = json.loads(p)
            except json.JSONDecodeError: return
            for k in ("t", "h", "lx", "nt", "co2"):
                if k in d: self.st[k] = float(d[k])
        elif msg.topic == T_PLOT:
            self.plot_request = True
            print("plot requested")
        elif msg.topic == T_VISION:
            thr, lbl, n = threat_from_payload(p)
            self.st.update(threat=thr, vlabel=lbl, ndet=n, last_vision=time.time())

    def compute(self):
        now = time.time()
        age = now - self.st["last_vision"] if self.st["last_vision"] else 1e9
        if age <= VISION_FRESH_S:
            self.st["vstate"], threat_in = "FRESH", self.st["threat"]
        elif age <= VISION_STALE_S:
            self.st["vstate"], threat_in = "STALE", self.st["threat"]
        else:
            self.st["vstate"], threat_in = "OFFLINE", THREAT_WHEN_OFFLINE
            self.st["vlabel"] = "offline"
        self.st["vision_age_s"] = int(min(age, 99999))
        self.st["vpd"]  = vpd_kpa(self.st["t"], self.st["h"])
        self.st["vpd_band"] = vpd_band(self.st["vpd"])

        if self.args.mode == "fuzzy":
            t0 = time.perf_counter()
            self.fan_sim.input["humidity"] = float(np.clip(self.st["h"], 0, 100))
            self.fan_sim.input["yolo_threat"] = float(np.clip(threat_in, 0, 100))
            self.fan_sim.compute()
            self.st["fan_rest"] = int(self.fan_sim.output["fan_rest"] * 60)
            self.st["fan_ms"] = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            self.pump_sim.input["water_t"] = float(np.clip(self.st["nt"], 0, 50))
            self.pump_sim.compute()
            self.st["pump_rest"] = int(self.pump_sim.output["pump_rest"] * 60)
            self.st["pump_ms"] = (time.perf_counter() - t0) * 1000
        else:
            self.st["fan_rest"]  = int(self.args.fan_rest * 60)
            self.st["pump_rest"] = int(self.args.pump_rest * 60)
            self.st["fan_ms"] = self.st["pump_ms"] = 0.0
        return threat_in

    def actuate(self):
        now, switched = time.time(), []
        for name, on_s, cmd in (("fan", FAN_ON_S, T_FAN), ("pump", PUMP_ON_S, T_PUMP)):
            mode, nxt = self.st[f"{name}_mode"], self.st[f"{name}_next"]
            if now < nxt:
                continue
            if mode == "ON":
                self.st[f"{name}_mode"] = "OFF"; self.st[f"{name}_next"] = now + self.st[f"{name}_rest"]
                self.cli.publish(cmd, f"0:fz{int(now)}"); switched.append(f"{name}:OFF")
            else:
                self.st[f"{name}_mode"] = "ON";  self.st[f"{name}_next"] = now + on_s
                self.cli.publish(cmd, f"1:fz{int(now)}"); switched.append(f"{name}:ON")
        return switched

    def log(self, threat_in, switched):
        day = datetime.now().strftime("%Y-%m-%d")
        path = os.path.join(LOG_DIR, f"control_{day}.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["ts", "mode", "humidity", "nutrient_t", "air_t", "lux", "co2",
                            "vpd_kpa", "vpd_band",
                            "vision_state", "vision_age_s", "vision_label", "n_det",
                            "threat_raw", "threat_used",
                            "fan_rest_s", "pump_rest_s", "fan_mode", "pump_mode",
                            "fan_compute_ms", "pump_compute_ms", "switched"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), self.args.mode,
                        self.st["h"], self.st["nt"], self.st["t"], self.st["lx"], self.st["co2"],
                        self.st.get("vpd"), self.st.get("vpd_band", "n/a"),
                        self.st["vstate"], self.st.get("vision_age_s", 0),
                        self.st["vlabel"], self.st["ndet"],
                        round(self.st["threat"], 1), round(threat_in, 1),
                        self.st["fan_rest"], self.st["pump_rest"],
                        self.st["fan_mode"], self.st["pump_mode"],
                        round(self.st["fan_ms"], 3), round(self.st["pump_ms"], 3),
                        "|".join(switched)])

    def publish_state(self, threat_in):
        self.cli.publish(T_CTRL, json.dumps({
            "mode": self.args.mode, "humidity": self.st["h"], "nutrient_t": self.st["nt"],
            "vpd_kpa": self.st.get("vpd"), "vpd_band": self.st.get("vpd_band"),
            "vision_state": self.st["vstate"], "vision_age_s": self.st.get("vision_age_s", 0),
            "vision_label": self.st["vlabel"],
            "threat_used": round(threat_in, 1),
            "fan_rest_s": self.st["fan_rest"], "pump_rest_s": self.st["pump_rest"],
            "fan_mode": self.st["fan_mode"], "pump_mode": self.st["pump_mode"],
            "fan_compute_ms": round(self.st["fan_ms"], 3)}))
        fl = max(0, int(self.st["fan_next"] - time.time()))
        pl = max(0, int(self.st["pump_next"] - time.time()))
        self.cli.publish(T_STATUS,
            f"Fan:{self.st['fan_mode']}[{fl//60:02d}:{fl%60:02d}] | "
            f"Pump:{self.st['pump_mode']}[{pl//60:02d}:{pl%60:02d}] | "
            f"Vision:[{self.st['vstate']}/{self.st['vlabel']}] | "
            f"RH:{self.st['h']:.1f}% | VPD:{self.st.get('vpd')}kPa({self.st.get('vpd_band')}) | "
            f"NutT:{self.st['nt']:.1f}C | mode:{self.args.mode}")

    @staticmethod
    def _v(x, unit="", nd=1):
        return "  --  " if x is None else f"{x:.{nd}f}{unit}"

    def print_status(self, threat_in, switched):
        st, now = self.st, time.time()
        fl = max(0, int(st["fan_next"] - now)); pl = max(0, int(st["pump_next"] - now))
        on = lambda m: "ON " if m == "ON" else "OFF"
        bar = "=" * 72
        print(f"\n{bar}")
        print(f" {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   mode: {self.args.mode.upper():<6}"
              f"   cycle: {self.cycles}   uptime: {int(now - self.t_start)}s")
        print(f"{'-'*72}")
        print(f"  AIR         temperature {self._v(st['t'],' C')}      humidity {self._v(st['h'],' %')}")
        print(f"              VPD {self._v(st.get('vpd'),' kPa',2):<12} [{st.get('vpd_band','n/a')}]")
        print(f"  ROOT ZONE   nutrient solution {self._v(st['nt'],' C',2)}")
        print(f"  LIGHT/AIR   illuminance {self._v(st['lx'],' lx',0):<14} CO2 {self._v(st['co2'],' ppm',0)}")
        print(f"{'-'*72}")
        print(f"  VISION      state {st['vstate']:<8} age {st.get('vision_age_s',0)}s"
              f"   label '{st['vlabel']}'   detections {st['ndet']}")
        print(f"  CROP THREAT detected {st['threat']:.1f} -> used by controller {threat_in:.1f}  (0-100)")
        print(f"{'-'*72}")
        print(f"  FAN         {on(st['fan_mode'])}   rest {st['fan_rest']:>4}s ({st['fan_rest']/60:.1f} min)"
              f"   next in {fl//60:02d}:{fl%60:02d}   inference {st['fan_ms']:.2f} ms")
        print(f"  PUMP        {on(st['pump_mode'])}   rest {st['pump_rest']:>4}s ({st['pump_rest']/60:.1f} min)"
              f"   next in {pl//60:02d}:{pl%60:02d}   inference {st['pump_ms']:.2f} ms")
        if switched:
            print(f"  >> SWITCHED {', '.join(switched)}")
        print(bar)

    def maybe_plot(self, threat_in):
        """Redraw the live inference plots in a worker thread so the 1 s control
        loop is never delayed by matplotlib."""
        if self.plotting: return
        due = PLOT_PERIOD_S and (time.time() - self.last_plot >= PLOT_PERIOD_S)
        if not (due or self.plot_request): return
        self.plot_request = False
        self.last_plot = time.time(); self.plotting = True
        args = (float(np.clip(self.st["h"], 0, 100)), float(np.clip(threat_in, 0, 100)),
                float(np.clip(self.st["nt"], 0, 50)),
                self.st["fan_rest"] / 60.0, self.st["pump_rest"] / 60.0,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        def work():
            try: plot_live(self.vars, *args)
            except Exception as e: print("plot error:", e)
            finally: self.plotting = False
        threading.Thread(target=work, daemon=True).start()

    def run(self):
        self.t_start = time.time()
        self.cli.connect(BROKER, PORT, 60); self.cli.loop_start()
        print(f"\nMamdani fuzzy controller v2  |  mode: {self.args.mode}  |  "
              f"fan ON {FAN_ON_S}s, pump ON {PUMP_ON_S}s")
        print(f"logging to {LOG_DIR}/control_<date>.csv   -   Ctrl+C to stop")
        try:
            while True:
                threat_in = self.compute()
                switched  = self.actuate()
                self.publish_state(threat_in)
                self.cycles += 1
                self.maybe_plot(threat_in)
                if switched or time.time() - self.last_log >= LOG_PERIOD_S:
                    self.last_log = time.time(); self.log(threat_in, switched)
                if switched or time.time() - self.last_print >= PRINT_PERIOD_S:
                    self.last_print = time.time(); self.print_status(threat_in, switched)
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nstopping: switching actuators off")
            self.cli.publish(T_FAN, "0:shutdown"); self.cli.publish(T_PUMP, "0:shutdown")
            time.sleep(0.5); self.cli.loop_stop(); self.cli.disconnect()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fuzzy", "fixed", "tuned"], default="fuzzy")
    ap.add_argument("--fan-rest",  type=float, default=3.0,  help="minutes, for fixed/tuned")
    ap.add_argument("--pump-rest", type=float, default=10.0, help="minutes, for fixed/tuned")
    ap.add_argument("--plot-mf", action="store_true", help="write static membership plots and exit")
    ap.add_argument("--plot-every", type=int, default=None,
                    help="also render live plots every N seconds (default: on demand only)")
    a = ap.parse_args()
    if a.plot_mf:
        plot_mf(build()[2]); sys.exit(0)
    if a.plot_every is not None:
        PLOT_PERIOD_S = a.plot_every
    if not MQTT_PASS:
        sys.exit("set MQTT_PASS first:  export MQTT_PASS='yourpass'")
    Controller(a).run()
