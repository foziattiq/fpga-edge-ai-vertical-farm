#include <WiFi.h>
#include <WiFiMulti.h>
#include <PubSubClient.h>
#include <Wire.h>
#include <DHT.h>
#include <BH1750.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <ArduinoOTA.h>
#include <ArduinoJson.h>
#include "secrets.h"

#define ENABLE_CO2 1
#define CO2_RX_PIN 18
#define CO2_TX_PIN 17
HardwareSerial SerialCO2(1);
static const byte CMD_READ_CO2[9] = {0xFF,0x01,0x86,0x00,0x00,0x00,0x00,0x00,0x79};
static const byte CMD_ZERO_CAL[9] = {0xFF,0x01,0x87,0x00,0x00,0x00,0x00,0x00,0x78};
static const byte CMD_ABC_OFF[9]  = {0xFF,0x01,0x79,0x00,0x00,0x00,0x00,0x00,0x86};
static const byte CMD_ABC_ON[9]   = {0xFF,0x01,0x79,0xA0,0x00,0x00,0x00,0x00,0xE6};

#define CO2_ABC_ENABLED 0

#define BH1750_ADDR_OVERRIDE 0

#define I2C_SDA 8
#define I2C_SCL 9
#define DHT_PIN 4
#define DS_PIN  5
#define RELAY_PUMP 6
#define RELAY_LED  7
#define RELAY_FAN  15
#define RELAY_ON  LOW
#define RELAY_OFF HIGH

#define NODE_ID "ESP32B_Env"
#define T_CMD   "hydro/cmd/esp32b/"
#define T_DATA  "hydro/data/esp32b/all"
#define T_RELAY "hydro/state/esp32b/relay"
#define T_RUN   "hydro/state/esp32b/runtime"
#define T_HEALTH "hydro/health/esp32b"
#define T_AVAIL "hydro/state/esp32b/availability"

const unsigned long SENSOR_MS = 10000, HEALTH_MS = 60000, LCD_MS = 3000;
const unsigned long WIFI_RETRY_MS = 10000, MQTT_RETRY_MS = 5000;

WiFiServer logServer(23); WiFiClient logClient;
class NetLog : public Print {
  static const int N = 60, W = 128;
  char ring[N][W]; char line[W]; int len = 0; uint32_t count = 0;
  void send(const char* t) { if (logClient.connected()) logClient.write((const uint8_t*)t, strlen(t)); }
public:
  using Print::write;
  size_t write(uint8_t c) override {
    Serial.write(c);
    if (c == '\r') return 1;
    if (c != '\n') { if (len < W - 16) line[len++] = c; return 1; }
    line[len] = 0; len = 0;
    if (!line[0]) return 1;
    uint32_t s = millis() / 1000; char out[W];
    snprintf(out, sizeof(out), "%02u:%02u:%02u %s\r\n", (unsigned)(s/3600), (unsigned)(s/60%60), (unsigned)(s%60), line);
    if (strncmp(line, "T=", 2) && strncmp(line, "MQTT: failed", 12))
      strcpy(ring[count++ % N], out);
    send(out);
    return 1;
  }
  void handle() {
    WiFiClient c = logServer.accept();
    if (!c) return;
    logClient.stop(); logClient = c;
    send("--- ESP32B-Env log, earlier events ---\r\n");
    for (uint32_t i = count > N ? count - N : 0; i < count; i++) send(ring[i % N]);
    send("--- live ---\r\n");
  }
} Log;

const unsigned long FB_ON_MS[2]  = { 3UL*60000,  3UL*60000 };
const unsigned long FB_OFF_MS[2] = { 10UL*60000, 20UL*60000 };
const unsigned long LINK_LOST_MS = 60000;
const unsigned long CMD_SILENT_MS = 15UL*60000;
const unsigned long MAX_ON_MS    = 5UL*60000;
bool fallback = false;
unsigned long tLinkOk = 0, tLastCmd = 0;
uint32_t fallbackCount = 0, maxOnTrips = 0;

WiFiMulti wifiMulti; WiFiClient net; PubSubClient mqtt(net);
DHT dht(DHT_PIN, DHT22); BH1750 bh1750;
OneWire oneWire(DS_PIN); DallasTemperature ds18(&oneWire);

float curT = NAN, curH = NAN, curLux = NAN, curNut = NAN;
int   curCO2 = -1;
bool  okDht = false, okLux = false, okDs = false, okCo2 = false;
uint32_t pubSeq = 0, wifiReconnects = 0, mqttConnects = 0, sensorErrors = 0;
unsigned long tSensor = 0, tHealth = 0, tWifiTry = 0, tMqttTry = 0;
bool wifiWasUp = false, wifiEverUp = false, otaStarted = false;
uint8_t bhAddr = 0; uint32_t co2Errors = 0;
uint8_t luxFailStreak = 0, dsFailStreak = 0;
uint32_t luxReinits = 0, dsReinits = 0;

struct Relay { uint8_t pin; const char* name; bool on; uint32_t sinceMs; uint32_t totalOnS; uint32_t switches; };
Relay relays[3] = { {RELAY_FAN,"fan",false,0,0,0}, {RELAY_PUMP,"pump",false,0,0,0}, {RELAY_LED,"led",false,0,0,0} };

void publishDoc(const char* topic, JsonDocument& d, bool retain=false) {
  if (!mqtt.connected()) return;
  d["node"] = NODE_ID; d["seq"] = ++pubSeq; d["ms"] = millis();
  char buf[512]; size_t n = serializeJson(d, buf, sizeof(buf));
  mqtt.publish(topic, (const uint8_t*)buf, n, retain);
}

void publishRuntime() {
  StaticJsonDocument<256> d;
  for (auto &r : relays) {
    uint32_t extra = r.on ? (millis() - r.sinceMs) / 1000 : 0;
    d[String(r.name) + "_on_s"] = r.totalOnS + extra;
    d[String(r.name) + "_sw"]   = r.switches;
  }
  publishDoc(T_RUN, d, true);
}

void setRelay(Relay &r, bool on, const char* id, uint32_t rxMs) {
  if (r.on != on) {
    if (r.on) r.totalOnS += (millis() - r.sinceMs) / 1000;
    r.on = on; r.sinceMs = millis(); r.switches++;
  }
  digitalWrite(r.pin, on ? RELAY_ON : RELAY_OFF);
  StaticJsonDocument<192> d;
  d["relay"] = r.name; d["state"] = on ? 1 : 0;
  if (id && id[0]) d["id"] = id;
  d["rx_ms"] = rxMs; d["act_ms"] = millis();
  d["on_s"] = r.totalOnS; d["sw"] = r.switches;
  publishDoc(T_RELAY, d);
  Log.printf("RELAY %s=%d id=%s\n", r.name, on ? 1 : 0, (id ? id : ""));
}

void mqttCallback(char* topic, byte* payload, unsigned int len) {
  uint32_t rx = millis();
  char msg[32]; unsigned int n = (len < sizeof(msg)-1) ? len : sizeof(msg)-1;
  memcpy(msg, payload, n); msg[n] = 0;
  char* id = strchr(msg, ':'); if (id) { *id = 0; id++; } else id = (char*)"";
  bool on = (msg[0] == '1');
  String t(topic);
  for (auto &r : relays)
    if (t == String(T_CMD) + r.name) {
      if (&r != &relays[2]) {
        tLastCmd = rx;
        if (fallback) {
          fallback = false; Log.println("FALLBACK: ended, KR260 command received");
          for (int i = 0; i < 2; i++) if (relays[i].on) setRelay(relays[i], false, "fb_end", rx);
        }
      }
      setRelay(r, on, id, rx); return;
    }
}

void handleLocalControl() {
  unsigned long now = millis();
  if (mqtt.connected()) tLinkOk = now;
  if (!fallback && (now - tLinkOk > LINK_LOST_MS || now - tLastCmd > CMD_SILENT_MS)) {
    fallback = true; fallbackCount++;
    Log.println("FALLBACK: KR260 lost, grower schedule active");
    for (int i = 0; i < 2; i++) { setRelay(relays[i], false, "fb_start", now); relays[i].sinceMs = now; }
  }
  for (int i = 0; i < 2; i++) {
    Relay &r = relays[i]; unsigned long held = now - r.sinceMs;
    if (fallback) { if (held >= (r.on ? FB_ON_MS[i] : FB_OFF_MS[i])) setRelay(r, !r.on, "fallback", now); }
    else if (r.on && held >= MAX_ON_MS) { maxOnTrips++; setRelay(r, false, "max_on", now); }
  }
}

void scanI2C() {
  Log.print("I2C scan:");
  uint8_t found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) { Log.printf(" 0x%02X", a); found++; }
  }
  if (!found) Log.print(" no devices responded");
  Log.printf("   (%d found)\n", found);
}

bool initBH1750() {
#if BH1750_ADDR_OVERRIDE
  bhAddr = bh1750.begin(BH1750::CONTINUOUS_HIGH_RES_MODE, BH1750_ADDR_OVERRIDE) ? BH1750_ADDR_OVERRIDE : 0;
#else
  bhAddr = 0;
  for (uint8_t a : {0x23, 0x5C})
    if (bh1750.begin(BH1750::CONTINUOUS_HIGH_RES_MODE, a)) { bhAddr = a; break; }
#endif
  if (bhAddr) Log.printf("BH1750: ready at 0x%02X\n", bhAddr);
  else        Log.println("BH1750: not responding (check 3V3, GND and SDA/SCL)");
  return bhAddr != 0;
}

int readCO2Raw() {
  while (SerialCO2.available()) SerialCO2.read();
  SerialCO2.write(CMD_READ_CO2, 9);
  byte r[9]; unsigned long t0 = millis(); int i = 0;
  while (i < 9 && millis() - t0 < 200) if (SerialCO2.available()) r[i++] = SerialCO2.read();
  if (i != 9) return -1;
  byte sum = 0; for (int k = 1; k < 8; k++) sum += r[k];
  byte csum = (byte)(0xFF - sum) + 1;
  if (r[0] != 0xFF || r[1] != 0x86 || r[8] != csum) return -1;
  int ppm = (r[2] << 8) | r[3];
  return (ppm > 0 && ppm < 10000) ? ppm : -1;
}

void sendCO2Cmd(const byte* c, const char* what) {
  SerialCO2.write(c, 9);
  Log.printf("CO2: sent %s\n", what);
}

void readSensors() {
  float h = dht.readHumidity(), t = dht.readTemperature();
  okDht = !(isnan(h) || isnan(t));
  if (okDht) { curH = h; curT = t; } else sensorErrors++;

  float lx = bh1750.readLightLevel();
  okLux = (!isnan(lx) && lx >= 0);
  if (okLux) { curLux = lx; luxFailStreak = 0; }
  else {
    sensorErrors++;
    if (++luxFailStreak >= 3) { luxFailStreak = 0; luxReinits++; initBH1750(); }
  }

  ds18.requestTemperatures();
  float nt = ds18.getTempCByIndex(0);
  okDs = (!isnan(nt) && nt > -100 && nt < 85);
  if (okDs) { curNut = nt; dsFailStreak = 0; }
  else {
    sensorErrors++;
    if (++dsFailStreak >= 3) {
      dsFailStreak = 0; dsReinits++; ds18.begin();
      Log.printf("DS18B20: re-init, devices found = %d\n", ds18.getDeviceCount());
    }
  }

#if ENABLE_CO2
  int c = readCO2Raw();
  okCo2 = (c > 0);
  if (okCo2) curCO2 = c; else { curCO2 = -1; sensorErrors++; co2Errors++; }
#else
  okCo2 = false; curCO2 = -1;
#endif

  StaticJsonDocument<384> d;
  if (okDht) { d["t"] = curT; d["h"] = curH; }
  if (okLux) d["lx"] = curLux;
  if (okDs)  d["nt"] = curNut;
  if (okCo2) d["co2"] = curCO2;
  d["ok"] = String(okDht?"t":"-") + (okLux?"l":"-") + (okDs?"n":"-") + (okCo2?"c":"-");
  publishDoc(T_DATA, d);

  Log.printf("T=%.1f H=%.1f Lux=%.0f Nut=%.2f CO2=%d  ok=%d%d%d%d\n",
                curT, curH, curLux, curNut, curCO2, okDht, okLux, okDs, okCo2);
}

void publishHealth() {
  StaticJsonDocument<512> d;
  d["uptime_s"] = millis()/1000; d["rssi"] = WiFi.RSSI();
  d["wifi_reconnects"] = wifiReconnects; d["mqtt_connects"] = mqttConnects;
  d["sensor_errors"] = sensorErrors; d["free_heap"] = ESP.getFreeHeap();
  d["co2_enabled"] = (bool)ENABLE_CO2;
  d["co2_errors"] = co2Errors;
  d["bh1750_addr"] = bhAddr;
  d["lux_reinits"] = luxReinits;
  d["ds_reinits"]  = dsReinits;
  d["ds_devices"]  = ds18.getDeviceCount();
  d["fallback"] = fallback; d["fallbacks"] = fallbackCount; d["max_on_trips"] = maxOnTrips;
  publishDoc(T_HEALTH, d);
  publishRuntime();
}

void handleWifi() {
  bool up = WiFi.status() == WL_CONNECTED;
  if (up && !wifiWasUp) {
    if (wifiEverUp) wifiReconnects++;
    wifiEverUp = true;
    Log.print("WIFI: "); Log.println(WiFi.localIP());
    if (!otaStarted) { ArduinoOTA.begin(); logServer.begin(); otaStarted = true; }
  }
  if (!up && millis() - tWifiTry > WIFI_RETRY_MS) { tWifiTry = millis(); wifiMulti.run(3000); }
  wifiWasUp = up;
}

void handleMqtt() {
  if (WiFi.status() != WL_CONNECTED) return;
  if (mqtt.connected()) { mqtt.loop(); return; }
  if (millis() - tMqttTry < MQTT_RETRY_MS) return;
  tMqttTry = millis();
  bool ok = strlen(MQTT_USER) > 0
    ? mqtt.connect(NODE_ID, MQTT_USER, MQTT_PASS, T_AVAIL, 1, true, "offline")
    : mqtt.connect(NODE_ID, T_AVAIL, 1, true, "offline");
  if (!ok) { Log.printf("MQTT: failed rc=%d\n", mqtt.state()); return; }
  mqttConnects++; Log.println("MQTT: connected");
  mqtt.publish(T_AVAIL, "online", true);
  for (auto &r : relays) mqtt.subscribe((String(T_CMD) + r.name).c_str(), 1);
  publishRuntime();
}

void setup() {
  for (auto &r : relays) { pinMode(r.pin, OUTPUT); digitalWrite(r.pin, RELAY_OFF); }
  Serial.begin(115200); delay(1500);
  Log.println("\n=== ESP32B Environment Node (fallback schedule) ===");

  Wire.begin(I2C_SDA, I2C_SCL);
  dht.begin();
  ds18.begin();

  scanI2C();
  initBH1750();

#if ENABLE_CO2
  SerialCO2.begin(9600, SERIAL_8N1, CO2_RX_PIN, CO2_TX_PIN);
  delay(100);
  sendCO2Cmd(CO2_ABC_ENABLED ? CMD_ABC_ON : CMD_ABC_OFF,
             CO2_ABC_ENABLED ? "ABC on (self-corrects baseline every 24 h)" : "ABC off");
  Log.println("CO2: raw UART mode. Serial commands: z = zero-calibrate (fresh air only),");
  Log.println("     a = ABC on, b = ABC off");
#endif

  WiFi.mode(WIFI_STA);
  wifiMulti.addAP(WIFI_SSID_A, WIFI_PASS_A);
  if (strlen(WIFI_SSID_B) > 0) wifiMulti.addAP(WIFI_SSID_B, WIFI_PASS_B);
  uint32_t t0 = millis();
  while (wifiMulti.run(3000) != WL_CONNECTED && millis() - t0 < 8000) delay(200);

  mqtt.setServer(MQTT_BROKER_IP, 1883);
  mqtt.setCallback(mqttCallback);
  mqtt.setKeepAlive(15); mqtt.setSocketTimeout(2); mqtt.setBufferSize(640);

  ArduinoOTA.setHostname("ESP32B-Env");
  ArduinoOTA.setPassword(OTA_PASS);
  ArduinoOTA.onStart([]() { for (auto &r : relays) digitalWrite(r.pin, RELAY_OFF); });
}

void loop() {
  if (otaStarted) { ArduinoOTA.handle(); Log.handle(); }
  handleWifi();
  handleMqtt();
  handleLocalControl();
  if (millis() - tSensor >= SENSOR_MS) { tSensor = millis(); readSensors(); }
  if (millis() - tHealth >= HEALTH_MS) { tHealth = millis(); publishHealth(); }
#if ENABLE_CO2
  if (Serial.available()) {
    char c = Serial.read(); while (Serial.available()) Serial.read();
    if      (c == 'z') sendCO2Cmd(CMD_ZERO_CAL, "ZERO CALIBRATION (current air = 400 ppm)");
    else if (c == 'a') sendCO2Cmd(CMD_ABC_ON,  "ABC on");
    else if (c == 'b') sendCO2Cmd(CMD_ABC_OFF, "ABC off");
  }
#endif
}
