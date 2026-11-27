#include <WiFi.h>
#include <WiFiMulti.h>
#include <PubSubClient.h>
#include <Preferences.h>
#include <ArduinoJson.h>
#include <ArduinoOTA.h>
#include "esp_timer.h"
#include "secrets.h"

#define RELAY_FWD_PIN 26
#define RELAY_REV_PIN 32
#define RELAY_BRK_PIN 33
#define RELAY_ON  LOW
#define RELAY_OFF HIGH

#define NODE_ID     "ESP32A_Frame"
#define T_CMD_MOTOR "hydro/cmd/esp32a/motor"
#define T_SET_FWD   "hydro/cmd/esp32a/set_fwd_ms"
#define T_SET_REV   "hydro/cmd/esp32a/set_rev_ms"
#define T_MOTOR_ACK "hydro/state/esp32a/motor"
#define T_SETTINGS  "hydro/state/esp32a/settings"
#define T_STATUS    "hydro/state/esp32a/status"
#define T_AVAIL     "hydro/state/esp32a/availability"

#define MIN_RUN_MS        1000UL
#define MAX_RUN_MS        60000UL

#define DEFAULT_FWD_MS    20000UL
#define DEFAULT_REV_MS    20000UL
#define SETTINGS_VERSION  2
#define STOP_ON_LINK_LOSS 1
#define WIFI_RETRY_MS     10000UL
#define MQTT_RETRY_MS     5000UL
#define STATUS_MS         30000UL

WiFiMulti wifiMulti;
WiFiClient net;
PubSubClient mqtt(net);
Preferences prefs;

portMUX_TYPE motorMux = portMUX_INITIALIZER_UNLOCKED;
esp_timer_handle_t stopTimer = nullptr;
volatile bool     motorRunning = false;
volatile char     motorState   = 'I';
volatile bool     timeoutFired = false;
volatile uint32_t motorStartMs = 0;
volatile uint32_t timeoutAtMs  = 0;
uint32_t fwdMs = DEFAULT_FWD_MS, revMs = DEFAULT_REV_MS;

uint32_t pubSeq = 0, wifiReconnects = 0, mqttConnects = 0;
uint32_t lastWifiTry = 0, lastMqttTry = 0, lastStatus = 0;
bool wifiWasUp = false, wifiEverUp = false, otaStarted = false, pendingLinkLostAck = false;
uint32_t linkLostRunMs = 0;
String lastEvent = "BOOT";

void relaysStop() {
  digitalWrite(RELAY_BRK_PIN, RELAY_ON);
  digitalWrite(RELAY_FWD_PIN, RELAY_OFF);
  digitalWrite(RELAY_REV_PIN, RELAY_OFF);
}

void onStopTimer(void*) {
  relaysStop();
  portENTER_CRITICAL(&motorMux);
  motorRunning = false; motorState = 'I'; timeoutAtMs = millis(); timeoutFired = true;
  portEXIT_CRITICAL(&motorMux);
}

bool linkUp() { return WiFi.status() == WL_CONNECTED && mqtt.connected(); }

void publishDoc(const char* topic, JsonDocument& doc, bool retain = false) {
  if (!mqtt.connected()) return;
  doc["node"] = NODE_ID;
  doc["seq"]  = ++pubSeq;
  doc["ms"]   = millis();
  char buf[320];
  size_t n = serializeJson(doc, buf, sizeof(buf));
  mqtt.publish(topic, (const uint8_t*)buf, n, retain);
}

void ackMotor(const char* event, const char* id, uint32_t rxMs, uint32_t runMs) {
  lastEvent = event;
  StaticJsonDocument<256> d;
  d["event"] = event;
  if (id && id[0]) d["id"] = id;
  if (rxMs) d["rx_ms"] = rxMs;
  d["act_ms"] = millis();
  d["run_ms"] = runMs;
  d["fwd_ms"] = fwdMs; d["rev_ms"] = revMs;
  publishDoc(T_MOTOR_ACK, d);
  Serial.printf("MOTOR %s id=%s run=%lu ms\n", event, (id ? id : ""), (unsigned long)runMs);
}

void publishSettings() {
  StaticJsonDocument<128> d; d["fwd"] = fwdMs; d["rev"] = revMs;
  publishDoc(T_SETTINGS, d, true);
}

void publishStatus() {
  StaticJsonDocument<256> d;
  d["uptime_s"]        = millis() / 1000;
  d["rssi"]            = WiFi.RSSI();
  d["wifi_reconnects"] = wifiReconnects;
  d["mqtt_connects"]   = mqttConnects;
  d["free_heap"]       = ESP.getFreeHeap();
  d["motor"]           = String((char)motorState);
  d["fwd_ms"] = fwdMs; d["rev_ms"] = revMs;
  d["last_event"]      = lastEvent;
  publishDoc(T_STATUS, d);
}

void stopMotor(const char* reason, const char* id, uint32_t rxMs) {
  esp_timer_stop(stopTimer);
  bool was = motorRunning;
  relaysStop();
  portENTER_CRITICAL(&motorMux); motorRunning = false; motorState = 'I'; portEXIT_CRITICAL(&motorMux);
  ackMotor(reason, id, rxMs, was ? millis() - motorStartMs : 0);
}

void startMotor(char dir, const char* id, uint32_t rxMs) {
  esp_timer_stop(stopTimer);
  if (motorRunning) { relaysStop(); delay(10); }
  digitalWrite(RELAY_BRK_PIN, RELAY_OFF);
  delay(5);
  digitalWrite(dir == 'F' ? RELAY_FWD_PIN : RELAY_REV_PIN, RELAY_ON);
  uint32_t runFor = (dir == 'F') ? fwdMs : revMs;
  portENTER_CRITICAL(&motorMux);
  motorStartMs = millis(); motorRunning = true; motorState = dir; timeoutFired = false;
  portEXIT_CRITICAL(&motorMux);
  esp_timer_start_once(stopTimer, (uint64_t)runFor * 1000ULL);
  ackMotor(dir == 'F' ? "FWD" : "REV", id, rxMs, 0);
}

void mqttCallback(char* topic, byte* payload, unsigned int len) {
  uint32_t rx = millis();
  char msg[48]; unsigned int n = (len < sizeof(msg) - 1) ? len : sizeof(msg) - 1;
  memcpy(msg, payload, n); msg[n] = '\0';
  char* id = strchr(msg, ':');
  if (id) { *id = '\0'; id++; } else id = (char*)"";

  if (strcmp(topic, T_CMD_MOTOR) == 0) {
    if      (strcmp(msg, "FWD") == 0)  startMotor('F', id, rx);
    else if (strcmp(msg, "REV") == 0)  startMotor('R', id, rx);
    else if (strcmp(msg, "STOP") == 0) stopMotor("STOP", id, rx);
    else                               ackMotor("REJECT", id, rx, 0);
    return;
  }
  bool isFwd = strcmp(topic, T_SET_FWD) == 0, isRev = strcmp(topic, T_SET_REV) == 0;
  if (isFwd || isRev) {
    char* end; double v = strtod(msg, &end);
    if (end == msg || v < MIN_RUN_MS || v > MAX_RUN_MS) {
      ackMotor("REJECT_SETTING", id, rx, 0);
      Serial.printf("CONFIG rejected: '%s' (allowed %lu-%lu ms)\n", msg, MIN_RUN_MS, MAX_RUN_MS);
      return;
    }

    uint32_t nv = (uint32_t)v;
    if ((isFwd && nv == fwdMs) || (isRev && nv == revMs)) return;
    prefs.begin("gh-config", false);
    if (isFwd) { fwdMs = nv; prefs.putULong("fwd_ms", fwdMs); }
    else       { revMs = nv; prefs.putULong("rev_ms", revMs); }
    prefs.end();
    publishSettings();
    Serial.printf("CONFIG: FWD=%lu REV=%lu ms\n", (unsigned long)fwdMs, (unsigned long)revMs);
  }
}

void handleWifi() {
  bool up = WiFi.status() == WL_CONNECTED;
  if (up && !wifiWasUp) {
    if (wifiEverUp) wifiReconnects++;
    wifiEverUp = true;
    Serial.print("WIFI: connected, IP "); Serial.println(WiFi.localIP());
    if (!otaStarted) { ArduinoOTA.begin(); otaStarted = true; }
  }
  if (!up) {
    if (wifiWasUp) Serial.println("WIFI: lost");
    if (millis() - lastWifiTry > WIFI_RETRY_MS) { lastWifiTry = millis(); wifiMulti.run(3000); }
  }
  wifiWasUp = up;
}

void handleMqtt() {
  if (WiFi.status() != WL_CONNECTED) return;
  if (mqtt.connected()) { mqtt.loop(); return; }
  if (millis() - lastMqttTry < MQTT_RETRY_MS) return;
  lastMqttTry = millis();
  bool ok = strlen(MQTT_USER) > 0
    ? mqtt.connect(NODE_ID, MQTT_USER, MQTT_PASS, T_AVAIL, 1, true, "offline")
    : mqtt.connect(NODE_ID, T_AVAIL, 1, true, "offline");
  if (!ok) { Serial.printf("MQTT: connect failed rc=%d\n", mqtt.state()); return; }
  mqttConnects++;
  Serial.println("MQTT: connected");
  mqtt.publish(T_AVAIL, "online", true);
  mqtt.subscribe(T_CMD_MOTOR, 1);
  mqtt.subscribe(T_SET_FWD, 1);
  mqtt.subscribe(T_SET_REV, 1);
  publishSettings();
  publishStatus();
  if (pendingLinkLostAck) { ackMotor("LINK_LOST", "", 0, linkLostRunMs); pendingLinkLostAck = false; }
}

void checkLinkLoss() {
#if STOP_ON_LINK_LOSS
  if (motorRunning && !linkUp()) {
    esp_timer_stop(stopTimer);
    relaysStop();
    linkLostRunMs = millis() - motorStartMs;
    portENTER_CRITICAL(&motorMux); motorRunning = false; motorState = 'I'; portEXIT_CRITICAL(&motorMux);
    lastEvent = "LINK_LOST"; pendingLinkLostAck = true;
    Serial.println("MOTOR: stopped, link lost");
  }
#endif
}

void setup() {
  pinMode(RELAY_FWD_PIN, OUTPUT); pinMode(RELAY_REV_PIN, OUTPUT); pinMode(RELAY_BRK_PIN, OUTPUT);
  relaysStop();
  Serial.begin(115200); delay(100);
  Serial.println("\n=== ESP32A Frame Node v2 ===");

  prefs.begin("gh-config", false);
  if (prefs.getUChar("cfg_ver", 0) != SETTINGS_VERSION) {
    fwdMs = DEFAULT_FWD_MS; revMs = DEFAULT_REV_MS;
    prefs.putULong("fwd_ms", fwdMs); prefs.putULong("rev_ms", revMs);
    prefs.putUChar("cfg_ver", SETTINGS_VERSION);
    Serial.println("CONFIG: applied code defaults (settings version changed)");
  } else {
    fwdMs = prefs.getULong("fwd_ms", DEFAULT_FWD_MS);
    revMs = prefs.getULong("rev_ms", DEFAULT_REV_MS);
  }
  prefs.end();
  fwdMs = constrain(fwdMs, MIN_RUN_MS, MAX_RUN_MS); revMs = constrain(revMs, MIN_RUN_MS, MAX_RUN_MS);

  const esp_timer_create_args_t targs = { .callback = &onStopTimer, .arg = nullptr,
                                          .dispatch_method = ESP_TIMER_TASK, .name = "motor_stop" };
  esp_timer_create(&targs, &stopTimer);

  WiFi.mode(WIFI_STA);
  wifiMulti.addAP(WIFI_SSID_A, WIFI_PASS_A);
  if (strlen(WIFI_SSID_B) > 0) wifiMulti.addAP(WIFI_SSID_B, WIFI_PASS_B);
  uint32_t t0 = millis();
  while (wifiMulti.run(3000) != WL_CONNECTED && millis() - t0 < 8000) delay(200);

  mqtt.setServer(MQTT_BROKER_IP, 1883);
  mqtt.setCallback(mqttCallback);
  mqtt.setKeepAlive(15);
  mqtt.setSocketTimeout(2);
  mqtt.setBufferSize(512);

  ArduinoOTA.setHostname("ESP32A-Frame");
  ArduinoOTA.setPassword(OTA_PASS);
  ArduinoOTA.onStart([]() { stopMotor("OTA_STOP", "", 0); });

  Serial.printf("CONFIG: FWD=%lu REV=%lu ms\n", (unsigned long)fwdMs, (unsigned long)revMs);
}

void loop() {
  if (otaStarted) ArduinoOTA.handle();
  handleWifi();
  checkLinkLoss();
  handleMqtt();
  if (timeoutFired) {
    portENTER_CRITICAL(&motorMux); timeoutFired = false; portEXIT_CRITICAL(&motorMux);
    ackMotor("TIMEOUT", "", 0, timeoutAtMs - motorStartMs);
  }
  if (millis() - lastStatus > STATUS_MS) { lastStatus = millis(); publishStatus(); }
}
