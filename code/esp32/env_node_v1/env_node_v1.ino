#include <WiFi.h>
#include <WiFiMulti.h>
#include <PubSubClient.h>
#include <Preferences.h>
#include <Wire.h>
#include <DHT.h>
#include <BH1750.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <ArduinoOTA.h>
#include <MHZ19.h>
#include <hd44780.h>
#include <hd44780ioClass/hd44780_I2Cexp.h>
#include <ESPmDNS.h>
#include "driver/gpio.h"
#include <ArduinoJson.h>
#include "secrets.h"

#define RELAY_ACTIVE_LOW 1

#define RELAY_PUMP 25
#define RELAY_LED  26
#define RELAY_FAN  27
#define DHTPIN 14
#define DS_PIN 4

#define MQTT_CLIENT_ID "ESP32B_Env"

#define MQTT_TOPIC_CMD_PREFIX "hydro/cmd/esp32b/"
#define MQTT_TOPIC_STATE_PREFIX "hydro/state/esp32b/"
#define MQTT_TOPIC_DATA "hydro/data/esp32b/all"
#define MQTT_TOPIC_HEALTH "hydro/health/esp32b"
#define MQTT_TOPIC_ALERTS "hydro/alerts/esp32b"

const unsigned long SENSOR_INTERVAL_MS = 10000UL;
const unsigned long LCD_INTERVAL_MS = 5000UL;
const unsigned long WARMUP_MS = 180000UL;
const unsigned long HEALTH_INTERVAL_MS = 60000UL;

const int CO2_BUFF_SZ = 15;
const int CO2_OFFSET_MAX = 5000;

WiFiMulti wifiMulti;
IPAddress brokerIP;
bool brokerResolved = false;

hd44780_I2Cexp lcd(0x27);
DHT dht(DHTPIN, DHT22);
BH1750 bh1750(0x3F);
OneWire oneWire(DS_PIN);
DallasTemperature ds18(&oneWire);
MHZ19 mhz;
HardwareSerial SerialCO2(2);

WiFiClient espClient;
PubSubClient mqtt(espClient);
Preferences prefs;

unsigned long tSensors = 0, tLCD = 0, tMqttRetry = 0, tHealth = 0;
int lcdPage = 0;
bool warmUp = false;

int co2Offset = 0;
float offT = 0.0f;
float offH = 0.0f;

float currentT = 0.0;
float currentH = 0.0;
int currentCO2 = 0;
float currentLux = 0.0;
float currentNut = 0.0;

int co2Buf[CO2_BUFF_SZ];
int co2BufIdx = 0;
int co2BufCount = 0;

uint32_t sensorErrorCount = 0;
uint32_t wifiReconnects = 0;
uint32_t mqttReconnects = 0;

uint8_t dhtFailCount = 0;
uint8_t bh1750FailCount = 0;
uint8_t ds18FailCount = 0;
uint8_t mhzFailCount = 0;

void updateLCD();
void publishSettings();
void relaySetState(uint8_t pin, int level);
void publishHealth();
bool validateSensorReadings();
void handleNetwork();
void handleSensors();
void relayShutdown();
void checkAndReinitSensors();
void feedWatchdog();

void pushCo2Sample(int val) {
  if (val <= 0) return;
  co2Buf[co2BufIdx++] = val;
  if (co2BufIdx >= CO2_BUFF_SZ) co2BufIdx = 0;
  if (co2BufCount < CO2_BUFF_SZ) co2BufCount++;
}

int medianCo2() {
  int n = co2BufCount;
  if (n == 0) return 0;
  int tmp[CO2_BUFF_SZ];
  for (int i = 0; i < n; ++i) tmp[i] = co2Buf[i];

  for (int i = 1; i < n; ++i) {
    int key = tmp[i];
    int j = i - 1;
    while (j >= 0 && tmp[j] > key) {
      tmp[j + 1] = tmp[j];
      j--;
    }
    tmp[j + 1] = key;
  }
  return tmp[n / 2];
}

void relayBootSafeInit() {
  pinMode(RELAY_PUMP, OUTPUT);
  pinMode(RELAY_LED, OUTPUT);
  pinMode(RELAY_FAN, OUTPUT);

  int offState = (RELAY_ACTIVE_LOW == 1) ? HIGH : LOW;

  digitalWrite(RELAY_PUMP, offState);
  digitalWrite(RELAY_LED, offState);
  digitalWrite(RELAY_FAN, offState);

  gpio_hold_dis((gpio_num_t)RELAY_PUMP);
  gpio_hold_dis((gpio_num_t)RELAY_LED);
  gpio_hold_dis((gpio_num_t)RELAY_FAN);

  gpio_set_direction((gpio_num_t)RELAY_PUMP, GPIO_MODE_OUTPUT);
  gpio_set_direction((gpio_num_t)RELAY_LED, GPIO_MODE_OUTPUT);
  gpio_set_direction((gpio_num_t)RELAY_FAN, GPIO_MODE_OUTPUT);

  gpio_set_level((gpio_num_t)RELAY_PUMP, offState);
  gpio_set_level((gpio_num_t)RELAY_LED, offState);
  gpio_set_level((gpio_num_t)RELAY_FAN, offState);

  gpio_hold_en((gpio_num_t)RELAY_PUMP);
  gpio_hold_en((gpio_num_t)RELAY_LED);
  gpio_hold_en((gpio_num_t)RELAY_FAN);
}

void relaySetState(uint8_t pin, int level) {
  gpio_hold_dis((gpio_num_t)pin);
  digitalWrite(pin, level);
  gpio_hold_en((gpio_num_t)pin);
}

void relayShutdown() {
  Serial.println("Safely shutting down all relays...");
  int offState = (RELAY_ACTIVE_LOW == 1) ? HIGH : LOW;
  relaySetState(RELAY_PUMP, offState);
  relaySetState(RELAY_LED, offState);
  relaySetState(RELAY_FAN, offState);
}

bool validateSensorReadings() {
  bool valid = true;

  if (currentT < -40.0 || currentT > 100.0) {
    Serial.println("Temperature reading out of range!");
    valid = false;
  }

  if (currentH < 0.0 || currentH > 100.0) {
    Serial.println("Humidity reading out of range!");
    valid = false;
  }

  if (currentCO2 < 0 || currentCO2 > 10000) {
    Serial.print("CO2 reading out of range: ");
    Serial.println(currentCO2);
    valid = false;
  }

  if (!valid) {
    sensorErrorCount++;
  }

  return valid;
}

void checkAndReinitSensors() {

  if (isnan(dht.readTemperature()) && isnan(dht.readHumidity())) {
    dhtFailCount++;
    if (dhtFailCount > 10) {
      Serial.println("Reinitializing DHT sensor...");
      dht.begin();
      dhtFailCount = 0;
    }
  } else {
    dhtFailCount = 0;
  }

  if (bh1750.readLightLevel() < 0) {
    bh1750FailCount++;
    if (bh1750FailCount > 10) {
      Serial.println("Reinitializing BH1750 sensor...");
      bh1750.begin(BH1750::CONTINUOUS_HIGH_RES_MODE);
      bh1750FailCount = 0;
    }
  } else {
    bh1750FailCount = 0;
  }
}

void checkStack() {
  static unsigned long lastCheck = 0;
  if (millis() - lastCheck > 30000) {
    lastCheck = millis();
    Serial.printf("Heap: %u (Min: %u)\n", ESP.getFreeHeap(), ESP.getMinFreeHeap());
  }
}

void feedWatchdog() {

  static unsigned long lastFeed = 0;
  if (millis() - lastFeed > 1000) {
    lastFeed = millis();
    yield();
  }
}

void onMqtt(char* topic, byte* payload, unsigned int length) {

  Serial.print("[MQTT DEBUG] Topic: ");
  Serial.print(topic);
  Serial.print(", Length: ");
  Serial.print(length);
  Serial.print(", Payload: ");

  String msg = "";
  for (unsigned i = 0; i < length; ++i) {
    char c = (char)payload[i];
    msg += c;
    Serial.print(c);
  }
  Serial.println();

  String s_topic(topic);
  int targetState = (msg == "1") ? (RELAY_ACTIVE_LOW ? LOW : HIGH) : (RELAY_ACTIVE_LOW ? HIGH : LOW);

  if (s_topic == MQTT_TOPIC_CMD_PREFIX "fan")  {
    relaySetState(RELAY_FAN,  targetState);
    Serial.print("[ACTUATOR] Fan set to: ");
    Serial.println(msg);
  }
  if (s_topic == MQTT_TOPIC_CMD_PREFIX "led")  {
    relaySetState(RELAY_LED,  targetState);
    Serial.print("[ACTUATOR] LED set to: ");
    Serial.println(msg);
  }
  if (s_topic == MQTT_TOPIC_CMD_PREFIX "pump") {
    relaySetState(RELAY_PUMP, targetState);
    Serial.print("[ACTUATOR] Pump set to: ");
    Serial.println(msg);
  }

  if (s_topic == MQTT_TOPIC_CMD_PREFIX "off_t") {
    offT = msg.toFloat();
    prefs.begin("env_cal", false);
    prefs.putFloat("tOff", offT);
    prefs.end();
    publishSettings();
    Serial.print("[OFFSET] Saved Temp Offset: ");
    Serial.println(offT);
  }

  if (s_topic == MQTT_TOPIC_CMD_PREFIX "off_h") {
    offH = msg.toFloat();
    prefs.begin("env_cal", false);
    prefs.putFloat("hOff", offH);
    prefs.end();
    publishSettings();
    Serial.print("[OFFSET] Saved Hum Offset: ");
    Serial.println(offH);
  }

  if (s_topic == MQTT_TOPIC_CMD_PREFIX "off_co2") {
    int newOffset = msg.toInt();
    Serial.print("[OFFSET] Received CO2 Offset: ");
    Serial.print(newOffset);
    Serial.print(" (raw msg: ");
    Serial.print(msg);
    Serial.println(")");

    if (abs(newOffset) > CO2_OFFSET_MAX) {
      Serial.println("[OFFSET ERROR] CO2 offset too large!");
      if (mqtt.connected()) mqtt.publish(MQTT_TOPIC_ALERTS, "co2_offset_too_large");
      return;
    }

    co2Offset = newOffset;
    prefs.begin("env_cal", false);
    prefs.putInt("co2Off", co2Offset);
    prefs.end();

    Serial.print("[OFFSET] Saved CO2 Offset: ");
    Serial.println(co2Offset);

    publishSettings();
  }

  if (s_topic == MQTT_TOPIC_CMD_PREFIX "calib_co2") {
    if (msg == "1") {
      Serial.println("!!! EXECUTING ZERO CALIBRATION !!!");
      mhz.calibrateZero();

      co2Offset = 0;
      prefs.begin("env_cal", false);
      prefs.putInt("co2Off", 0);
      prefs.end();

      publishSettings();
      if (mqtt.connected()) mqtt.publish(MQTT_TOPIC_STATE_PREFIX "co2_zero", "done");
    }
  }

  if (s_topic == MQTT_TOPIC_CMD_PREFIX "config") {
    StaticJsonDocument<128> config;
    DeserializationError error = deserializeJson(config, msg);
    if (!error) {
      if (config.containsKey("sensor_interval")) {

        Serial.print("New sensor interval: ");
        Serial.println(config["sensor_interval"].as<unsigned long>());
      }
    }
  }
}

void publishSettings() {
  if (!mqtt.connected()) return;
  StaticJsonDocument<256> d;
  d["tOff"] = offT;
  d["hOff"] = offH;
  d["co2Off"] = co2Offset;
  char out[256];
  serializeJson(d, out);
  mqtt.publish(MQTT_TOPIC_STATE_PREFIX "settings", out, true);

  Serial.print("[SETTINGS] Published: CO2 Offset = ");
  Serial.println(co2Offset);
}

void publishHealth() {
  StaticJsonDocument<256> health;
  health["heap"] = ESP.getFreeHeap();
  health["heap_min"] = ESP.getMinFreeHeap();
  health["uptime"] = millis() / 1000;
  health["rssi"] = WiFi.RSSI();
  health["wifi_reconnects"] = wifiReconnects;
  health["mqtt_reconnects"] = mqttReconnects;
  health["sensor_errors"] = sensorErrorCount;
  health["warmup"] = warmUp ? "complete" : "in_progress";

  char buffer[256];
  serializeJson(health, buffer);
  mqtt.publish(MQTT_TOPIC_HEALTH, buffer);

  Serial.printf("[HEALTH] Heap=%u, RSSI=%d\n", ESP.getFreeHeap(), WiFi.RSSI());
}

void setup() {
  Serial.begin(115200);
  delay(50);

  relayBootSafeInit();

  lcd.begin(16, 2);
  lcd.backlight();
  lcd.clear();
  lcd.print("SYSTEM STARTING");

  SerialCO2.begin(9600, SERIAL_8N1, 16, 17);
  mhz.begin(SerialCO2);
  mhz.autoCalibration(false);

  dht.begin();
  Wire.begin();
  bh1750.begin(BH1750::CONTINUOUS_HIGH_RES_MODE);
  ds18.begin();

  prefs.begin("env_cal", false);
  offT = prefs.getFloat("tOff", 0.0f);
  offH = prefs.getFloat("hOff", 0.0f);
  co2Offset = prefs.getInt("co2Off", 0);
  prefs.end();

  Serial.print("[SETUP] Loaded CO2 Offset: ");
  Serial.println(co2Offset);

  WiFi.mode(WIFI_STA);
  wifiMulti.addAP(WIFI_SSID_A, WIFI_PASS_A);
  wifiMulti.addAP(WIFI_SSID_B, WIFI_PASS_B);

  lcd.setCursor(0, 1);
  lcd.print("WiFi Connecting");

  int attempts = 0;
  while (wifiMulti.run() != WL_CONNECTED && attempts < 20) {
    delay(500);
    attempts++;
  }

  ArduinoOTA.setHostname("ESP32B-Environment");

  ArduinoOTA.onStart([]() {
    Serial.println("OTA Update Starting");
    relayShutdown();
  });

  ArduinoOTA.onEnd([]() {
    Serial.println("\nOTA Update Complete");
  });

  ArduinoOTA.onProgress([](unsigned int progress, unsigned int total) {
    Serial.printf("Progress: %u%%\r", (progress / (total / 100)));
  });

  ArduinoOTA.begin();

  lcd.clear();
  mqtt.setCallback(onMqtt);

  Serial.println("Setup complete!");
}

unsigned long lastMqttReconnectAttempt = 0;

void handleNetwork() {
  static bool wasConnected = false;

  feedWatchdog();
  ArduinoOTA.handle();
  yield();

  if (WiFi.status() != WL_CONNECTED) {
    if (wasConnected) {
      Serial.println("WiFi Disconnected!");
      wasConnected = false;
    }
    wifiMulti.run();
    return;
  }

  if (!wasConnected) {
    wifiReconnects++;
    Serial.println("WiFi Connected!");
    wasConnected = true;
  }

  if (!mqtt.connected()) {
    unsigned long now = millis();

    if (now - lastMqttReconnectAttempt > 5000) {
      lastMqttReconnectAttempt = now;
      Serial.println("MQTT: Attempting connection...");

      mqtt.setServer(MQTT_BROKER_IP, 1883);
      String clientId = "ESP32B-" + String(random(0xffff), HEX);

      if (mqtt.connect(clientId.c_str())) {
        mqttReconnects++;
        Serial.println("MQTT Connected!");

        mqtt.subscribe(MQTT_TOPIC_CMD_PREFIX "led");
        mqtt.subscribe(MQTT_TOPIC_CMD_PREFIX "pump");
        mqtt.subscribe(MQTT_TOPIC_CMD_PREFIX "fan");
        mqtt.subscribe(MQTT_TOPIC_CMD_PREFIX "off_t");
        mqtt.subscribe(MQTT_TOPIC_CMD_PREFIX "off_h");
        mqtt.subscribe(MQTT_TOPIC_CMD_PREFIX "off_co2");
        mqtt.subscribe(MQTT_TOPIC_CMD_PREFIX "calib_co2");
        mqtt.subscribe(MQTT_TOPIC_CMD_PREFIX "config");

        publishSettings();
      } else {
        Serial.print("MQTT connection failed, rc=");
        Serial.println(mqtt.state());
      }
    }
  }

  if (mqtt.connected()) {
    mqtt.loop();
  }
}

void handleSensors() {
  unsigned long now = millis();

  if (now - tSensors >= SENSOR_INTERVAL_MS) {
    tSensors = now;

    checkAndReinitSensors();

    float rawH = dht.readHumidity();
    float rawT = dht.readTemperature();

    currentH = isnan(rawH) ? 0.0f : (rawH + offH);
    currentT = isnan(rawT) ? 0.0f : (rawT + offT);

    currentLux = bh1750.readLightLevel();
    ds18.requestTemperatures();
    currentNut = ds18.getTempCByIndex(0);

    int raw_co2 = mhz.getCO2();
    if (raw_co2 > 0) pushCo2Sample(raw_co2);
    int med_co2 = medianCo2();

    if (millis() > WARMUP_MS) warmUp = true;

    if (warmUp) {
      int base = (med_co2 > 0) ? med_co2 : raw_co2;
      if (base > 0) {

        currentCO2 = base + co2Offset;

        Serial.print("[CO2 CALC] Raw: ");
        Serial.print(raw_co2);
        Serial.print(", Median: ");
        Serial.print(med_co2);
        Serial.print(", Base: ");
        Serial.print(base);
        Serial.print(", Offset: ");
        Serial.print(co2Offset);
        Serial.print(", Result: ");
        Serial.println(currentCO2);

        if (currentCO2 < 0) currentCO2 = 200;
        if (currentCO2 > 10000) currentCO2 = 10000;
      } else {
        currentCO2 = 0;
      }
    } else {
      currentCO2 = 0;
      Serial.println("[CO2] Warming up...");
    }

    bool readingsValid = validateSensorReadings();

    if (mqtt.connected() && readingsValid) {
      StaticJsonDocument<384> doc;
      doc["t"] = currentT;
      doc["h"] = currentH;
      doc["lx"] = currentLux;
      doc["nt"] = currentNut;
      doc["co2"] = currentCO2;
      doc["raw_co2"] = raw_co2;

      doc["off_t"] = offT;
      doc["off_h"] = offH;
      doc["off_co2"] = co2Offset;

      char out[384];
      size_t n = serializeJson(doc, out);
      mqtt.publish(MQTT_TOPIC_DATA, out, n);

      Serial.print("[PUBLISH] T="); Serial.print(currentT);
      Serial.print(" H="); Serial.print(currentH);
      Serial.print(" CO2="); Serial.print(currentCO2);
      Serial.print(" (Offset: "); Serial.print(co2Offset);
      Serial.println(")");
    } else if (!readingsValid && mqtt.connected()) {
      mqtt.publish(MQTT_TOPIC_ALERTS, "sensor_readings_invalid");
    }
  }

  if (now - tHealth >= HEALTH_INTERVAL_MS) {
    tHealth = now;
    if (mqtt.connected()) {
      publishHealth();
    }
  }

  checkStack();
}

void handleLCD() {
  unsigned long now = millis();

  if (now - tLCD >= LCD_INTERVAL_MS) {
    tLCD = now;
    lcdPage = (lcdPage + 1) % 3;
    updateLCD();
  }
}

void loop() {
  handleNetwork();
  handleSensors();
  handleLCD();

  feedWatchdog();

  delay(1);
}

void updateLCD() {
  lcd.clear();

  switch(lcdPage) {
    case 0:
      if (WiFi.status() == WL_CONNECTED) {
        IPAddress ip = WiFi.localIP();
        lcd.print("IP:");
        lcd.print(ip[2]); lcd.print("."); lcd.print(ip[3]);
        lcd.setCursor(0, 1);
        lcd.print("MQTT:");
        lcd.print(mqtt.connected() ? "ON" : "OFF");
      } else {
        lcd.print("WiFi Searching");
        lcd.setCursor(0, 1);
        lcd.print("Reconn:");
        lcd.print(wifiReconnects);
      }
      break;

    case 1:

      lcd.print("T:"); lcd.print(currentT, 1);
      lcd.print(" H:"); lcd.print(currentH, 1);
      lcd.setCursor(0, 1);

      if (!warmUp) {
        lcd.print("CO2: Warming");
      } else {
        lcd.print("CO2:"); lcd.print(currentCO2);
        lcd.print(" Off:"); lcd.print(co2Offset);
      }
      break;

    case 2:

      lcd.print("Lux:"); lcd.print((int)currentLux);
      lcd.setCursor(0, 1);
      lcd.print("NutT:"); lcd.print(currentNut, 1);
      lcd.print(" H:"); lcd.print((int)(ESP.getFreeHeap() / 1024)); lcd.print("k");
      break;
  }
}
