#include <WiFi.h>
#include <WiFiMulti.h>
#include <ESPmDNS.h>
#include <PubSubClient.h>
#include <Preferences.h>
#include <Wire.h>
#include <hd44780.h>
#include <hd44780ioClass/hd44780_I2Cexp.h>
#include <DHT.h>
#include <ArduinoJson.h>
#include <ArduinoOTA.h>
#include "secrets.h"

#define DHTPIN 14
#define RELAY_FWD_PIN 26
#define RELAY_REV_PIN 32
#define RELAY_BRK_PIN 33

#define MQTT_TOPIC_MOTOR "hydro/cmd/esp32a/motor"
#define MQTT_TOPIC_SET_FWD "hydro/cmd/esp32a/set_fwd_ms"
#define MQTT_TOPIC_SET_REV "hydro/cmd/esp32a/set_rev_ms"
#define MQTT_TOPIC_SENSORS "hydro/data/esp32a/sensors"
#define MQTT_TOPIC_CONFIG "hydro/state/esp32a/settings"

#define MQTT_CLIENT_ID "ESP32A_Frame"

#define SENSOR_INTERVAL 10000UL
#define LCD_INTERVAL 2000UL

WiFiMulti wifiMulti;
hd44780_I2Cexp lcd;
DHT dht(DHTPIN, DHT22);
WiFiClient espClient;
PubSubClient mqtt(espClient);
Preferences prefs;

bool motorRunning = false;
bool motorDirection = true;
String currentAction = "IDLE";
unsigned long motorStartTime = 0;
unsigned long fwdDuration = 10000;
unsigned long revDuration = 20000;

float currentTemp = 0.0;
float currentHum = 0.0;
float tempOffset = 0.0;
float humOffset = 0.0;

unsigned long lastSensorTime = 0;
unsigned long lastLCDTime = 0;

IPAddress brokerIP;
bool mqttConnected = false;

void stopMotorNow() {
  Serial.println("MOTOR: Immediate Stop");

  digitalWrite(RELAY_BRK_PIN, LOW);

  digitalWrite(RELAY_FWD_PIN, HIGH);
  digitalWrite(RELAY_REV_PIN, HIGH);

  motorRunning = false;
  currentAction = "IDLE";
  delay(5);
}

void startForwardNow() {
  Serial.println("MOTOR: Immediate Forward");

  if (motorRunning) {
    digitalWrite(RELAY_FWD_PIN, HIGH);
    digitalWrite(RELAY_REV_PIN, HIGH);
    digitalWrite(RELAY_BRK_PIN, LOW);
    delay(10);
  }

  digitalWrite(RELAY_BRK_PIN, HIGH);
  delay(5);
  digitalWrite(RELAY_FWD_PIN, LOW);

  motorRunning = true;
  motorDirection = true;
  motorStartTime = millis();
  currentAction = "FWD";
}

void startReverseNow() {
  Serial.println("MOTOR: Immediate Reverse");

  if (motorRunning) {
    digitalWrite(RELAY_FWD_PIN, HIGH);
    digitalWrite(RELAY_REV_PIN, HIGH);
    digitalWrite(RELAY_BRK_PIN, LOW);
    delay(10);
  }

  digitalWrite(RELAY_BRK_PIN, HIGH);
  delay(5);
  digitalWrite(RELAY_REV_PIN, LOW);

  motorRunning = true;
  motorDirection = false;
  motorStartTime = millis();
  currentAction = "REV";
}

void checkMotorTimeout() {
  if (!motorRunning) return;

  unsigned long now = millis();
  unsigned long elapsed = now - motorStartTime;
  unsigned long maxDuration = motorDirection ? fwdDuration : revDuration;

  if (elapsed >= maxDuration) {
    Serial.println("MOTOR: Timeout reached");
    stopMotorNow();
  }
}

void mqttCallback(char* topic, byte* payload, unsigned int length) {

  char message[16];
  int i;
  for (i = 0; i < length && i < 15; i++) {
    message[i] = (char)payload[i];
  }
  message[i] = '\0';

  Serial.print("MQTT RX [");
  Serial.print(millis());
  Serial.print("ms]: ");
  Serial.print(topic);
  Serial.print(" = ");
  Serial.println(message);

  if (strcmp(topic, MQTT_TOPIC_MOTOR) == 0) {
    if (strcmp(message, "FWD") == 0) {
      startForwardNow();
    }
    else if (strcmp(message, "REV") == 0) {
      startReverseNow();
    }
    else if (strcmp(message, "STOP") == 0) {
      stopMotorNow();
    }
  }
  else if (strcmp(topic, MQTT_TOPIC_SET_FWD) == 0) {
    fwdDuration = atol(message);
    prefs.begin("gh-config", false);
    prefs.putULong("fwd_ms", fwdDuration);
    prefs.end();
    Serial.print("CONFIG: FWD set to ");
    Serial.println(fwdDuration);
  }
  else if (strcmp(topic, MQTT_TOPIC_SET_REV) == 0) {
    revDuration = atol(message);
    prefs.begin("gh-config", false);
    prefs.putULong("rev_ms", revDuration);
    prefs.end();
    Serial.print("CONFIG: REV set to ");
    Serial.println(revDuration);
  }
}

unsigned long lastMqttReconnectAttempt = 0;

void handleNetwork() {

  if (WiFi.status() != WL_CONNECTED) {
    if (mqttConnected) {
      Serial.println("WIFI: Lost connection");
      mqttConnected = false;
    }
    wifiMulti.run();
    return;
  }

  if (!mqtt.connected()) {
    mqttConnected = false;

    unsigned long now = millis();

    if (now - lastMqttReconnectAttempt > 5000) {
      lastMqttReconnectAttempt = now;

      Serial.println("MQTT: Attempting connection...");
      mqtt.setServer(MQTT_BROKER_IP, 1883);

      String clientId = "ESP32A-";
      clientId += String(random(0xffff), HEX);

      if (mqtt.connect(clientId.c_str())) {
        Serial.println("MQTT: Connected!");
        mqttConnected = true;

        mqtt.subscribe(MQTT_TOPIC_MOTOR);
        mqtt.subscribe(MQTT_TOPIC_SET_FWD);
        mqtt.subscribe(MQTT_TOPIC_SET_REV);
      } else {
        Serial.print("MQTT: Failed, rc=");
        Serial.println(mqtt.state());
      }
    }
  }

  if (mqtt.connected()) {
    mqtt.loop();
  }
}

void readSensors() {
  unsigned long now = millis();
  if (now - lastSensorTime < SENSOR_INTERVAL) return;
  lastSensorTime = now;

  float rawT = dht.readTemperature();
  float rawH = dht.readHumidity();

  if (!isnan(rawT) && !isnan(rawH)) {
    currentTemp = rawT + tempOffset;
    currentHum = rawH + humOffset;

    if (mqtt.connected()) {
      StaticJsonDocument<200> doc;
      doc["temp"] = currentTemp;
      doc["hum"] = currentHum;
      doc["state"] = currentAction;

      char buffer[200];
      serializeJson(doc, buffer);
      mqtt.publish(MQTT_TOPIC_SENSORS, buffer);

      Serial.print("SENSORS: T=");
      Serial.print(currentTemp, 1);
      Serial.print(" H=");
      Serial.println(currentHum, 0);
    }
  }
}

void updateLCD() {
  unsigned long now = millis();
  if (now - lastLCDTime < LCD_INTERVAL) return;
  lastLCDTime = now;

  lcd.clear();
  lcd.setCursor(0, 0);

  if (WiFi.status() != WL_CONNECTED) {
    lcd.print("WiFi Connecting");
  } else if (!mqtt.connected()) {
    lcd.print("No MQTT");
    lcd.setCursor(0, 1);
    IPAddress ip = WiFi.localIP();
    lcd.print(ip[2]); lcd.print("."); lcd.print(ip[3]);
  } else {

    IPAddress ip = WiFi.localIP();
    lcd.print("IP:");
    lcd.print(ip[2]); lcd.print("."); lcd.print(ip[3]);

    lcd.setCursor(0, 1);
    if (motorRunning) {
      unsigned long elapsed = (now - motorStartTime) / 1000;
      lcd.print(currentAction);
      lcd.print(" ");
      lcd.print(elapsed);
      lcd.print("s");
    } else {
      lcd.print("T:");
      lcd.print(currentTemp, 1);
      lcd.print(" H:");
      lcd.print((int)currentHum);
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(100);
  Serial.println("\n=== ESP32A FRAME - FAST RESPONSE ===\n");

  pinMode(RELAY_FWD_PIN, OUTPUT);
  pinMode(RELAY_REV_PIN, OUTPUT);
  pinMode(RELAY_BRK_PIN, OUTPUT);

  digitalWrite(RELAY_FWD_PIN, HIGH);
  digitalWrite(RELAY_REV_PIN, HIGH);
  digitalWrite(RELAY_BRK_PIN, LOW);

  Serial.println("SETUP: Relays ready");

  lcd.begin(16, 2);
  lcd.backlight();
  lcd.clear();
  lcd.print("Starting...");

  dht.begin();
  delay(1000);

  prefs.begin("gh-config", false);
  fwdDuration = prefs.getULong("fwd_ms", 10000);
  revDuration = prefs.getULong("rev_ms", 20000);
  tempOffset = prefs.getFloat("t_off", 0.0);
  humOffset = prefs.getFloat("h_off", 0.0);
  prefs.end();

  Serial.print("CONFIG: FWD=");
  Serial.print(fwdDuration);
  Serial.print("ms REV=");
  Serial.print(revDuration);
  Serial.println("ms");

  WiFi.mode(WIFI_STA);
  wifiMulti.addAP(WIFI_SSID_A, WIFI_PASS_A);
  wifiMulti.addAP(WIFI_SSID_B, WIFI_PASS_B);

  lcd.setCursor(0, 1);
  lcd.print("WiFi Connecting");
  Serial.println("WIFI: Connecting...");

  unsigned long start = millis();
  while (wifiMulti.run() != WL_CONNECTED && millis() - start < 8000) {
    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    lcd.clear();
    lcd.print("WiFi OK");
    lcd.setCursor(0, 1);
    lcd.print(WiFi.localIP());
    Serial.print("\nWIFI: Connected - IP: ");
    Serial.println(WiFi.localIP());
    delay(1000);
  } else {
    lcd.clear();
    lcd.print("WiFi Failed");
    Serial.println("\nWIFI: Connection failed");
    delay(1000);
  }

  mqtt.setCallback(mqttCallback);

  ArduinoOTA.setHostname("ESP32A-Frame-Fast");
  ArduinoOTA.begin();

  Serial.println("SETUP: Ready for commands!");
  Serial.println("Expected response: < 100ms");

  lcd.clear();
  lcd.print("Ready");
  delay(500);
}

void loop() {

  ArduinoOTA.handle();

  handleNetwork();

  checkMotorTimeout();

  readSensors();

  updateLCD();

}
