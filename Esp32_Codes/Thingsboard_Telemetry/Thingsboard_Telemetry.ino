
/*
  SMART PLANT
  ESP32 + Physical Sensors + ThingsBoard

  Telemetry interval: 60 seconds
  Deep Sleep: DISABLED

  ThingsBoard telemetry keys:
    temperature
    air_humidity
    soil_moisture
    light_intensity
    soil_temperature
*/

#include <WiFi.h>
#include <HTTPClient.h>
#include <DHT.h>
#include <OneWire.h>
#include <DallasTemperature.h>

// =====================================================
// WIFI CONFIGURATION
// =====================================================

const char* WIFI_SSID = "Studentboende";
const char* WIFI_PASSWORD = "WiFi@GronaSkolan!";

// =====================================================
// THINGSBOARD CONFIGURATION
// =====================================================

const char* TB_SERVER = "http://eu.thingsboard.cloud";
const char* TB_TOKEN = "7ojamutgw7thmh2ic3he";

// =====================================================
// PIN CONFIGURATION
// =====================================================

const int PIN_DHT        = 4;
const int PIN_DS18B20    = 18;
const int PIN_SOIL_POWER = 25;
const int PIN_SOIL_ADC   = 34;
const int PIN_LDR_ADC    = 35;

// =====================================================
// SOIL MOISTURE CALIBRATION
// =====================================================

const int SOIL_RAW_DRY = 4095;
const int SOIL_RAW_WET = 1500;

// =====================================================
// TIMING
// =====================================================

const unsigned long SEND_INTERVAL = 60000;

unsigned long lastSend = 0;

// =====================================================
// SENSOR OBJECTS
// =====================================================

DHT dht(PIN_DHT, DHT22);

OneWire oneWire(PIN_DS18B20);

DallasTemperature soilTemp(&oneWire);

// =====================================================
// ANALOG READING
// =====================================================

int readAverage(int pin) {

  long sum = 0;

  for (int i = 0; i < 20; i++) {

    sum += analogRead(pin);

    delay(5);
  }

  return sum / 20;
}

// =====================================================
// SOIL MOISTURE READING
// =====================================================

int readSoilRaw() {

  digitalWrite(PIN_SOIL_POWER, HIGH);

  delay(200);

  int raw = readAverage(PIN_SOIL_ADC);

  digitalWrite(PIN_SOIL_POWER, LOW);

  return raw;
}

// =====================================================
// WIFI CONNECTION
// =====================================================

bool connectWiFi() {

  if (WiFi.status() == WL_CONNECTED) {
    return true;
  }

  Serial.println("Connecting to WiFi...");

  WiFi.mode(WIFI_STA);

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long startAttempt = millis();

  while (WiFi.status() != WL_CONNECTED &&
         millis() - startAttempt < 15000) {

    delay(500);

    Serial.print(".");
  }

  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {

    Serial.println("WiFi CONNECTED");

    Serial.print("IP address: ");

    Serial.println(WiFi.localIP());

    return true;

  } else {

    Serial.println("WiFi CONNECTION FAILED");

    return false;
  }
}

// =====================================================
// THINGSBOARD TRANSMISSION
// =====================================================

void sendTelemetry() {

  if (WiFi.status() != WL_CONNECTED) {

    Serial.println("No WiFi. Telemetry not sent.");

    return;
  }

  // -----------------------------------------------
  // READ DHT22
  // -----------------------------------------------

  float airTemperature = dht.readTemperature();

  float airHumidity = dht.readHumidity();

  // -----------------------------------------------
  // READ DS18B20
  // -----------------------------------------------

  soilTemp.requestTemperatures();

  float soilTemperature =
      soilTemp.getTempCByIndex(0);

  // -----------------------------------------------
  // READ SOIL MOISTURE
  // -----------------------------------------------

  int soilRaw = readSoilRaw();

  float soilMoisture =
      100.0 * (SOIL_RAW_DRY - soilRaw) /
      (SOIL_RAW_DRY - SOIL_RAW_WET);

  soilMoisture =
      constrain(soilMoisture, 0.0, 100.0);

  // -----------------------------------------------
  // READ LDR
  // -----------------------------------------------

  int lightRaw = readAverage(PIN_LDR_ADC);

  float lightPercentage =
      100.0 * lightRaw / 4095.0;
  // -----------------------------------------------
  // BUILD JSON PAYLOAD
  // -----------------------------------------------

  String payload = "{";

  bool first = true;

  if (!isnan(airTemperature)) {

    payload += "\"temperature\":";
    payload += String(airTemperature, 2);

    first = false;
  }

  if (!isnan(airHumidity)) {

    if (!first) payload += ",";

    payload += "\"air_humidity\":";
    payload += String(airHumidity, 2);

    first = false;
  }

  if (!first) payload += ",";

  payload += "\"soil_moisture\":";
  payload += String(soilMoisture, 2);

  payload += ",\"light_intensity\":";
  payload += String(lightRaw);
  payload += ",\"light_percentage\":";
  payload += String(lightPercentage, 2);

  
  if (soilTemperature != DEVICE_DISCONNECTED_C &&
      !isnan(soilTemperature)) {

    payload += ",\"soil_temperature\":";
    payload += String(soilTemperature, 2);
  }

  payload += "}";

  // -----------------------------------------------
  // SEND HTTP POST TO THINGSBOARD
  // -----------------------------------------------

  Serial.println("Sending telemetry to ThingsBoard...");

  WiFiClient client;

  HTTPClient http;

  String url =
      String(TB_SERVER) +
      "/api/v1/" +
      TB_TOKEN +
      "/telemetry";

  http.setTimeout(10000);

  if (http.begin(client, url)) {

    http.addHeader("Content-Type", "application/json");

    int responseCode = http.POST(payload);

    Serial.print("HTTP response code: ");

    Serial.println(responseCode);

    if (responseCode >= 200 && responseCode < 300) {

      Serial.println("TELEMETRY SENT SUCCESSFULLY");

    } else {

      Serial.println("TELEMETRY TRANSMISSION FAILED");

      if (responseCode < 0) {

        Serial.println(http.errorToString(responseCode));
      }
    }

    http.end();

  } else {

    Serial.println("HTTP initialization failed.");
  }
}

// =====================================================
// SETUP
// =====================================================

void setup() {

  Serial.begin(115200);

  pinMode(PIN_SOIL_POWER, OUTPUT);

  digitalWrite(PIN_SOIL_POWER, LOW);

  analogReadResolution(12);

  analogSetAttenuation(ADC_11db);

  dht.begin();

  soilTemp.begin();

  Serial.println();
  Serial.println("==============================");
  Serial.println("SMART PLANT INITIALIZED");
  Serial.println("==============================");

  connectWiFi();

  // First measurement immediately after startup
  sendTelemetry();

  lastSend = millis();
}

// =====================================================
// MAIN LOOP
// =====================================================

void loop() {

  // Reconnect WiFi if necessary
  if (WiFi.status() != WL_CONNECTED) {

    connectWiFi();
  }

  // Send telemetry every 60 seconds
  if (millis() - lastSend >= SEND_INTERVAL) {

    lastSend = millis();

    Serial.println();
    Serial.println("==============================");
    Serial.println("NEW SENSOR MEASUREMENT");
    Serial.println("==============================");

    sendTelemetry();
  }

  delay(100);
}
