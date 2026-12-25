
// Smart Plant - Integrated Sensor and WiFi Test
//
// Libraries (Arduino Library Manager):
// - DHT sensor library (Adafruit)
// - Adafruit Unified Sensor
// - OneWire
// - DallasTemperature

#include <WiFi.h>
#include <DHT.h>
#include <OneWire.h>
#include <DallasTemperature.h>

// ---------- WiFi ----------
const char* WIFI_SSID = "Studentboende";
const char* WIFI_PASSWORD = "WiFi@GronaSkolan!";

// ---------- Pins ----------
const int PIN_DHT        = 4;
const int PIN_DS18B20    = 18;
const int PIN_SOIL_POWER = 25;
const int PIN_SOIL_ADC   = 34;
const int PIN_LDR_ADC    = 35;

// ---------- Soil calibration ----------
const int SOIL_RAW_DRY = 4095;
const int SOIL_RAW_WET = 1500;

// ---------- Sensor objects ----------
DHT dht(PIN_DHT, DHT22);
OneWire oneWire(PIN_DS18B20);
DallasTemperature soilTemp(&oneWire);

// ---------- Functions ----------

int readAverage(int pin) {
  long sum = 0;

  for (int i = 0; i < 20; i++) {
    sum += analogRead(pin);
    delay(5);
  }

  return sum / 20;
}

int readSoilRaw() {
  digitalWrite(PIN_SOIL_POWER, HIGH);
  delay(200);

  int raw = readAverage(PIN_SOIL_ADC);

  digitalWrite(PIN_SOIL_POWER, LOW);

  return raw;
}

// ---------- WiFi connection ----------
void connectWiFi() {
  Serial.println();
  Serial.print("Connecting to WiFi: ");
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  int attempts = 0;

  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("WiFi connected!");
    Serial.print("IP address: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("WiFi connection failed!");
  }
}

// ---------- Internet connectivity ----------
void testInternet() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Internet test skipped: WiFi disconnected.");
    return;
  }

  WiFiClient client;

  Serial.print("Internet connectivity: ");

  if (client.connect("www.google.com", 80)) {
    Serial.println("SUCCESS");
    client.stop();
  } else {
    Serial.println("FAILED");
  }
}

// ---------- Setup ----------
void setup() {
  Serial.begin(115200);

  pinMode(PIN_SOIL_POWER, OUTPUT);
  digitalWrite(PIN_SOIL_POWER, LOW);

  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  dht.begin();
  soilTemp.begin();

  delay(2000);

  Serial.println("Smart Plant - Integrated Sensor Test");

  Serial.print("DS18B20 sensors found: ");
  Serial.println(soilTemp.getDeviceCount());

  // Connect to WiFi
  connectWiFi();

  // Test internet access
  testInternet();
}

// ---------- Main loop ----------
void loop() {

  // Reconnect if WiFi is lost
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi disconnected. Reconnecting...");
    connectWiFi();
  }

  // Read DHT22
  float airT = dht.readTemperature();
  float airH = dht.readHumidity();

  // Read DS18B20
  soilTemp.requestTemperatures();
  float soilT = soilTemp.getTempCByIndex(0);

  // Read HW-080 soil moisture module
  int soilRaw = readSoilRaw();

  float soilPct =
      100.0 * (SOIL_RAW_DRY - soilRaw) /
      (SOIL_RAW_DRY - SOIL_RAW_WET);

  soilPct = constrain(soilPct, 0.0, 100.0);

  float soilVoltage = soilRaw * (3.3 / 4095.0);

  // Read LDR
  int lightRaw = readAverage(PIN_LDR_ADC);

  // ---------- Serial output ----------
  Serial.println();
  Serial.println("================================");
  Serial.println("       SMART PLANT DATA");
  Serial.println("================================");

  if (isnan(airT) || isnan(airH)) {
    Serial.println("DHT22: read ERROR");
  } else {
    Serial.printf("Air: %.1f C, %.1f %%RH\n", airT, airH);
  }

  if (soilT == DEVICE_DISCONNECTED_C) {
    Serial.println("DS18B20: not connected");
  } else {
    Serial.printf("Soil temperature: %.2f C\n", soilT);
  }

  Serial.printf("Soil moisture: raw %d -> %.1f %%\n",
                soilRaw, soilPct);

  Serial.printf("Soil sensor voltage: %.3f V\n",
                soilVoltage);

  Serial.printf("Light: raw %d (%.1f %% of ADC range)\n",
                lightRaw, 100.0 * lightRaw / 4095.0);

  // WiFi information
  Serial.println("\n--- WiFi ---");

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("Status: CONNECTED");
    Serial.print("IP address: ");
    Serial.println(WiFi.localIP());
    Serial.print("Signal strength: ");
    Serial.print(WiFi.RSSI());
    Serial.println(" dBm");
  } else {
    Serial.println("Status: DISCONNECTED");
  }

  Serial.println("================================");

  delay(3000);
}
