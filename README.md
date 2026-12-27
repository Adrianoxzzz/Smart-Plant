# Smart Plant 🌱

**IoT-based indoor plant monitoring and soil moisture forecasting.**

Smart Plant uses an ESP32 to measure the conditions of an indoor plant, an LSTM model to forecast soil moisture and ThingsBoard Cloud to store and visualise the data. The project is developed for educational and research purposes.

> There is no physical irrigation system. The pump shown on the dashboard is a virtual indicator and the plant is watered manually.

## Documentation

- [User manual](User%20Manual%20and%20Technical%20information/User%20manual.pdf)
- [Technical documentation](User%20Manual%20and%20Technical%20information/Technical%20Information.pdf)
- [Electrical schematic](Plots/Smart%20plant%20Schematic/Schematic_ESP32-Plant.png)

## Current Status

The documentation describes the target design, in which the LSTM runs on the ESP32 (ESP-IDF, TensorFlow Lite for Microcontrollers). The code currently in this repository differs:

| Topic | Code in this repository | Documented design |
|---|---|---|
| Firmware | Arduino framework | ESP-IDF |
| Inference | Python scripts on a computer | On the ESP32 |
| Soil sensor | HW-080, power switched by GPIO 25 | Capacitive sensor v1.2 |
| LDR pin | GPIO 35 | GPIO 32 |
| Light value | Raw ADC and percentage | Lux |
| Sending interval | 60 s | 30 min |
| Protocol | HTTP | HTTPS |

## Hardware (current firmware)

| Component | Measurement | ESP32 pin |
|---|---|---|
| ESP32 DevKit V1 | Controller and Wi-Fi | — |
| DHT22 | Air temperature and humidity | GPIO 4 |
| DS18B20 | Soil temperature | GPIO 18 |
| HW-080 | Soil moisture | GPIO 34 (power: GPIO 25) |
| LDR with 10 kΩ resistor | Light level | GPIO 35 |

## Firmware

- `Esp32_Codes/Sensors_Testing`: tests the sensors individually.
- `Esp32_Codes/Thingsboard_Telemetry`: reads the sensors and sends telemetry.

Libraries: DHT sensor library, OneWire and DallasTemperature.

1. Open the telemetry sketch in the Arduino IDE and select the ESP32 board.
2. Set `WIFI_SSID`, `WIFI_PASSWORD` and `TB_TOKEN` locally. Never commit real credentials.
3. Upload and open the serial monitor at 115200 baud.

Telemetry keys: `temperature`, `air_humidity`, `soil_moisture`, `soil_temperature`, `light_intensity`, `light_percentage`.

## Machine Learning

The model receives 12 samples taken every 30 minutes (6 h) and forecasts the change in soil moisture for the next 12 steps (up to 6 h).

- **Inputs:** temperature, air humidity, soil moisture, light intensity, pump status, moisture difference and steps since the last pump change.
- **Network:** LSTM (32), dropout (0.2), dense (32, ReLU), dense (12).

Test MAE in percentage points of soil moisture:

| Horizon | LSTM | Ridge | Persistence |
|---|---:|---:|---:|
| 30 min | 1.33 | 0.94 | 0.96 |
| 1 h | 1.91 | 1.61 | 1.56 |
| 3 h | 3.88 | 3.83 | 3.83 |
| 6 h | 5.55 | 5.73 | 6.33 |

The LSTM does not yet outperform the simple baselines at short horizons. It was trained on an external dataset and needs data from this prototype.

## Repository Structure

```text
Smart-Plant/
├── Cloud (Simulated)/     # Sensor simulator and ThingsBoard client
├── Esp32_Codes/           # Arduino sketches
├── Machine Learning/      # Datasets, training, inference, models, results
├── Model Results/         # Earlier ANN and LSTM models
├── Plots/                 # Evaluation plots and schematic
└── User Manual and Technical information/
```

## Future Work

- Physical irrigation system with pump and water level sensor.
- 12 V battery supply with step-down converters.
- Custom PCB and 3D-printed pot with drainage.
- New dataset from the real sensors and a redesigned LSTM.

## License

Distributed under the MIT License. See [LICENSE](LICENSE).
