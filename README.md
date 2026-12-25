import pypandoc

readme = r"""# Smart Plant 🌱

**An IoT-based smart plant monitoring and predictive irrigation system.**

Smart Plant combines embedded systems, environmental sensors, cloud connectivity, and machine learning to monitor plant growing conditions, forecast soil moisture evolution, and support more informed irrigation decisions.

The project explores the integration of an ESP32-based physical monitoring system, ThingsBoard Cloud, and an online machine learning inference service.

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [System Architecture](#system-architecture)
- [Hardware Components](#hardware-components)
- [Embedded System and Firmware](#embedded-system-and-firmware)
- [Machine Learning](#machine-learning)
- [Cloud Infrastructure](#cloud-infrastructure)
- [Telemetry](#telemetry)
- [Repository Structure](#repository-structure)
- [Technologies and Libraries](#technologies-and-libraries)
- [Development Status](#development-status)
- [Intended Use](#intended-use)
- [License](#license)

## Overview

The objective of Smart Plant is to develop an embedded monitoring system that collects environmental and soil measurements and uses these data to understand and anticipate changes in plant growing conditions.

The system has two main functions:

1. **Environmental monitoring:** acquire measurements from physical sensors and transmit them to a cloud platform for storage and visualization.
2. **Soil moisture forecasting:** use a trained LSTM model to estimate future soil moisture and make the prediction available through the cloud dashboard.

The physical prototype uses an ESP32 to acquire sensor measurements. ThingsBoard Cloud receives and stores the telemetry, while the machine learning model is intended to run online through a Python API hosted on Render.

The water pump is not implemented in the current physical prototype. Irrigation-related information in the dashboard is therefore intended for monitoring or future development, not for controlling a physical pump.

## Project Objectives

- Develop an ESP32-based embedded system for environmental and soil data acquisition.
- Measure ambient temperature, relative humidity, soil temperature, soil moisture, and light level.
- Establish wireless communication between the ESP32 and ThingsBoard Cloud.
- Store and visualize sensor measurements remotely.
- Deploy the trained soil moisture forecasting model as an online inference service.
- Send machine learning predictions to ThingsBoard for visualization.
- Evaluate the complete system using measurements from the physical sensors.

## System Architecture

The system is organized into four main subsystems.

### 1. Physical data acquisition

The ESP32 reads the connected sensors, performs basic measurement processing, and transmits telemetry over Wi-Fi. The current firmware sends measurements approximately once per minute and does not use deep sleep.

### 2. Cloud communication and storage

ThingsBoard Cloud acts as the IoT platform. It receives telemetry from the ESP32, stores historical measurements, and provides dashboards for remote monitoring.

### 3. Online machine learning inference

The soil moisture forecasting model is trained offline using Python and TensorFlow/Keras. The trained model is intended to be loaded by a FastAPI application deployed on Render. The API receives the required historical input sequence, applies the same preprocessing used during training, runs inference, and returns the predicted soil moisture.

The ESP32 or another integration process can then forward the prediction to ThingsBoard as additional telemetry. The online deployment and end-to-end integration are still being developed.

### 4. Data visualization

ThingsBoard dashboards display current sensor values, historical trends, and—once the online inference integration is completed—predicted soil moisture.

### Architecture overview

```text
 PHYSICAL ENVIRONMENT
          |
          v
   PHYSICAL SENSORS
          |
          v
         ESP32
   Sensor acquisition
          |
       Wi-Fi
          |
          v
  THINGSBOARD CLOUD <-----------------------------+
  Telemetry storage                                |
          |                                        |
          | Historical data / input sequence       |
          v                                        |
   RENDER: FASTAPI                                 |
   Online inference API                            |
          |                                        |
          v                                        |
   TRAINED LSTM MODEL                              |
   Soil moisture forecast                          |
          |                                        |
          +----------- Prediction ----------------+
                                                   |
                                                   v
                                         THINGSBOARD DASHBOARD
```

The exact method used to provide the model with its historical input sequence must preserve the sampling interval, feature order, and preprocessing defined during model training.

## Hardware Components

The current physical prototype uses the following components:

| Component | Purpose | ESP32 connection |
|---|---|---|
| ESP32 DevKit V1 | Main controller and Wi-Fi communication | — |
| DHT22 | Ambient temperature and relative humidity | GPIO 4 |
| DS18B20 waterproof temperature sensor | Soil temperature measurement | GPIO 18 |
| HW-080 resistive soil moisture module | Soil moisture measurement | Analog GPIO 34; module power controlled by GPIO 25 |
| LDR with 10 kΩ resistor | Relative light-level measurement | Analog GPIO 35 |

### Hardware notes

- The DS18B20 uses the OneWire interface and requires an appropriate pull-up resistor on its data line.
- The soil moisture module is powered through a controllable ESP32 output in the current test firmware.
- The LDR circuit provides an analog reading. The current firmware reports the raw ADC value as `light_intensity`; this is not yet a calibrated physical illuminance measurement in lux.
- Soil moisture percentage conversion depends on calibration of the sensor in the actual soil.
- A water pump is not part of the implemented hardware.

The component list reflects the current prototype and may be updated as the hardware evolves.

## Embedded System and Firmware

The firmware is developed using the Arduino framework for ESP32.

Two firmware sketches are currently maintained in the `Esp32_Codes` directory:

- `Sensors_Testing/Sensors_Testing.ino`: used to test and validate individual sensor readings.
- `Thingsboard_Telemetry/Thingsboard_Telemetry.ino`: reads the physical sensors and sends telemetry to ThingsBoard Cloud.

### Current telemetry behavior

- Wi-Fi connection to the configured network.
- Sensor acquisition from the DHT22, DS18B20, soil moisture module, and LDR.
- Analog readings are averaged to reduce measurement noise.
- Soil moisture module power is switched through GPIO 25.
- Telemetry is sent to ThingsBoard approximately every 60 seconds.
- Deep sleep is disabled; the ESP32 remains active between transmissions.
- The firmware does not send a physical `pump_status`, because no pump is implemented.

### ThingsBoard connection

The firmware uses the ThingsBoard HTTP telemetry endpoint:

```text
http://eu.thingsboard.cloud/api/v1/<DEVICE_ACCESS_TOKEN>/telemetry
```

The device access token and Wi-Fi credentials must be configured locally in the firmware. Do not commit real credentials or access tokens to the repository.

## Machine Learning

### Soil moisture forecasting — LSTM

A Long Short-Term Memory (LSTM) neural network is used to forecast soil moisture.

The model is trained offline using Python and TensorFlow/Keras. The trained model is intended to be deployed for online inference; model training is not performed on the ESP32.

The training pipeline uses historical sensor measurements to construct an input sequence. The sequence length, input feature order, sampling interval, scaling parameters, and prediction horizon must remain consistent between training and online inference.

The project has used a 12-sample historical sequence and a 30-minute forecasting horizon. The training dataset uses a 30-minute sampling interval, so the live data pipeline must resample or otherwise prepare physical measurements to match the model's training cadence. Twelve one-minute ESP32 readings must not be treated as equivalent to twelve thirty-minute training samples.

The feature names used in the existing simulated data pipeline include:

- `temperature`
- `air_humidity`
- `soil_moisture`
- `light_intensity`

The model's definitive input feature list must be taken from the actual training script and saved preprocessing pipeline. Any additional feature used during training must also be provided at inference time in the same order and with compatible units.

### Model evaluation

Previous experimental results were:

| Metric | LSTM | Persistence baseline |
|---|---:|---:|
| MAE | 1.045 | 0.924 |
| RMSE | 1.643 | 2.539 |
| R² | 0.932 | 0.838 |

These results show lower RMSE and higher R² for the LSTM compared with the persistence baseline, while the baseline has a slightly lower MAE. The model therefore requires further evaluation and validation with real sensor measurements.

### Online inference with Render

The planned online inference service consists of:

- **FastAPI:** exposes an HTTP endpoint for prediction requests.
- **Render:** hosts the Python API as a web service.
- **TensorFlow/Keras:** loads and executes the trained LSTM model.
- **Preprocessing artifacts:** reproduce the scaling and input preparation used during training.

The API will receive a correctly formatted historical sequence and return a predicted soil moisture value for the configured forecasting horizon. The prediction can then be transmitted to ThingsBoard as additional telemetry.

The Render service and its integration with the physical ESP32 are under development. The repository should not be considered to contain a completed online inference deployment until the API has been deployed and tested end to end.

## Cloud Infrastructure

ThingsBoard Cloud is used as the IoT platform for:

- Device management and authentication.
- Telemetry reception and storage.
- Historical data visualization.
- Dashboard-based monitoring.
- Visualization of machine learning predictions when integrated.

The current cloud instance is hosted in the ThingsBoard Europe region:

```text
https://eu.thingsboard.cloud
```

The ESP32 sends telemetry through the HTTP device API. The machine learning service is a separate component and will provide prediction values to the cloud through the integration workflow.

## Telemetry

The current ESP32 firmware uses the following telemetry keys:

| Key | Description | Source |
|---|---|---|
| `temperature` | Ambient temperature in °C | DHT22 |
| `air_humidity` | Relative humidity in % | DHT22 |
| `soil_moisture` | Estimated soil moisture in % after calibration | HW-080 |
| `light_intensity` | Raw LDR ADC reading | LDR |
| `soil_temperature` | Soil temperature in °C | DS18B20 |

The `soil_temperature` key is an additional physical measurement. The four keys `temperature`, `air_humidity`, `soil_moisture`, and `light_intensity` are retained for compatibility with the existing simulated data pipeline.

The current firmware does not transmit `pump_status`.

The planned machine learning output key is:

```text
predicted_soil_moisture_30min
```

This prediction key should only be added to the dashboard after the online inference workflow is operational. The exact key and units must remain consistent between the API response and the telemetry sent to ThingsBoard.

### Sensor calibration and model compatibility

Raw sensor values must be calibrated and converted to units and ranges compatible with the model's training data. In particular:

- The LDR raw ADC reading is not directly equivalent to the simulator's light-intensity scale.
- Soil moisture percentage requires calibration using the actual sensor and soil.
- Physical measurements must be sampled or resampled to the LSTM's training interval.
- Missing or invalid sensor readings must be handled before constructing a model input sequence.

## Repository Structure

The repository includes the following main areas. The exact directory contents may evolve during development.

```text
Smart-Plant/
│
├── Esp32_Codes/
│   ├── Sensors_Testing/
│   │   └── Sensors_Testing.ino
│   └── Thingsboard_Telemetry/
│       └── Thingsboard_Telemetry.ino
│
├── Machine Learning/
│   ├── ANN/
│   ├── LSTM/
│   └── models/
│
├── Datasets/
│   ├── Original/
│   └── Processed/
│
├── Results/
│   ├── Figures/
│   └── Metrics/
│
├── Cloud/
│   └── Cloud (Simulated)/
│
├── .gitignore
├── LICENSE
└── README.md
```

The Render/FastAPI service may be maintained in a separate repository or added as a dedicated directory once its deployment structure is finalized.

## Technologies and Libraries

| Technology | Application |
|---|---|
| ESP32 DevKit V1 | Embedded data acquisition and Wi-Fi communication |
| Arduino IDE / Arduino framework | ESP32 firmware development |
| DHT sensor library | DHT22 communication |
| OneWire | DS18B20 communication |
| DallasTemperature | DS18B20 temperature readings |
| Python | Data processing and machine learning |
| TensorFlow / Keras | LSTM development and inference |
| NumPy | Numerical operations |
| Pandas | Dataset management and preprocessing |
| Scikit-learn | Data preprocessing and model evaluation |
| FastAPI | Online machine learning API |
| Uvicorn | ASGI server for FastAPI |
| Render | Hosting the online inference service |
| ThingsBoard Cloud | IoT telemetry storage and visualization |
| Git / GitHub | Version control and project management |

## Development Status

The project is being developed incrementally.

- [x] Initial dataset exploration and preprocessing.
- [x] Development and evaluation of the LSTM soil moisture forecasting model.
- [x] Comparison of the LSTM with a persistence baseline.
- [x] Development of the sensor data simulator.
- [x] Initial communication with ThingsBoard Cloud.
- [x] ESP32 sensor-testing firmware.
- [x] Physical sensor readings validated individually during testing.
- [x] ESP32 firmware for periodic ThingsBoard telemetry.
- [ ] Final calibration of physical soil moisture and light measurements.
- [ ] Validate physical data against the model's training feature ranges and units.
- [ ] Implement historical sequence preparation for online inference.
- [ ] Create and test the FastAPI prediction service.
- [ ] Deploy the inference API to Render.
- [ ] Connect online predictions to ThingsBoard telemetry.
- [ ] Complete and refine the ThingsBoard dashboard for desktop and mobile.
- [ ] Validate the complete system using real sensor measurements.
- [ ] Evaluate predictive performance under real operating conditions.

## Intended Use

Smart Plant is developed primarily for academic and experimental purposes. It explores the integration of embedded systems, IoT technologies, cloud infrastructure, and machine learning for plant monitoring and soil moisture forecasting.

The current implementation is a proof of concept, not a production-ready agricultural irrigation system. In particular, the physical pump and automated irrigation control have not been implemented.

## License

This project is distributed under the **MIT License**.

See the [LICENSE](LICENSE) file for more information.

---

**Smart Plant — Combining IoT and Machine Learning for Predictive Plant Monitoring.**
"""

output_path = "/mnt/data/README_updated.md"
pypandoc.convert_text(readme, "md", format="md", outputfile=output_path, extra_args=["--standalone"])
print(f"Created: {output_path}")
