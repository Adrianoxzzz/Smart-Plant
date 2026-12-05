# Smart Plant 🌱

**An IoT-based smart plant monitoring and predictive irrigation system.**

Smart Plant combines embedded systems, environmental sensors, cloud connectivity, and machine learning to monitor plant growing conditions, predict soil moisture evolution, and anticipate potential irrigation requirements.

The project explores how Internet of Things (IoT) technologies and artificial intelligence can be integrated into an accessible platform for intelligent plant monitoring.

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [System Architecture](#system-architecture)
- [Hardware Components](#hardware-components)
- [Machine Learning Models](#machine-learning-models)
- [Cloud Infrastructure](#cloud-infrastructure)
- [Data Acquisition and Simulation](#data-acquisition-and-simulation)
- [Repository Structure](#repository-structure)
- [Technologies and Libraries](#technologies-and-libraries)
- [Development Roadmap](#development-roadmap)
- [Intended Use](#intended-use)
- [License](#license)

## Overview

The main objective of Smart Plant is to develop a monitoring system capable of collecting environmental and soil measurements and using this information to understand and anticipate changes in plant growing conditions.

Unlike conventional monitoring systems that only display current sensor measurements, Smart Plant incorporates machine learning models to extract additional information from the collected data.

The system focuses on two main capabilities:

1. **Soil Moisture Forecasting:** Predicting soil moisture levels 30 minutes into the future using an LSTM neural network.
2. **Irrigation State Classification:** Estimating the pump activation state based on current environmental and soil conditions using an Artificial Neural Network (ANN).

The collected measurements and model predictions are intended to be accessible through a cloud-based dashboard.

## Project Objectives

The main objectives are:

- Develop an embedded system for environmental and soil data acquisition.
- Monitor temperature, humidity, soil moisture, and light intensity.
- Establish wireless communication between the monitoring device and a cloud platform.
- Store and visualize sensor measurements remotely.
- Develop machine learning models for soil moisture forecasting and irrigation state classification.
- Integrate predictive information into the monitoring dashboard.
- Explore the potential of predictive analysis to support more informed irrigation decisions.

## System Architecture

The proposed system is divided into four main components:

### 1. Data Acquisition

An ESP32-based embedded system collects measurements from the connected sensors.

The device is responsible for reading the sensors, processing the measurements, and transmitting the acquired information through a Wi-Fi connection.

### 2. Cloud Communication and Storage

The sensor measurements are transmitted to ThingsBoard Cloud, which acts as the central IoT platform.

It manages incoming telemetry, stores historical measurements, and provides interfaces for remote monitoring.

### 3. Machine Learning

Python is used to develop, train, and execute the machine learning models.

The models process historical and current measurements to generate predictions that can subsequently be transmitted to the cloud platform.

### 4. Data Visualization

ThingsBoard dashboards provide a graphical interface for displaying current measurements, historical trends, and machine learning predictions.

### Proposed Architecture Diagram

```text
              ENVIRONMENT
                   |
             SENSOR SYSTEM
                   |
                 ESP32
                   |
                Wi-Fi
                   |
                   v
           THINGSBOARD CLOUD
             /           \
        TELEMETRY      DASHBOARD
             |
             v
       PYTHON PROCESS
             |
       MACHINE LEARNING
          /       \
        LSTM      ANN
          \       /
           PREDICTIONS
                |
                v
         THINGSBOARD CLOUD
```

During the initial development stage, simulated sensor measurements and a local Python process are used to test the cloud communication infrastructure before integrating the physical ESP32 device.

## Hardware Components

The planned hardware configuration includes:

| Component | Purpose |
|---|---|
| ESP32 DevKitC | Main embedded controller and wireless communication |
| DHT22 | Ambient temperature and relative humidity measurement |
| DS18B20 | Soil temperature measurement |
| BH1750 | Light intensity measurement |
| Capacitive Soil Moisture Sensor | Soil moisture measurement |

Alternative components may be considered depending on availability, cost, and compatibility.

## Machine Learning Models

Two neural network models are being developed as part of the project.

### 1. Soil Moisture Forecasting — LSTM

A Long Short-Term Memory (LSTM) network is used to forecast soil moisture levels 30 minutes into the future.

The model receives a sequence of 12 consecutive measurements, corresponding to approximately six hours of historical data.

Its input features are:

- Ambient temperature.
- Relative humidity.
- Soil moisture.
- Light intensity.
- Pump status.

The output is a single predicted soil moisture value for the next 30-minute interval.

**Current test results:**

| Metric | LSTM | Persistence Baseline |
|---|---:|---:|
| MAE | 1.045 | 0.924 |
| RMSE | 1.643 | 2.539 |
| R² | 0.932 | 0.838 |

These results show that the LSTM reduces larger prediction errors and improves RMSE and R² compared with the persistence baseline, although its MAE is slightly higher. Further evaluation and improvements are therefore required.

### 2. Irrigation State Classification — ANN

An Artificial Neural Network is used to classify the pump activation state based on the current environmental and soil measurements.

The model considers:

- Ambient temperature.
- Relative humidity.
- Soil moisture.
- Light intensity.

Its output represents the estimated pump state.

This model explores the relationship between environmental conditions and irrigation system operation.

**Note:** Pump state classification is not equivalent to independently determining whether a plant requires irrigation. The model learns patterns from its training labels.

## Cloud Infrastructure

ThingsBoard Cloud is selected as the IoT platform for managing sensor telemetry and remote visualization.

The platform is intended to provide:

- Device management and authentication.
- Telemetry reception and storage.
- Historical data visualization.
- Real-time monitoring dashboards.
- Visualization of machine learning predictions.

Communication with ThingsBoard is implemented through its HTTP telemetry API.

The ESP32 will transmit sensor measurements directly to the platform. An external Python process will execute the machine learning models and send their predictions as additional telemetry.

## Data Acquisition and Simulation

During development, simulated sensor measurements are used to test the communication infrastructure before the physical hardware becomes available.

The simulator generates representative values for the expected sensor variables and periodically transmits them to ThingsBoard.

The initial transmission interval is approximately one minute.

Once the ESP32 is integrated, the simulated measurements will be replaced by actual sensor readings.

## Repository Structure

The repository is organized into separate directories for machine learning, datasets, cloud communication, and embedded firmware.

```text
Smart-Plant/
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
│   └── simulate_and_send.py
│
├── Firmware/
│   └── ESP32/
│
├── .gitignore
├── LICENSE
└── README.md
```

The directory names and internal organization may evolve as development progresses.

## Technologies and Libraries

The project uses the following technologies:

| Technology | Application |
|---|---|
| Python | Data processing and machine learning |
| TensorFlow / Keras | Neural network development and inference |
| NumPy | Numerical operations |
| Pandas | Dataset management and preprocessing |
| Scikit-learn | Data preprocessing and model evaluation |
| Matplotlib | Data visualization and model evaluation |
| Arduino Framework / ESP32 | Embedded firmware development |
| ThingsBoard Cloud | IoT telemetry management and visualization |
| Git / GitHub | Version control and project management |

Additional libraries may be introduced as the system evolves.

## Development Roadmap

The project is being developed incrementally.

- [x] Initial dataset exploration and preprocessing.
- [x] Development of an ANN for pump state classification.
- [x] Development of an LSTM for soil moisture forecasting.
- [x] Initial model evaluation and comparison with a baseline.
- [x] Development of the sensor data simulator.
- [x] Establish communication with ThingsBoard Cloud.
- [ ] Configure telemetry storage and dashboards. (In progress)
- [x] Integrate machine learning predictions into the cloud platform.
- [ ] Implement physical sensor acquisition using the ESP32.
- [ ] Validate the complete system using real sensor measurements.
- [ ] Evaluate the predictive capabilities under real operating conditions.

## Intended Use

This project is developed primarily for academic and experimental purposes. Its objective is to explore the integration of embedded systems, IoT technologies, cloud infrastructure, and machine learning in plant monitoring and predictive irrigation applications.

Although the proposed architecture could be extended into a commercial application, the current implementation is intended as a proof of concept rather than a production-ready agricultural system.

## License

This project is distributed under the **MIT License**.

See the [LICENSE](LICENSE) file for more information.

---

**Smart Plant — Combining IoT and Machine Learning for Predictive Plant Monitoring.**
