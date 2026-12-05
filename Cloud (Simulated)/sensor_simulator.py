"""
sensor_simulator.py

Simulates environmental measurements and controls irrigation
using a hysteresis controller.

Each call to generate_sensor_data() represents ONE MEASUREMENT every
SIM_STEP_MINUTES of simulated time (30 min, the sampling interval of the
LSTM). The simulation keeps its own clock, so the forecasting model
receives realistic timestamps without waiting 30 real minutes between
measurements.
"""

import math
import random
from datetime import datetime, timedelta


# ---------------------------------------------------------
# CONTROLLER CONFIGURATION
# ---------------------------------------------------------

# Hysteresis thresholds of the irrigation controller. The defaults are
# the thresholds used when evaluating the model on the Edge IoT dataset;
# replace them with your own firmware thresholds when you switch to
# data from your sensor (and retrain the model with that data).
LOWER_THRESHOLD = 57.3
UPPER_THRESHOLD = 82.1

# Simulated time between two measurements (must match the model).
SIM_STEP_MINUTES = 30


# ---------------------------------------------------------
# SOIL MOISTURE DYNAMICS (per simulated step)
# ---------------------------------------------------------

# Drying with the pump OFF, in percentage points per 30 minutes. It is
# faster during the day (light / temperature). Average ~0.5 pp per step,
# which matches the scale of the changes seen in the training dataset
# (persistence error of ~0.5 pp per step).
DRYING_BASE = 0.35
DRYING_DAYLIGHT_EXTRA = 0.40
DRYING_RANDOMNESS = 0.10

# Wetting with the pump ON, in percentage points per 30 minutes.
WETTING_MIN = 3.0
WETTING_MAX = 5.0

# Sensor noise on the soil moisture reading.
MOISTURE_NOISE = 0.15


# ---------------------------------------------------------
# INITIAL STATE
# ---------------------------------------------------------

temperature = 24.0
air_humidity = 58.0
soil_moisture = 72.0
light_intensity = 900.0

pump_status = 0

# Simulated clock: starts at the beginning of the current hour.
_sim_time = datetime.now().replace(minute=0, second=0, microsecond=0)
_measurement_time = _sim_time


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def limit(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def get_measurement_time():
    """Simulated timestamp of the last generated measurement."""
    return _measurement_time


def daylight_factor(moment):
    """0 at night, 1 at midday (sunrise 06:00, sunset 18:00)."""
    hour = moment.hour + moment.minute / 60.0
    if hour < 6.0 or hour > 18.0:
        return 0.0
    return math.sin(math.pi * (hour - 6.0) / 12.0)


def update_pump_controller():
    """
    Hysteresis controller.

    OFF -> ON when soil moisture <= lower threshold.
    ON  -> OFF when soil moisture >= upper threshold.
    """

    global pump_status

    if pump_status == 0 and soil_moisture <= LOWER_THRESHOLD:
        pump_status = 1

    elif pump_status == 1 and soil_moisture >= UPPER_THRESHOLD:
        pump_status = 0


# ---------------------------------------------------------
# SENSOR SIMULATION
# ---------------------------------------------------------

def generate_sensor_data():
    """
    Generates one measurement and advances the simulated clock by
    SIM_STEP_MINUTES.
    """

    global temperature
    global air_humidity
    global soil_moisture
    global light_intensity
    global pump_status
    global _sim_time
    global _measurement_time

    _measurement_time = _sim_time
    daylight = daylight_factor(_measurement_time)

    # 1. Update pump state using current soil moisture.
    update_pump_controller()

    # 2. Soil moisture dynamics (one 30-minute step).
    if pump_status == 1:
        # Irrigation increases soil moisture.
        soil_moisture += random.uniform(WETTING_MIN, WETTING_MAX)
    else:
        # Soil dries faster during the day.
        drying = (
            DRYING_BASE
            + DRYING_DAYLIGHT_EXTRA * daylight
            + random.uniform(-DRYING_RANDOMNESS, DRYING_RANDOMNESS)
        )
        soil_moisture -= max(drying, 0.0)

    soil_moisture += random.gauss(0.0, MOISTURE_NOISE)
    soil_moisture = limit(soil_moisture, 0.0, 100.0)

    # 3. Environmental variables follow a daily cycle plus slow noise.
    target_temperature = 21.0 + 6.0 * daylight
    temperature += 0.3 * (target_temperature - temperature) + random.uniform(-0.3, 0.3)
    temperature = limit(temperature, 18.0, 32.0)

    target_humidity = 68.0 - 18.0 * daylight
    air_humidity += 0.3 * (target_humidity - air_humidity) + random.uniform(-1.0, 1.0)
    air_humidity = limit(air_humidity, 35.0, 85.0)

    target_light = 100.0 + 1300.0 * daylight
    light_intensity += 0.6 * (target_light - light_intensity) + random.uniform(-40.0, 40.0)
    light_intensity = limit(light_intensity, 100.0, 1500.0)

    # 4. Advance the simulated clock.
    _sim_time += timedelta(minutes=SIM_STEP_MINUTES)

    # 5. Return telemetry.
    return {
        "temperature": round(temperature, 2),
        "air_humidity": round(air_humidity, 2),
        "soil_moisture": round(soil_moisture, 2),
        "light_intensity": round(light_intensity, 2),
        "pump_status": int(pump_status),
    }