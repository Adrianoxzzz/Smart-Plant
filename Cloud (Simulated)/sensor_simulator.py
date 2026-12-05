
import random


# Initial environmental conditions
state = {
    "temperature": 24.0,
    "air_humidity": 58.0,
    "soil_moisture": 42.0,
    "light_intensity": 900.0,
    "pump_status": 0
}


# Irrigation configuration
IRRIGATION_THRESHOLD = 35.0
IRRIGATION_TARGET = 60.0


def update_value(current, variation, minimum, maximum):
    """Update a variable using a small random variation."""

    new_value = current + random.uniform(-variation, variation)

    return round(max(minimum, min(maximum, new_value)), 1)


def generate_sensor_data():

    # 1. Temperature: gradual variations
    state["temperature"] = update_value(
        state["temperature"], 0.3, 18.0, 30.0
    )

    # 2. Air humidity: gradual variations
    state["air_humidity"] = update_value(
        state["air_humidity"], 0.8, 40.0, 75.0
    )

    # 3. Light intensity: gradual variations
    state["light_intensity"] = update_value(
        state["light_intensity"], 100, 50.0, 1800.0
    )

    # 4. Soil moisture dynamics

    if state["pump_status"] == 0:

        # Soil dries gradually
        drying_rate = random.uniform(0.08, 0.16)

        state["soil_moisture"] -= drying_rate

        # Activate irrigation when threshold is reached
        if state["soil_moisture"] <= IRRIGATION_THRESHOLD:
            state["pump_status"] = 1

    else:

        # Soil moisture increases while pump is ON
        irrigation_rate = random.uniform(0.8, 1.2)

        state["soil_moisture"] += irrigation_rate

        # Stop irrigation at target moisture
        if state["soil_moisture"] >= IRRIGATION_TARGET:
            state["soil_moisture"] = IRRIGATION_TARGET
            state["pump_status"] = 0

    # Keep moisture within valid limits
    state["soil_moisture"] = round(
        max(0.0, min(100.0, state["soil_moisture"])), 1
    )

    # Return current measurements
    return state.copy()
