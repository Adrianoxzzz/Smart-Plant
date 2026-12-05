"""
main.py

Smart Plant main application.

1. Generates simulated sensor data (one measurement per 30 simulated minutes).
2. Adds measurements to the LSTM history.
3. Generates multi-horizon soil moisture predictions and the time to
   the irrigation threshold.
4. Sends sensor data and predictions to ThingsBoard.
"""

import time
from datetime import datetime

import sensor_simulator
from sensor_simulator import generate_sensor_data, get_measurement_time
from thingsboard_client import send_telemetry

# Import the LSTM inference module.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIRECTORY = PROJECT_ROOT / "Machine Learning"

sys.path.insert(0, str(ML_DIRECTORY))

import lstm_inference
from lstm_inference import (
    add_measurement,
    predict_soil_moisture,
    get_history_status,
    set_thresholds,
)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

# Real time between loop iterations. In simulation each iteration is ONE
# measurement of SIM_STEP_MINUTES simulated minutes.
SEND_INTERVAL_SECONDS = 60

# True: use the simulator clock (30 simulated minutes per iteration).
# False: use the real clock (for a real sensor sending data over time).
USE_SIMULATED_CLOCK = True

# Fill the LSTM history at start-up so predictions are available
# immediately, instead of waiting for WINDOW_SIZE iterations.
WARMUP_ON_START = True


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def measurement_timestamp():
    return get_measurement_time() if USE_SIMULATED_CLOCK else datetime.now()


def warm_up_history():
    """Generate WINDOW_SIZE simulated measurements without waiting."""

    print("Warming up the LSTM history...")

    stored = 0
    attempts = 0

    while (
        stored < lstm_inference.WINDOW_SIZE
        and attempts < lstm_inference.WINDOW_SIZE * 3
    ):
        attempts += 1
        sensor_data = generate_sensor_data()

        if add_measurement(sensor_data, measurement_timestamp()):
            stored += 1

    print(f"History filled: {stored}/{lstm_inference.WINDOW_SIZE} measurements")


def describe_time(minutes, extrapolated):
    if minutes < 0:
        return f"no crossing predicted within {lstm_inference.MAX_TTT_MINUTES // 60} h"

    text = f"{minutes:.0f} minutes"

    if extrapolated:
        text += " (extrapolated beyond the 6 h forecast)"

    return text


# ---------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------

def main():

    # The time-to-threshold uses the thresholds of the real controller.
    set_thresholds(
        sensor_simulator.LOWER_THRESHOLD,
        sensor_simulator.UPPER_THRESHOLD,
    )

    print("=" * 50)
    print("SMART PLANT - IoT MONITORING SYSTEM")
    print("=" * 50)

    print("Starting sensor simulation...")
    print("Irrigation controller: Hysteresis")
    print(f"Lower threshold: {sensor_simulator.LOWER_THRESHOLD}%")
    print(f"Upper threshold: {sensor_simulator.UPPER_THRESHOLD}%")
    print("LSTM: Multi-horizon soil moisture forecasting (v2)")

    if sensor_simulator.SIM_STEP_MINUTES != lstm_inference.SAMPLING_MINUTES:
        print(
            "WARNING: the simulator step "
            f"({sensor_simulator.SIM_STEP_MINUTES} min) differs from the "
            f"model sampling interval ({lstm_inference.SAMPLING_MINUTES} min)."
        )

    print("=" * 50)

    if WARMUP_ON_START and USE_SIMULATED_CLOCK:
        warm_up_history()

    last_prediction = {"lstm_ready": 0}

    while True:

        try:
            # 1. Generate sensor measurements.
            sensor_data = generate_sensor_data()

            current_time = measurement_timestamp()

            # 2. Add measurement to LSTM history. In real-clock mode the
            # module only stores one measurement every 30 minutes.
            measurement_added = add_measurement(sensor_data, current_time)

            # 3. New prediction only when there is a new measurement.
            if measurement_added:
                last_prediction = predict_soil_moisture()

            prediction_data = last_prediction
            status = get_history_status()

            # 4. Prepare telemetry.
            telemetry = sensor_data.copy()

            if prediction_data.get("lstm_ready") == 1:
                telemetry.update(prediction_data)

            telemetry.update(status)

            # 5. Send telemetry to ThingsBoard.
            send_telemetry(telemetry)

            # 6. Console information.
            print("\n" + "-" * 50)
            print(f"Timestamp: {current_time.strftime('%Y-%m-%d %H:%M:%S')}")

            print("\nSENSOR DATA")
            print(f"Temperature:    {sensor_data['temperature']} °C")
            print(f"Air humidity:   {sensor_data['air_humidity']} %")
            print(f"Soil moisture:  {sensor_data['soil_moisture']} %")
            print(f"Light:          {sensor_data['light_intensity']} lux")
            print(f"Pump status:    {'ON' if sensor_data['pump_status'] else 'OFF'}")

            print("\nLSTM STATUS")
            print(
                f"History: {status['lstm_history_count']}/"
                f"{status['lstm_history_required']}"
            )

            if prediction_data.get("lstm_ready") == 1:
                print("\nSOIL MOISTURE FORECAST")

                print("30 min: ", prediction_data["predicted_soil_moisture_30m"], "%")
                print("60 min: ", prediction_data["predicted_soil_moisture_60m"], "%")
                print("2 hours:", prediction_data["predicted_soil_moisture_120m"], "%")
                print("3 hours:", prediction_data["predicted_soil_moisture_180m"], "%")
                print("6 hours:", prediction_data["predicted_soil_moisture_360m"], "%")
                print(
                    "Trend:  ",
                    prediction_data["moisture_trend_pp_per_hour"],
                    "pp/hour",
                )

                extrapolated = bool(
                    prediction_data["threshold_crossing_extrapolated"]
                )

                if sensor_data["pump_status"] == 0:
                    print(
                        f"Time to irrigation threshold "
                        f"({prediction_data['lstm_lower_threshold']}%):",
                        describe_time(
                            prediction_data["time_to_lower_threshold_min"],
                            extrapolated,
                        ),
                    )
                else:
                    print(
                        f"Time to stop irrigation "
                        f"({prediction_data['lstm_upper_threshold']}%):",
                        describe_time(
                            prediction_data["time_to_upper_threshold_min"],
                            extrapolated,
                        ),
                    )

            elif "lstm_error" in prediction_data:
                print("LSTM error:", prediction_data["lstm_error"])

            else:
                print("Waiting for historical measurements.")

            print("\nTelemetry sent to ThingsBoard.")
            print("-" * 50)

        except KeyboardInterrupt:
            print("\nSmart Plant stopped by user.")
            break

        except Exception as error:
            print(f"\nMain loop error: {error}")

        # 7. Wait until next simulated measurement.
        try:
            time.sleep(SEND_INTERVAL_SECONDS)
        except KeyboardInterrupt:
            print("\nSmart Plant stopped by user.")
            break


if __name__ == "__main__":
    main()