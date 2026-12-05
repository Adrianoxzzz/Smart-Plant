
import time
import sys
from pathlib import Path
from datetime import datetime

from sensor_simulator import generate_sensor_data
from thingsboard_client import send_telemetry


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_DIR / "Machine Learning"

sys.path.append(str(ML_DIR))

from ann_inference import predict_irrigation

from lstm_inference import (
    add_measurement,
    predict_soil_moisture,
    get_history_status
)


# ==========================================
# CONFIGURATION
# ==========================================

SAMPLING_INTERVAL = 60


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("===================================")
    print("          SMART PLANT")
    print("===================================")

    print("Sensor simulation: ON")
    print("ANN irrigation prediction: ON")
    print("LSTM soil moisture prediction: ON")
    print("ThingsBoard telemetry: ON")

    print(f"Sampling interval: {SAMPLING_INTERVAL} seconds")
    print("Press CTRL+C to stop.\n")

    try:

        while True:

            # ----------------------------------
            # 1. GENERATE SENSOR DATA
            # ----------------------------------

            sensor_data = generate_sensor_data()

            # ----------------------------------
            # 2. ANN INFERENCE
            # ----------------------------------

            ann_results = predict_irrigation(sensor_data)

            # ----------------------------------
            # 3. LSTM HISTORICAL DATA
            # ----------------------------------

            lstm_measurement_recorded = add_measurement(
                sensor_data,
                datetime.now()
            )

            lstm_results = {}

            # ----------------------------------
            # 4. LSTM PREDICTION
            # ----------------------------------

            if lstm_measurement_recorded:

                prediction = predict_soil_moisture()

                if prediction is not None:

                    lstm_results = {
                        "predicted_soil_moisture_30m": prediction
                    }

                    print("\n-----------------------------------")
                    print("LSTM SOIL MOISTURE FORECAST")
                    print("-----------------------------------")
                    print(f"Predicted moisture: {prediction:.2f}%")
                    print("Forecast horizon: 30 minutes")

            # ----------------------------------
            # 5. LSTM HISTORY STATUS
            # ----------------------------------

            lstm_status = get_history_status()

            # ----------------------------------
            # 6. COMBINE TELEMETRY
            # ----------------------------------

            telemetry_data = {
                **sensor_data,
                **ann_results,
                **lstm_results,
                **lstm_status
            }

            # ----------------------------------
            # 7. DISPLAY MEASUREMENTS
            # ----------------------------------

            timestamp = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            print(f"\n[{timestamp}] SMART PLANT")
            print("-----------------------------------")

            print("SENSOR MEASUREMENTS")

            for key, value in sensor_data.items():
                print(f"{key}: {value}")

            print("\nANN IRRIGATION PREDICTION")

            for key, value in ann_results.items():
                print(f"{key}: {value}")

            print("\nLSTM STATUS")

            for key, value in lstm_status.items():
                print(f"{key}: {value}")

            if lstm_results:
                print("\nLSTM PREDICTION")

                for key, value in lstm_results.items():
                    print(f"{key}: {value}")

            # ----------------------------------
            # 8. SEND DATA TO THINGSBOARD
            # ----------------------------------

            send_telemetry(telemetry_data)

            print("\nTelemetry sent successfully.")
            print(f"Waiting {SAMPLING_INTERVAL} seconds...")
            print("-----------------------------------")

            # ----------------------------------
            # 9. WAIT FOR NEXT CYCLE
            # ----------------------------------

            time.sleep(SAMPLING_INTERVAL)

    except KeyboardInterrupt:

        print("\nSmart Plant simulator stopped.")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
