
import os
import requests
from dotenv import load_dotenv

load_dotenv()

THINGSBOARD_URL = os.getenv("THINGSBOARD_URL")
THINGSBOARD_TOKEN = os.getenv("THINGSBOARD_TOKEN")


def send_telemetry(data):

    if not THINGSBOARD_URL or not THINGSBOARD_TOKEN:
        print("Error: ThingsBoard configuration not found.")
        return False

    url = f"{THINGSBOARD_URL}/api/v1/{THINGSBOARD_TOKEN}/telemetry"

    try:
        response = requests.post(
            url,
            json=data,
            timeout=10
        )

        if response.status_code == 200:
            print("Telemetry sent successfully!")
            return True

        print(f"Error: HTTP {response.status_code}")
        print(response.text)
        return False

    except requests.exceptions.RequestException as error:
        print(f"Connection error: {error}")
        return False
