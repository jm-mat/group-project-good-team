import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

SERVER_URL = "http://10.112.33.89:50222"

alert_packet = {
    "type": "BED_ALERT",
    "class_id": 2,
    "label": "UNSAFE",
    "unsafe_count": 5
}

request = Request(
    f"{SERVER_URL}/simulate-fall",
    data=(json.dumps(alert_packet) + "\n").encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

try:
    with urlopen(request, timeout=5) as response:
        response_body = response.read().decode("utf-8")

        print(f"HTTP status: {response.status}")
        print(f"Server response: {response_body}")

except HTTPError as error:
    print(f"HTTP error {error.code}: {error.read().decode()}")

except URLError as error:
    print(f"Connection failed: {error.reason}")