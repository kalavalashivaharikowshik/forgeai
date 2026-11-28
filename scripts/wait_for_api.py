"""Wait until the ForgeAI API answers /health. Used by the hosted container at start-up."""

import sys
import time

import httpx

URL = "http://127.0.0.1:8000/health"

for _ in range(60):
    try:
        if httpx.get(URL, timeout=2).status_code == 200:
            sys.exit(0)
    except httpx.HTTPError:
        pass
    time.sleep(1)

print("The ForgeAI API did not start within 60 seconds.", file=sys.stderr)
sys.exit(1)
