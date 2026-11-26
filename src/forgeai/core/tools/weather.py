"""Weather tool using the free, keyless Open-Meteo API."""

import httpx
from pydantic import Field

from forgeai.core.schemas import ForgeModel, ToolName
from forgeai.core.tools.base import Tool, ToolError

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


class WeatherArgs(ForgeModel):
    city: str = Field(min_length=1, description="City name, e.g. 'Chennai'")


class WeatherTool(Tool):
    name = ToolName.WEATHER
    summary = (
        "Get the current weather for a city (public Open-Meteo API). "
        "Use ONLY when the brief explicitly needs live weather."
    )
    args_model = WeatherArgs

    def __init__(
        self, *, transport: httpx.BaseTransport | None = None, timeout_s: float = 10.0
    ) -> None:
        self._http = httpx.Client(timeout=timeout_s, transport=transport)

    def _run(self, args: WeatherArgs) -> str:
        try:
            geo = self._http.get(GEOCODING_URL, params={"name": args.city, "count": 1})
            geo.raise_for_status()
            places = geo.json().get("results") or []
            if not places:
                raise ToolError(f"City not found: {args.city}")
            place = places[0]
            forecast = self._http.get(
                FORECAST_URL,
                params={
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,wind_speed_10m",
                },
            )
            forecast.raise_for_status()
        except httpx.HTTPError as exc:
            raise ToolError(f"Weather service unavailable: {exc}") from exc

        current = forecast.json()["current"]
        return (
            f"Current weather in {place['name']}, {place.get('country', '')}: "
            f"{current['temperature_2m']}°C, wind {current['wind_speed_10m']} km/h "
            f"(as of {current['time']})."
        )
