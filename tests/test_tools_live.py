"""Live test against the real Open-Meteo API (needs internet).

Run with:  pytest -m live -v -s -k weather
"""

import pytest

from forgeai.core.tools import WeatherTool

pytestmark = pytest.mark.live


def test_real_weather_api():
    result = WeatherTool().invoke({"city": "Chennai"})
    print(f"\n{result.as_text()}")
    assert result.ok
    assert "°C" in result.output
