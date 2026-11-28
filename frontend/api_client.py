"""The only module that talks to the ForgeAI HTTP API. Pages call these methods, never HTTP."""

from typing import Any

import httpx


class ApiError(RuntimeError):
    """A readable error for the UI: backend unreachable or an HTTP error with its detail."""


class ForgeClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(
                f"Cannot reach the ForgeAI API at {self.base_url} ({exc}). "
                "Start it with: forge serve"
            ) from exc
        if response.is_error:
            try:
                body = response.json()
                detail = body.get("detail", body) if isinstance(body, dict) else body
            except ValueError:
                detail = response.text
            raise ApiError(f"{response.status_code}: {detail}")
        return response

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health").json()

    def runs(self) -> list[dict[str, Any]]:
        return self._request("GET", "/runs").json()

    def run(self, name: str) -> dict[str, Any]:
        return self._request("GET", f"/runs/{name}").json()

    def report(self, name: str) -> str:
        return self._request("GET", f"/runs/{name}/report").text

    def artifact(self, name: str, file_name: str) -> Any:
        return self._request("GET", f"/runs/{name}/artifacts/{file_name}").json()
