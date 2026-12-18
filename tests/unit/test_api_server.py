from lre.api import __main__ as api_server
from lre.config.settings import LRESettings


def test_server_entrypoint_uses_validated_settings(monkeypatch) -> None:
    settings = LRESettings(
        host="0.0.0.0",
        port=9001,
        api_auth_token="server-token",
        log_level="WARNING",
    )
    captured: dict[str, object] = {}

    def fake_run(
        application: str,
        *,
        host: str,
        port: int,
        log_level: str,
    ) -> None:
        captured.update(
            application=application,
            host=host,
            port=port,
            log_level=log_level,
        )

    monkeypatch.setattr(api_server, "get_settings", lambda: settings)
    monkeypatch.setattr(api_server.uvicorn, "run", fake_run)

    api_server.main()

    assert captured == {
        "application": "lre.api.app:app",
        "host": "0.0.0.0",
        "port": 9001,
        "log_level": "warning",
    }
