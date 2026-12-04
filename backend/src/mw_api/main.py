from fastapi import FastAPI


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    # Disable native OTel logs due to fastapi 0.165.1 / opentelemetry-api 1.46.0 signature mismatch.
    app = FastAPI(title="MachineWatch API", telemetry={"logs": False})

    @app.get("/health")
    def health() -> dict[str, str]:
        """Return service health status."""
        return {"status": "ok"}

    return app
