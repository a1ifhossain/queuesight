"""HTTP API and dashboard."""

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .detector import Detector
from .monitor import Monitor, zones_from

Fraction = Annotated[float, Field(ge=0, le=1)]


class ZoneIn(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    kind: Literal["queue", "counter"]
    points: list[tuple[Fraction, Fraction]] = Field(min_length=3, max_length=20)


def create_app(monitor: Monitor | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.monitor = monitor or Monitor(
            os.environ.get("QUEUESIGHT_SOURCE", "0"),
            Detector(os.environ.get("QUEUESIGHT_MODEL", "dfine-s")),
            os.environ.get("QUEUESIGHT_DB", "data/queuesight.db"),
        )
        app.state.monitor.start()
        yield
        app.state.monitor.stop()

    app = FastAPI(title="Queuesight", lifespan=lifespan)

    @app.get("/api/state")
    def state(request: Request):
        return request.app.state.monitor.state()

    @app.get("/api/events")
    def events(request: Request):
        return request.app.state.monitor.events()

    @app.get("/api/zones")
    def zones(request: Request):
        return [asdict(z) for z in request.app.state.monitor.zones]

    @app.put("/api/zones")
    def set_zones(request: Request, zones: list[ZoneIn]):
        if len({z.name for z in zones}) != len(zones):
            raise HTTPException(422, "Every zone needs its own name.")
        request.app.state.monitor.set_zones(zones_from([z.model_dump() for z in zones]))
        return zones

    @app.get("/api/video")
    def video(request: Request):
        def pictures():
            last = b""
            while True:
                picture = request.app.state.monitor.next_picture(last)
                if picture is last:  # nothing new for a while; end so threads are not held
                    return
                last = picture
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + picture + b"\r\n"

        return StreamingResponse(pictures(), media_type="multipart/x-mixed-replace; boundary=frame")

    app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
    return app


app = create_app()
