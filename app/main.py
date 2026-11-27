"""FastAPI surface for the curling scoring referee.

OpenAPI / Swagger UI is served at ``/docs``.  Create the match there with the
first end's hammer, then drive the ends with the JSON endpoints below.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Path, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import clock, service
from .db import Conflict, initialise

DEFAULT_DB = "curling.db"


class CreateMatch(BaseModel):
    first_hammer: str = Field(
        ..., description="Team holding the hammer (throwing last) in end 1."
    )
    time_limit_seconds: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional thinking-time budget in seconds for each team.  When set "
            "the match is timed: every end is clocked, 16 throws must be "
            "confirmed per end, and leftover time carries over."
        ),
    )


class SetHammer(BaseModel):
    first_hammer: str


class AddStone(BaseModel):
    color: str


class Comparison(BaseModel):
    closer_id: int
    farther_id: int


class CorrectMeasurements(BaseModel):
    pairs: list[Comparison] = Field(
        ..., description="Complete corrected measurement set for the end."
    )


def create_app(db_path: str | None = None) -> FastAPI:
    db = db_path or DEFAULT_DB

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        initialise(db)
        yield

    app = FastAPI(
        title="Curling Referee API",
        version="1.1.0",
        description=(
            "Track ends from the side of the sheet.  Register stones in the "
            "house, record pairwise closeness measurements, and ask for every "
            "end score still consistent with the strict order.  The next end may "
            "be opened only when all consistent scores agree on the hammer.  "
            "Optionally give each team a thinking-time budget: the referee "
            "starts the clock per end, every delivered throw is confirmed in "
            "order, and a team that runs out of time is flagged."
        ),
        lifespan=lifespan,
    )
    app.state.db_path = db

    @app.exception_handler(service.NotFound)
    async def _not_found(_request, exc: service.NotFound):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(service.InvalidRequest)
    async def _invalid(_request, exc: service.InvalidRequest):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(Conflict)
    async def _conflict(_request, exc: Conflict):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/", summary="Health check")
    def root():
        return {"service": "curling-referee", "docs": "/docs"}

    @app.post("/matches", status_code=201, summary="Create a match")
    def create_match(payload: CreateMatch):
        return service.create_match(
            db, payload.first_hammer, payload.time_limit_seconds
        ).to_dict()

    @app.get("/matches", summary="List matches")
    def list_matches():
        return [m.to_dict() for m in service.list_matches(db)]

    @app.get("/matches/{match_id}", summary="Match with totals and ends")
    def get_match(match_id: int):
        return service.get_match(db, match_id).to_dict()

    @app.put(
        "/matches/{match_id}/first-hammer",
        summary="Set the first hammer before play is recorded",
    )
    def set_first_hammer(match_id: int, payload: SetHammer):
        return service.set_first_hammer(db, match_id, payload.first_hammer).to_dict()

    @app.get("/matches/{match_id}/ends/{end_no}", summary="One end")
    def get_end(match_id: int, end_no: int = Path(ge=1)):
        return service.get_end(db, match_id, end_no).to_dict()

    @app.post(
        "/matches/{match_id}/ends/{end_no}/stones",
        status_code=201,
        summary="Register a stone in the house (max 8 per colour)",
    )
    def add_stone(match_id: int, payload: AddStone, end_no: int = Path(ge=1)):
        return service.add_stone(db, match_id, end_no, payload.color).to_dict()

    @app.delete(
        "/matches/{match_id}/ends/{end_no}/stones/{stone_id}",
        summary="Remove a stone and its measurements",
    )
    def remove_stone(match_id: int, stone_id: int, end_no: int = Path(ge=1)):
        return service.remove_stone(db, match_id, end_no, stone_id).to_dict()

    @app.post(
        "/matches/{match_id}/ends/{end_no}/comparisons",
        status_code=201,
        summary="Record that one stone is closer than another",
    )
    def add_comparison(match_id: int, payload: Comparison, end_no: int = Path(ge=1)):
        return service.add_comparison(
            db, match_id, end_no, payload.closer_id, payload.farther_id
        ).to_dict()

    @app.delete(
        "/matches/{match_id}/ends/{end_no}/comparisons/{comparison_id}",
        summary="Remove one measurement",
    )
    def delete_comparison(
        match_id: int, comparison_id: int, end_no: int = Path(ge=1)
    ):
        return service.delete_comparison(
            db, match_id, end_no, comparison_id
        ).to_dict()

    @app.put(
        "/matches/{match_id}/ends/{end_no}/comparisons",
        summary="Replace the end's measurements atomically (correction)",
    )
    def replace_measurements(
        match_id: int, payload: CorrectMeasurements, end_no: int = Path(ge=1)
    ):
        pairs = [(p.closer_id, p.farther_id) for p in payload.pairs]
        return service.replace_measurements(db, match_id, end_no, pairs).to_dict()

    @app.post(
        "/matches/{match_id}/ends/{end_no}/open-next",
        status_code=201,
        summary="Open the next end when the hammer is uniquely implied",
    )
    def open_next_end(match_id: int, end_no: int = Path(ge=1)):
        return service.open_next_end(db, match_id, end_no).to_dict()

    @app.get(
        "/matches/{match_id}/clock",
        summary="Clock: current throwing team, throw number, remaining times",
    )
    def get_clock(match_id: int):
        return service.get_clock(db, match_id).to_dict()

    @app.post(
        "/matches/{match_id}/ends/{end_no}/clock/start",
        status_code=201,
        summary="Start the end's thinking-time clock (non-hammer team first)",
    )
    def start_clock(match_id: int, end_no: int = Path(ge=1)):
        return service.start_clock(db, match_id, end_no).to_dict()

    @app.post(
        "/matches/{match_id}/ends/{end_no}/throws/{throw_no}/confirm",
        status_code=201,
        summary=(
            "Confirm a delivered throw; switches the clock to the other team. "
            "Sequential numbers only; resending a confirmed throw is idempotent."
        ),
    )
    def confirm_throw(
        match_id: int,
        response: Response,
        end_no: int = Path(ge=1),
        throw_no: int = Path(ge=1, le=clock.THROWS_PER_END),
    ):
        status, created = service.confirm_throw(db, match_id, end_no, throw_no)
        if not created:
            response.status_code = 200  # idempotent resend of a confirmed throw
        return status.to_dict()

    return app


app = create_app()
