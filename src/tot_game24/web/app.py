"""FastAPI app of ToT Lab. Run from the repository root: python -m tot_game24.web"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from tot_game24.api.openai_adapter import MissingApiKey
from tot_game24.config import ConfigError, load_api_config
from tot_game24.web import data
from tot_game24.web.jobs import Busy, JobManager, make_method, model_files

STATIC = Path(__file__).parent / "static"


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    method: Literal["io", "cot", "tot_bfs"]
    puzzle_ids: list[str] = Field(min_length=1, max_length=10)
    repetitions: int = Field(1, ge=1, le=5, strict=True)
    model: str | None = None  # None = api.yaml
    breadth: int = Field(5, ge=1, le=10, strict=True)
    n_evaluate: int = Field(3, ge=1, le=10, strict=True)


class Launch(Params):
    experiment_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,60}$")
    confirm: Literal[True]  # the dashboard's --confirm: this sends PAID requests


def create_app(config_dir: str | Path = "configs", out_dir: str | Path | None = None,
               sdk_client: Any = None) -> FastAPI:
    if sdk_client is not None and out_dir is None:
        raise ConfigError("a fake SDK needs its own out_dir")
    paths = data.Paths(Path(config_dir), None if out_dir is None else Path(out_dir))
    jobs = JobManager(paths, sdk_client)

    @asynccontextmanager
    async def lifespan(_app):
        yield
        jobs.shutdown()

    app = FastAPI(title="ToT Lab", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.jobs = jobs

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # Launching spends money and there is no login: refuse cross-site requests.
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "cross-origin request refused"}, 403)
            if request.headers.get("content-type", "").split(";")[0] != "application/json":
                return JSONResponse({"detail": "Content-Type must be application/json"}, 415)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        response.headers["Cache-Control"] = "no-store"
        return response

    # Also stops DNS rebinding: only local host names are answered.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(ConfigError)
    async def bad_config(_request, e):
        return JSONResponse({"detail": str(e)}, 400)

    @app.exception_handler(MissingApiKey)
    async def no_key(_request, e):
        return JSONResponse({"detail": str(e)}, 400)

    def experiment(experiment_id: str) -> dict:
        records = data.ledger_records(paths)
        if experiment_id not in data.experiment_ids(paths, records):
            raise HTTPException(404, "unknown experiment")
        return data.load_experiment(paths, experiment_id, jobs.live_ids(), records)

    @app.get("/api/options")
    def options():
        api = load_api_config(paths.config_dir / "api.yaml")
        dataset, pilot = data.pilot_selection(paths)
        manifest = json.loads(dataset.manifest_path.read_text(encoding="utf-8"))
        bands = manifest["difficulty"]["band_of_puzzle"]
        numbers = {p.id: list(p.numbers) for p in data.load_puzzles(dataset.puzzles_path)}
        methods = []
        for name in data.METHODS:
            method = make_method(name)
            cfg = method.config(api)
            methods.append({"name": name, "prompt_version": method.prompt_version, "reasoning_effort": cfg.reasoning_effort,
                            "max_output_tokens": cfg.max_output_tokens})
        return {"methods": methods, "models": list(model_files(paths.config_dir)), "dataset": dataset.version,
                "puzzles": [{"id": i, "band": bands[i], "numbers": numbers[i]} for i in pilot.puzzle_ids]}

    @app.post("/api/estimate")
    def estimate(p: Params):
        return jobs.estimate(p.method, len(set(p.puzzle_ids)), p.repetitions, p.breadth, p.n_evaluate, p.model)

    @app.post("/api/experiments", status_code=202)
    def launch(p: Launch):
        try:
            return {"ids": jobs.start(p.experiment_id, p.method, p.puzzle_ids, p.repetitions,
                                      p.breadth, p.n_evaluate, p.model)}
        except Busy as e:
            raise HTTPException(409, str(e))

    @app.post("/api/job/stop", status_code=202)
    def stop():
        try:
            jobs.request_stop()
        except Busy as e:
            raise HTTPException(409, str(e))
        return {"stopping": True}

    @app.get("/api/job")
    def job():
        if not jobs.ids:
            return {"running": False, "ids": []}
        records = data.ledger_records(paths)
        live = jobs.live_ids()
        return {"running": jobs.running(), "stopping": jobs.stop.is_set(), "elapsed_s": jobs.elapsed(), "activity": {p: list(steps) for p, steps in list(jobs.activity.items())}, "ids": jobs.ids, "active": jobs.active, "current": jobs.current,
                "log": jobs.lines[-200:],
                "experiment": data.load_experiment(paths, jobs.active, live, records),
                "attempted": sorted({r.puzzle_id for _, r in records if r.experiment_id == jobs.active})}

    @app.get("/api/overview")
    def overview():
        return data.overview(paths, jobs.live_ids())

    @app.get("/api/experiments")
    def history():
        return data.list_experiments(paths, jobs.live_ids())

    @app.get("/api/experiments/{experiment_id}")
    def detail(experiment_id: str):
        return experiment(experiment_id)

    @app.get("/api/experiments/{experiment_id}/log")
    def log(experiment_id: str):
        experiment(experiment_id)
        path = paths.meta / f"{experiment_id}.log"
        return Response(path.read_text(encoding="utf-8") if path.exists() else
                        "no log: this experiment was not launched from the dashboard\n",
                        media_type="text/plain; charset=utf-8")

    @app.get("/api/experiments/{experiment_id}/export/{kind}")
    def export(experiment_id: str, kind: Literal["summary", "raw"]):
        e = experiment(experiment_id)
        if kind == "raw" and e["has_raw"]:
            body = (paths.raw / f"{experiment_id}.jsonl").read_bytes()
            name, media = f"{experiment_id}.jsonl", "application/x-ndjson"
        elif kind == "summary" and e["summary"]:
            body = (json.dumps(e["summary"], indent=2) + "\n").encode()
            name, media = f"{experiment_id}_summary.json", "application/json"
        else:
            raise HTTPException(404, f"no {kind} data for this experiment")
        return Response(body, media_type=media,
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")  # only this folder
    return app
