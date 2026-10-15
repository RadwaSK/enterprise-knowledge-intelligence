"""FastAPI application: demo identity list, chat, ACL-checked citation preview, health/readiness.

Security model (prototype): the caller names a demo identity in the `X-Demo-User` header. That
is a testing affordance, NOT authentication - anything that can reach this port can claim any
identity. What the server does enforce: groups come only from the identity file (never from the
request), every data access goes through the SQL authorization predicate, unknown identities are
denied, and error bodies never reveal whether restricted content exists. Run it bound to
loopback only.
"""

import logging
import re
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import Engine, text
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.access.identity import AccessScope, IdentityDirectory, UnknownIdentityError
from app.access.policy import AccessQuery
from app.answering.factory import build_pipeline
from app.answering.pipeline import AnswerPipeline
from app.api.context import earlier_question
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    CitationPreview,
    IdentitiesOut,
    IdentityOut,
    ReadyOut,
)
from app.config import Settings, get_settings
from app.datapack import load_identities
from app.db import make_engine
from app.embeddings.base import EmbeddingError
from app.embeddings.sbert import resolve_model_id
from app.generation.llamacpp import model_path
from app.observability.safe_logging import configure_logging, request_id_var, user_ref
from app.retrieval.queries import chunk_by_key

logger = logging.getLogger("app.api")

DEMO_NOTICE = (
    "Demo identity selector - NOT authentication. These are predefined identities used to show "
    "permission-aware behaviour; anyone who can reach this server can pick any of them."
)
_CITATION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}@[A-Za-z0-9._\-]{1,32}#\d{1,5}$")
MAX_WAITING = 2  # requests allowed to queue behind the single in-flight generation


class AnswerGate:
    """One answer at a time (a single CPU model), a short queue, then a clear 'busy'."""

    def __init__(self, max_waiting: int) -> None:
        self._run = threading.Lock()
        self._meta = threading.Lock()
        self._waiting = 0
        self._max_waiting = max_waiting

    def enter(self) -> bool:
        with self._meta:
            if self._waiting >= self._max_waiting + 1:
                return False
            self._waiting += 1
        self._run.acquire()
        return True

    def leave(self) -> None:
        self._run.release()
        with self._meta:
            self._waiting -= 1


class AppState:
    def __init__(
        self,
        settings: Settings,
        engine: Engine | None,
        pipeline: AnswerPipeline | None,
    ) -> None:
        self.settings = settings
        self._engine = engine
        self._pipeline = pipeline
        self._lock = threading.Lock()
        self.directory = IdentityDirectory.from_data_dir(settings.data_dir)
        self.identities = load_identities(settings.data_dir).users
        self.gate = AnswerGate(MAX_WAITING)

    @property
    def engine(self) -> Engine:
        with self._lock:
            if self._engine is None:
                self._engine = make_engine(self.settings.sqlalchemy_url())
            return self._engine

    @property
    def pipeline(self) -> AnswerPipeline:
        with self._lock:
            if self._pipeline is None:
                engine = self._engine or make_engine(self.settings.sqlalchemy_url())
                self._engine = engine
                self._pipeline = build_pipeline(self.settings, engine)
            return self._pipeline


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    pipeline: AnswerPipeline | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    state = AppState(settings, engine, pipeline)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Any:
        yield
        if state._engine is not None:  # noqa: SLF001 - owned by this app
            state._engine.dispose()  # noqa: SLF001

    app = FastAPI(
        title="Enterprise Knowledge Intelligence (assessment prototype)", lifespan=lifespan
    )
    app.state.ekip = state

    # -- cross-cutting: request ids, timing, safe headers, safe errors ------------------------

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = uuid.uuid4().hex[:16]  # never taken from the client (log-injection safe)
        token = request_id_var.set(rid)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error(
                "unhandled", extra={"event": "http.unhandled", "error_code": type(exc).__name__}
            )
            response = JSONResponse({"error": "internal_error", "request_id": rid}, status_code=500)
        route = request.scope.get("route")
        logger.info(
            "request",
            extra={
                "event": "http.request",
                "method": request.method,
                "route": getattr(route, "path", "unmatched"),
                "http_status": response.status_code,
                "duration_ms": int((time.perf_counter() - started) * 1000),
            },
        )
        response.headers["X-Request-ID"] = rid
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        request_id_var.reset(token)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the offending input back; never do that.
        return JSONResponse(
            {"error": "invalid_request", "request_id": request_id_var.get()}, status_code=422
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = exc.detail if isinstance(exc.detail, str) else "error"
        return JSONResponse(
            {"error": code, "request_id": request_id_var.get()}, status_code=exc.status_code
        )

    # -- identity dependency --------------------------------------------------------------------

    def current_scope(
        x_demo_user: Annotated[str | None, Header()] = None,
    ) -> AccessScope:
        try:
            return state.directory.resolve(x_demo_user)
        except UnknownIdentityError:
            raise HTTPException(status_code=403, detail="unknown_identity") from None

    Caller = Annotated[AccessScope, Depends(current_scope)]

    # -- routes -------------------------------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/ready", response_model=ReadyOut)
    def ready() -> ReadyOut:
        database = False
        try:
            with state.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            database = True
        except Exception:  # any failure means "not ready"; details are not exposed
            logger.warning("db not ready", extra={"event": "ready.database_down"})
        try:
            resolve_model_id(settings)
            embedding = True
        except EmbeddingError:
            embedding = False
        generation = model_path(settings).exists()
        return ReadyOut(
            database=database,
            embedding_model=embedding,
            generation_model=generation,
            ready=database and embedding and generation,
        )

    @app.get("/api/identities", response_model=IdentitiesOut)
    def identities() -> IdentitiesOut:
        return IdentitiesOut(
            notice=DEMO_NOTICE,
            identities=[
                IdentityOut(
                    user_id=i.user_id,
                    display_name=i.display_name,
                    department=i.department,
                    roles=list(i.roles),
                )
                for i in state.identities
            ],
        )

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, caller: Caller) -> ChatResponse:
        if not state.gate.enter():
            logger.info("busy", extra={"event": "chat.busy", "user_ref": user_ref(caller.user_id)})
            raise HTTPException(status_code=429, detail="busy")
        try:
            result = state.pipeline.answer(
                caller.user_id,
                body.message,
                retrieval_hint=earlier_question(body.message, body.history),
            )
        finally:
            state.gate.leave()
        return ChatResponse(request_id=request_id_var.get() or "", result=result)

    @app.get("/api/citations/{citation_id}", response_model=CitationPreview)
    def citation(citation_id: str, caller: Caller) -> CitationPreview:
        """Authorized excerpt preview. Unknown and not-permitted citations look identical."""
        if not _CITATION_RE.match(citation_id):
            raise HTTPException(status_code=404, detail="not_found")
        access = AccessQuery(caller, "historical", date.today())
        with state.engine.connect() as conn:
            chunk = chunk_by_key(conn, access, citation_id)
            conn.rollback()
        if chunk is None:
            raise HTTPException(status_code=404, detail="not_found")
        return CitationPreview(
            citation_id=chunk.chunk_key,
            document_id=chunk.document_id,
            version=chunk.version,
            title=chunk.title,
            section=chunk.section_label,
            source_status=chunk.source_status,
            lifecycle_state=chunk.lifecycle_state,
            effective_date=chunk.effective_date.isoformat(),
            classification=chunk.classification,
            text=chunk.content,
            note=(
                "Excerpt of the normalized text you are permitted to read. The original file "
                "is not served by this prototype."
            ),
        )

    return app


def app_factory() -> FastAPI:
    """uvicorn entry point: `uvicorn app.api.main:app_factory --factory --host 127.0.0.1`."""
    return create_app()
