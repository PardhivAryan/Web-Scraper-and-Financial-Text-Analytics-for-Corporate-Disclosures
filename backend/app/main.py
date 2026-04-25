from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import Base, SessionLocal, engine
from app.routers import analytics, companies, documents, experiments, jobs
from app.utils.sample_data import seed_initial_data


app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event() -> None:
    Base.metadata.create_all(bind=engine)
    if settings.auto_seed:
        db = SessionLocal()
        try:
            seed_initial_data(db)
        finally:
            db.close()


@app.get("/")
def healthcheck():
    return {
        "message": "Financial Text Analytics API is running",
        "docs": "/docs",
    }


app.include_router(companies.router)
app.include_router(documents.router)
app.include_router(analytics.router)
app.include_router(experiments.router)
app.include_router(jobs.router)
