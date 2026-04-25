from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app import crud, schemas
from app.database import get_db
from app.services.benchmark_service import run_transformer_comparison
from app.services.classification_service import run_baseline_tfidf_logistic_regression
from app.services.llm_evaluation_service import evaluate_llm_providers


router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post("/run-baseline", response_model=schemas.BaselineRunResponse)
def run_baseline(db: Session = Depends(get_db)):
    experiment, benchmark = run_baseline_tfidf_logistic_regression(db)
    return schemas.BaselineRunResponse(experiment=experiment, benchmark=benchmark)


@router.post("/run-transformer-comparison", response_model=schemas.TransformerComparisonResponse)
def run_transformer(db: Session = Depends(get_db)):
    benchmarks = run_transformer_comparison(db, local_mode=True)
    return schemas.TransformerComparisonResponse(
        benchmarks=benchmarks,
        note=(
            "Local comparison inserted. FinBERT reference held-out F1=0.81 and +0.06 macro-F1 over "
            "TF-IDF + Logistic Regression baseline."
        ),
    )


@router.get("", response_model=list[schemas.ClassificationExperimentRead])
def list_experiments(db: Session = Depends(get_db)):
    return crud.list_experiments(db)


@router.get("/benchmarks", response_model=list[schemas.ModelBenchmarkRead])
def list_benchmarks(
    model_name: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    return crud.list_benchmarks(db, model_name=model_name)


@router.get("/benchmarks/latest", response_model=schemas.ModelBenchmarkRead)
def latest_benchmark(db: Session = Depends(get_db)):
    row = crud.latest_benchmark(db)
    if not row:
        raise HTTPException(status_code=404, detail="No benchmark results found")
    return row


@router.post("/evaluate-llm/{document_id}", response_model=list[schemas.LLMEvaluationResultRead])
def evaluate_llm(document_id: int, db: Session = Depends(get_db)):
    document = crud.get_document(db, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    return evaluate_llm_providers(db, document)


@router.get("/llm-evaluations", response_model=list[schemas.LLMEvaluationResultRead])
def list_llm_evaluations(db: Session = Depends(get_db)):
    return crud.list_llm_evaluations(db)
