from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.logging_setup import get_logger
from app.pipeline import dataset_store
from app.models import DatasetCreate

log = get_logger("api.datasets")

router = APIRouter()


@router.post("/api/datasets")
async def create_dataset(payload: DatasetCreate) -> dict:
    try:
        dataset_store.create_dataset(payload)
    except dataset_store.DatasetExistsError:
        log.warning("dataset create conflict name=%r", payload.name)
        raise HTTPException(status_code=409, detail=f"dataset {payload.name!r} already exists")
    return {"name": payload.name, "created": True}


@router.get("/api/datasets")
async def list_datasets() -> dict:
    datasets = await __import__("asyncio").to_thread(dataset_store.list_datasets)
    log.debug("listed %d datasets", len(datasets))
    return {"datasets": datasets}


@router.get("/api/datasets/{name}/records")
async def get_records(
    name: str,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict:
    import asyncio

    if not dataset_store.dataset_exists(name):
        log.warning("records requested for unknown dataset=%r", name)
        raise HTTPException(status_code=404, detail=f"dataset {name!r} not found")
    count, records = await asyncio.to_thread(dataset_store.get_records, name, limit, offset)
    log.debug("dataset records name=%r count=%d returned=%d", name, count, len(records))
    return {"name": name, "count": count, "records": records}
