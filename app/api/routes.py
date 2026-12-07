from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.api.schemas import AskRequest, AskResponse, DocumentOut, ErrorOut
from app.config import Settings, get_settings
from app.ingestion.loaders import EmptyDocumentError, UnsupportedFileError
from app.llm.base import LLMError
from app.services.documents import DocumentService

router = APIRouter()


def get_service(request: Request) -> DocumentService:
    return request.app.state.service


ServiceDep = Annotated[DocumentService, Depends(get_service)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.get("/health", tags=["infra"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post(
    "/documents",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentOut,
    responses={413: {"model": ErrorOut}, 422: {"model": ErrorOut}},
    tags=["documentos"],
    summary="Envia e indexa um documento (PDF, TXT ou MD)",
)
async def upload_document(
    service: ServiceDep, settings: SettingsDep, file: Annotated[UploadFile, File()]
) -> DocumentOut:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"Arquivo maior que o limite de {settings.max_upload_mb} MB.",
        )
    try:
        # Extração de texto e embeddings usam CPU: rodam fora do event loop.
        document = await run_in_threadpool(
            service.ingest,
            file.filename or "documento",
            file.content_type or "application/octet-stream",
            data,
        )
    except (UnsupportedFileError, EmptyDocumentError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return DocumentOut.from_domain(document)


@router.get("/documents", response_model=list[DocumentOut], tags=["documentos"])
def list_documents(service: ServiceDep) -> list[DocumentOut]:
    return [DocumentOut.from_domain(d) for d in service.list_documents()]


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorOut}},
    tags=["documentos"],
)
def delete_document(document_id: UUID, service: ServiceDep) -> None:
    if not service.delete_document(document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Documento não encontrado.")


@router.post(
    "/ask",
    response_model=AskResponse,
    responses={502: {"model": ErrorOut}},
    tags=["perguntas"],
    summary="Responde uma pergunta usando os documentos indexados, com citações",
)
def ask(body: AskRequest, service: ServiceDep) -> AskResponse:
    try:
        answer = service.ask(body.question, body.top_k)
    except LLMError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    return AskResponse.from_domain(answer)
