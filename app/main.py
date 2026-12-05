from __future__ import annotations

from dataclasses import dataclass
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from sqlalchemy import select

from app.RequestModels.requests import AnalysisRequest, DocumentRequest, FragmentRequest
from app.TextAnalysis.text_operations import analyze_documents, analyze_documents_fast
from app.TextAnalysis.colored_text import colored_highlight
from app.database.database import SessionDep
from app.database.models import DocumentFragmentModel


app = FastAPI(title="AntiCopyRightMLService")


@dataclass(frozen=True)
class ParsedAnalysisRequest:
    documents: list[DocumentRequest]
    strict_titles: bool
    titles: list[str] | None


def parse_analysis_request(
    request: AnalysisRequest | list[DocumentRequest],
) -> ParsedAnalysisRequest:
    if isinstance(request, list):
        return ParsedAnalysisRequest(
            documents=request,
            strict_titles=False,
            titles=None
        )

    return ParsedAnalysisRequest(
        documents=request.documents,
        strict_titles=request.options.strict_titles,
        titles=request.options.titles,
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


#@app.post("/analysis")
async def analysis(request: AnalysisRequest | list[DocumentRequest]) -> dict[str, object]:
    parsed_request = parse_analysis_request(request)
    documents = parsed_request.documents

    if not documents:
        raise HTTPException(status_code=400, detail="Список документов пуст.")

    try:
        return analyze_documents(
            documents=documents,
            strict_titles=parsed_request.strict_titles,
            titles=parsed_request.titles,
            document_limit=len(documents),
        )
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

@app.post("/analysis")
async def analyze_documents_cpp_endpoint(request: AnalysisRequest):
    json_string = analyze_documents_fast(
        documents=request.documents,
        strict_titles=request.options.strict_titles,
        titles=request.options.titles,
        document_limit=len(request.documents),
        jobs=8
    )

    return Response(content=json_string, media_type="application/json")


@app.get("/fragments_analysis")
async def fragments_analysis(request: FragmentRequest, session: SessionDep):
    res1 = await session.execute(
        select(DocumentFragmentModel).where(
            DocumentFragmentModel.document_id == request.first_document_id,
            DocumentFragmentModel.id == request.first_fragment_id,
        )
    )
    first: DocumentFragmentModel | None = res1.scalars().first()

    res2 = await session.execute(
        select(DocumentFragmentModel).where(
            DocumentFragmentModel.document_id == request.second_document_id,
            DocumentFragmentModel.id == request.second_fragment_id,
        )
    )
    second: DocumentFragmentModel | None = res2.scalars().first()

    if not first or not second:
        raise HTTPException(status_code=404, detail="Fragment not found")

    return colored_highlight(first.content, second.content)

if __name__ == "__main__":
    uvicorn.run("app.main:app", reload=False)
