from __future__ import annotations

from dataclasses import dataclass

import uvicorn
from fastapi import FastAPI, HTTPException

from RequestModels.requests import AnalysisRequest, DocumentRequest, FragmentRequest
from TextAnalysis.text_operations import analyze_documents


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


@app.post("/analysis")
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


@app.post("/fragments_analysis")
async def fragments_analysis(request: FragmentRequest):

    ...

if __name__ == "__main__":
    uvicorn.run("main:app" , reload=True)
