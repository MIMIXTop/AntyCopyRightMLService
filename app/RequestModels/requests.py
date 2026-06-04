from pydantic import BaseModel, Field


class Fragment(BaseModel):
    title: str
    text: str


class DocumentRequest(BaseModel):
    id: str
    text: list[Fragment]

class FragmentRequest(BaseModel):
    id: str
    first_text: str
    second_text: str


class AnalysisOptions(BaseModel):
    min_document_similarity: float = 0.0
    min_fragment_similarity: float = 0.55
    top_document_pairs: int | None = None
    top_fragments_per_pair: int | None = 10
    include_segment_embeddings: bool = False
    include_document_embeddings: bool = False
    strict_titles: bool = False
    titles: list[str] | None = None
    document_limit: int | None = 7


class AnalysisRequest(BaseModel):
    documents: list[DocumentRequest]
    options: AnalysisOptions = Field(default_factory=AnalysisOptions)


class FragmentAnalysisResponse(BaseModel):
    document_1_id: str
    document_2_id: str
    fragment_name: str
