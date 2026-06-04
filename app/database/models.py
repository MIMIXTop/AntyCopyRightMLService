import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column

from app.database.database import Base


class DocumentFragmentModel(Base):
    __tablename__ = "document_sections"
    
    id: Mapped[uuid.UUID] = mapped_column(sa.UUID, primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(sa.UUID, primary_key=True)
    title: Mapped[str] = mapped_column(sa.TEXT)
    content: Mapped[str] = mapped_column(sa.TEXT)

class DocumentModel(Base):
    __tablename__ = "documents"
    
    id: Mapped[uuid.UUID] = mapped_column(sa.UUID, primary_key=True, default=uuid.uuid4)
    external_id: Mapped[str] = mapped_column(sa.TEXT)
    title: Mapped[str] = mapped_column(sa.TEXT)
