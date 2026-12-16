from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
import pandas as pd
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

ROOT_DIR = Path(__file__).resolve().parent.parent


def _resolve_db_path() -> Path:
    preferred = ROOT_DIR / "data" / "dinealyze.db"
    try:
        preferred.parent.mkdir(parents=True, exist_ok=True)
        probe = preferred.parent / ".db_write_test"
        probe.touch(exist_ok=True)
        probe.unlink(missing_ok=True)
        if preferred.exists() and not os.access(preferred, os.W_OK):
            raise PermissionError("Database file is read-only")
        return preferred
    except OSError:
        return Path(tempfile.gettempdir()) / "dinealyze.db"


DB_PATH = _resolve_db_path()

engine = create_engine(
    f"sqlite:///{DB_PATH}",
    future=True,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class Review(Base):
    __tablename__ = "reviews"

    id = Column(Integer, primary_key=True, index=True)
    review_text = Column(Text, nullable=False)
    overall_sentiment = Column(String(20), nullable=False)
    source = Column(String(20), default="single")        # "single" or "csv"
    saved_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    aspects = relationship(
        "AspectPrediction",
        back_populates="review",
        cascade="all, delete-orphan",
    )


class AspectPrediction(Base):
    __tablename__ = "aspect_predictions"

    id = Column(Integer, primary_key=True, index=True)
    review_id = Column(Integer, ForeignKey("reviews.id"), nullable=False)
    term = Column(String(120), nullable=False)
    category = Column(String(40), nullable=False)
    polarity = Column(String(20), nullable=False)
    confidence = Column(Float, default=1.0)

    review = relationship("Review", back_populates="aspects")


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def save_analysis(result: dict, source: str = "single") -> int:
    """Save one analyzed review and its extracted aspects into SQLite."""
    with SessionLocal() as session:
        review = Review(
            review_text=result["text"],
            overall_sentiment=result["overall_sentiment"],
            source=source,
        )
        for asp in result.get("aspects", []):
            review.aspects.append(
                AspectPrediction(
                    term=asp["term"],
                    category=asp["category"],
                    polarity=asp["polarity"],
                    confidence=float(asp.get("confidence", 1.0)),
                )
            )
        session.add(review)
        session.commit()
        session.refresh(review)
        return review.id


def load_history_df() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (reviews_df, aspects_df) from SQLite for analytics & charts."""
    with SessionLocal() as session:
        reviews = session.query(Review).order_by(Review.saved_at.desc()).all()
        review_rows = [
            {
                "review_id": r.id,
                "review_text": r.review_text,
                "overall_sentiment": r.overall_sentiment,
                "source": r.source,
                "saved_at": r.saved_at,
            }
            for r in reviews
        ]

        aspect_rows = []
        for r in reviews:
            for a in r.aspects:
                aspect_rows.append(
                    {
                        "review_id": r.id,
                        "review_text": r.review_text,
                        "saved_at": r.saved_at,
                        "source": r.source,
                        "term": a.term,
                        "category": a.category,
                        "polarity": a.polarity,
                        "confidence": a.confidence,
                    }
                )

    return pd.DataFrame(review_rows), pd.DataFrame(aspect_rows)


def clear_history() -> None:
    with SessionLocal() as session:
        session.query(AspectPrediction).delete()
        session.query(Review).delete()
        session.commit()