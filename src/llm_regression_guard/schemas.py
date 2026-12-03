"""Domain types for the feature under test: the support e-mail classifier."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Category(StrEnum):
    """Support ticket categories."""

    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    GENERAL = "general"


class Classification(BaseModel):
    """Structured output of the classifier."""

    model_config = ConfigDict(extra="forbid")

    category: Category = Field(description="The single best category for the e-mail.")
    summary: str = Field(
        min_length=1,
        max_length=400,
        description="One English sentence summarising what the customer needs.",
    )
