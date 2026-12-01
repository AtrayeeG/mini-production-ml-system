"""
schemas.py

The rules for the input and output rows of the batch scoring script.
They are written with Pydantic. Pydantic checks every value in a row and
gives a clear error message when something is wrong, for example a missing
value, a negative number, or text where a number should be.
"""

import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class SalesInputRow(BaseModel):
    """One input row: one store, one product family, one future day."""

    id: int = Field(ge=0)
    date: datetime.date
    store_nbr: int = Field(ge=1)
    family: str = Field(min_length=1)
    # The highest value in the training data is 741.
    # A value above 5,000 is treated as a data error.
    onpromotion: int = Field(ge=0, le=5000)


class PredictionRow(BaseModel):
    """One output row written by the batch scoring script."""

    id: int
    date: datetime.date
    store_nbr: int
    family: str
    predicted_sales: float = Field(ge=0)
    # Empty when the baseline fallback is used, because it has no interval
    lower_80: Optional[float] = Field(default=None, ge=0)
    upper_80: Optional[float] = Field(default=None, ge=0)
    # "model": normal LightGBM forecast
    # "model_no_history": LightGBM forecast for a store or family with no sales history
    # "baseline_fallback": the model could not be used, so the baseline rule was used
    method: Literal["model", "model_no_history", "baseline_fallback"]
