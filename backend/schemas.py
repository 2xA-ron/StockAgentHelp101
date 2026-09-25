"""
Pydantic schemas for the FastAPI backend.
"""

from typing import Dict, Any, Optional
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)


class AnalyzeResponse(BaseModel):
    symbol: str
    company_name: Optional[str] = None
    score: Optional[float] = None
    score_basis: Optional[Dict[str, Any]] = None
    data_as_of: Optional[str] = None
    error: Optional[str] = None
    recommendation: str
    suggested_position_size_usd: Optional[float] = None
    expected_return_prediction: Optional[float] = None
    ml_status: Optional[str] = None
    ml: Optional[Dict[str, Any]] = None
    financial_data: Dict[str, Any]
    linux_lens: Optional[bool] = None
    linux_data: Dict[str, Any] = {}
    sentiment: Optional[Dict[str, Any]] = None
    data_source_status: Optional[Dict[str, Any]] = None
    opportunity: Optional[Dict[str, Any]] = None
    innovation: Optional[Dict[str, Any]] = None
    volume_outlook: Optional[Dict[str, Any]] = None


class ManualHolding(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)
    quantity: float = Field(..., ge=0)
    price: Optional[float] = Field(None, ge=0, description="Per-share price; looked up if omitted")
    average_buy_price: Optional[float] = Field(None, ge=0, description="Your cost per share (enables gain/loss and stop-loss checks)")


class ManualPortfolio(BaseModel):
    cash: float = Field(..., ge=0)
    holdings: list[ManualHolding] = []


class DecisionCreate(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)
    action: str = Field(..., description="BUY, HOLD, SKIP, or TRIM")
    amount_usd: Optional[float] = Field(None, ge=0)
    note: Optional[str] = Field(None, max_length=2000)
    score: Optional[float] = None
    price: Optional[float] = Field(None, ge=0, description="Price at the time; looked up if omitted")


class WatchlistAdd(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)
    note: Optional[str] = Field(None, max_length=500)


class AlertRuleCreate(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)
    kind: str = Field(..., description="price_below, price_above, or volume_x")
    threshold: float = Field(..., gt=0)


class SnoozeRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)
    days: float = Field(7, gt=0, le=90)


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=40)
