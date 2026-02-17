from pydantic import BaseModel, Field
from typing import Literal, Optional

class Transaction(BaseModel):
    amount: float = Field(..., ge=0)
    currency: Literal["USD"] = "USD"
    channel: Literal["card_present","ecom","recurring"]
    network: Literal["visa","mc","amex"]
    mcc: Literal["grocery","dining","gas","travel","online_retail","software","health","other"]

    tenure_months: int = Field(..., ge=0)
    prior_txn_30d: int = Field(..., ge=0)
    prior_declines_30d: int = Field(..., ge=0)
    chargeback_rate_180d: float = Field(..., ge=0, le=1)
    avg_ticket_90d: float = Field(..., ge=0)
    merchant_risk: float

    hour: int = Field(..., ge=0, le=23)
    dow: int = Field(..., ge=0, le=6)
    is_night: int = Field(..., ge=0, le=1)

class ScoreResponse(BaseModel):
    p_decline: float
    spend_next_30d_pred: float
    decision: Literal["auto_approve","enqueue_review","auto_decline"]
    reason: str
