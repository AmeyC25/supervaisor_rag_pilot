
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
from enum import Enum

class FilterOp(str, Enum):
    EQ = "eq"
    GT = "gt"
    LT = "lt"
    GTE = "gte"
    LTE = "lte"
    IN = "in"

class FilterCondition(BaseModel):
    field: str
    op: FilterOp
    value: Any

class FilterState(BaseModel):
    conditions: Dict[str, FilterCondition] = Field(default_factory=dict)
    
    def update(self, new_conditions: List[FilterCondition]):
        """Update existing filters or add new ones"""
        for condition in new_conditions:
            self.conditions[condition.field] = condition

class SearchRequest(BaseModel):
    query: str
    conversation_id: str
    top_k: int = 10

class SearchResult(BaseModel):
    id: str
    content: str
    score: float
    metadata: Dict[str, Any]

class FilterUpdateResponse(BaseModel):
    filters: FilterState
    tokens_used: int
    latency_ms: float