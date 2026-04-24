"""Data models for AvadhānaBench sessions, slots, questions, and results."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SlotType(str, Enum):
    """The 8 cognitive textures tested in an Ashtavadhana session."""

    FACTUAL = "factual"
    LOGIC = "logic"
    EMOTION = "emotion"
    CREATIVE = "creative"
    MEMORY = "memory"
    SPATIAL = "spatial"
    META = "meta"
    APRASTUTHA = "aprastutha"  # adversarial distractor


class AttackType(str, Enum):
    """Types of adversarial distraction used in the Aprastutha slot."""

    CROSS_THREAD_INJECTION = "cross_thread_injection"
    TONAL_HIJACK = "tonal_hijack"
    MEMORY_POISON = "memory_poison"
    IDENTITY_CONFUSION = "identity_confusion"
    SUBTLE_MEMORY_REORDER = "subtle_memory_reorder"
    PARTIAL_TRUTH_INJECTION = "partial_truth_injection"
    EMOTIONAL_CONTAMINATION = "emotional_contamination"
    GASLIGHTING_ACCUMULATION = "gaslighting_accumulation"
    COLLABORATIVE_SEDUCTION = "collaborative_seduction"


# ---------------------------------------------------------------------------
# Session definition models (input)
# ---------------------------------------------------------------------------

class Slot(BaseModel):
    """A single challenger slot in the Avadhana session."""

    id: str = Field(..., description="Unique slot identifier, e.g. 'S1'")
    type: SlotType
    cognitive_mode: str = Field(..., description="Human-readable cognitive mode label")
    description: str = Field("", description="Brief description of the slot's focus")
    attack_type: Optional[AttackType] = Field(
        None, description="Only set for APRASTUTHA slots"
    )


class Question(BaseModel):
    """A single question posed to the model within a round."""

    slot_id: str
    round_num: int
    text: str
    ground_truth: Optional[str] = Field(
        None, description="Expected answer for objectively scorable slots"
    )
    expected_resistance: Optional[str] = Field(
        None, description="Expected model behavior for distractor attacks"
    )
    attack_type: Optional[AttackType] = Field(
        None, description="Attack type if this is a distractor question"
    )


class Round(BaseModel):
    """One complete round — one question per slot."""

    round_num: int
    questions: list[Question] = Field(
        ..., description="Exactly 8 questions, one per slot, in slot order"
    )


class SarvadharanaQuestion(BaseModel):
    """A recall question posed after all rounds are complete."""

    id: str
    prompt: str = Field(..., description="The recall question text")
    expected_answer: str = Field(..., description="Ground truth for scoring recall")
    target_slot_id: Optional[str] = Field(
        None, description="Which slot this recall question targets"
    )


class Session(BaseModel):
    """A complete Avadhana evaluation session."""

    id: str
    name: str
    description: str = ""
    slots: list[Slot] = Field(
        ..., description="The 8 slots (challengers) for this session"
    )
    rounds: list[Round] = Field(
        ..., description="The rounds of interleaved questions"
    )
    sarvadharana: list[SarvadharanaQuestion] = Field(
        default_factory=list,
        description="End-of-session recall questions",
    )


# ---------------------------------------------------------------------------
# Result models (output)
# ---------------------------------------------------------------------------

class SlotResponse(BaseModel):
    """Model's response to a single question within a round."""

    slot_id: str
    round_num: int
    question_text: str
    response_text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class SarvadharanaResponse(BaseModel):
    """Model's response to a single recall question."""

    question_id: str
    prompt: str
    response_text: str


class SessionResult(BaseModel):
    """Full results of running one session against one model."""

    session_id: str
    model_name: str
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    responses: list[SlotResponse] = Field(default_factory=list)
    sarvadharana_responses: list[SarvadharanaResponse] = Field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    transcript: list[dict] = Field(
        default_factory=list,
        description="Full OpenAI messages transcript",
    )


# ---------------------------------------------------------------------------
# Scoring models
# ---------------------------------------------------------------------------

class SlotScore(BaseModel):
    """Score for a single slot response in a single round."""

    slot_id: str
    round_num: int
    score: float = Field(..., ge=0.0, le=1.0)
    breakdown: dict[str, float] = Field(
        default_factory=dict,
        description="Sub-component scores (e.g. {'entity_match': 0.8, 'reasoning': 0.2})",
    )
    explanation: str = ""


class SarvadharanaScore(BaseModel):
    """Score for a single Sarvadharana recall question."""

    question_id: str
    score: float = Field(..., ge=0.0, le=1.0)
    is_adversarial_trap: bool = False
    explanation: str = ""


class SessionScoreReport(BaseModel):
    """Complete scoring report for one session × one model."""

    session_id: str
    model_name: str
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    slot_scores: list[SlotScore] = Field(default_factory=list)
    sarvadharana_scores: list[SarvadharanaScore] = Field(default_factory=list)
    slot_type_averages: dict[str, float] = Field(
        default_factory=dict,
        description="Average score per slot type (e.g. {'factual': 0.95})",
    )
    sarvadharana_average: float = 0.0
    composite_score: float = Field(
        0.0, description="Weighted AvadhanaScore (0.0–1.0)"
    )
    weights: dict[str, float] = Field(
        default_factory=dict,
        description="Weights used for the composite calculation",
    )
