from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ai.constraint_contract import ConstraintContract

from ai.conversation_contracts import ConversationResponse, FailureReason

from ai.multidimensional_request import (
    MultidimensionalRequest, NormalizedMultidimensional, SemanticCapabilityDecision,
)


class AnalysisIntent(str, Enum):
    COUNTY_PROFILE = "county_profile"
    COUNTY_CAUSE_SNAPSHOT = "county_cause_snapshot"
    TREND_COMPARISON = "trend_comparison"
    DEMOGRAPHIC_DISPARITY = "demographic_disparity"
    RURALITY_COMPARISON = "rurality_comparison"
    COUNTY_RANKING = "county_ranking"
    LONG_TERM_CHANGE = "long_term_change"
    UNKNOWN = "unknown"


class DemographicDimension(str, Enum):
    RACE_ETHNICITY = "Race / ethnicity"
    SEX = "Sex"
    AGE_GROUP = "Age group"


@dataclass(frozen=True)
class ResearchQuestion:
    raw_text: str


@dataclass
class ClassifiedQuestion:
    question: ResearchQuestion
    intent: AnalysisIntent
    confidence: float
    extracted_entities: dict[str, Any] = field(
        default_factory=dict
    )
    explanation: str = ""
    constraint_contract: ConstraintContract | None = None


@dataclass
class SemanticAnalysisRequest:
    """
    Structured interpretation of a user's natural-language
    research question.

    This object describes what the user appears to be asking.
    It does not contain analytical results and cannot execute
    database operations.
    """

    question: ResearchQuestion
    intent: AnalysisIntent
    confidence: float

    county_name: str | None = None
    cause_name: str | None = None

    year: int | None = None
    start_year: int | None = None
    end_year: int | None = None

    demographic_dimension: str | None = None
    demographic_groups: list[str] = field(
        default_factory=list
    )

    direction: str | None = None
    geographic_scope: str | None = None
    evidence_domain: str | None = None

    needs_clarification: bool = False
    clarification_question: str | None = None

    explanation: str = ""
    multidimensional: MultidimensionalRequest | None = None
    constraint_changes: tuple[str, ...] = ()
    original_question: str | None = None
    requested_attribution: str | None = None
    requested_temporal_role: str | None = None


class RequestPolicyDecision(str, Enum):
    """
    Deterministic disposition of a parsed semantic request.
    """

    EXECUTE = "execute"
    CLARIFY = "clarify"
    REJECT = "reject"
    PLANNED = "planned"


@dataclass
class RequestPolicyResult:
    """
    Result of applying deterministic execution policy to a
    SemanticAnalysisRequest.

    The policy layer does not perform analytics. It determines
    whether the parsed request may proceed, requires clarification,
    or must be rejected because the requested capability is outside
    the supported analytical system.
    """

    request: SemanticAnalysisRequest
    decision: RequestPolicyDecision
    reason: str

    clarification_question: str | None = None

    assumptions: list[str] = field(
        default_factory=list
    )

    normalized_multidimensional: NormalizedMultidimensional | None = None
    failure_reason: FailureReason | None = None


@dataclass
class AnalysisStep:
    step_number: int
    operation: str
    function_name: str
    parameters: dict[str, Any]
    purpose: str


@dataclass
class AnalysisPlan:
    question: ResearchQuestion
    intent: AnalysisIntent
    steps: list[AnalysisStep]
    assumptions: list[str] = field(default_factory=list)
    unresolved_items: list[str] = field(default_factory=list)
    resolved_context: dict[str, Any] = field(default_factory=dict)
    constraint_contract: ConstraintContract | None = None


@dataclass(frozen=True)
class WithheldComponent:
    reason: str
    rows: int
    digest: str
    identity: tuple[tuple[str, str], ...]


@dataclass
class EvidenceItem:
    evidence_type: str
    title: str
    data: Any
    source_function: str
    parameters: dict[str, Any]
    interpretation_note: str = ""
    withheld: WithheldComponent | None = None


@dataclass
class EvidenceBundle:
    question: ResearchQuestion
    intent: AnalysisIntent
    items: list[EvidenceItem]
    warnings: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    receipt: Any = None
    receipt_required: bool = False


@dataclass
class ResearchReport:
    title: str
    question: str
    executive_summary: str
    methods: str
    findings: list[str]
    limitations: list[str]
    evidence: EvidenceBundle

@dataclass(frozen=True)
class EvidenceClaim:
    """
    A deterministic analytical claim derived from validated evidence.

    EvidenceClaim objects are the trusted factual units that may be
    supplied to downstream narrative interpretation.
    """

    claim_id: str
    text: str
    source_function: str
    value: Any = None
    units: str = ""
    metadata: dict[str, Any] = field(
        default_factory=dict
    )


class EntailmentLabel(str, Enum):
    ENTAILED = "ENTAILED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"


@dataclass(frozen=True)
class EntailmentJudgment:
    """
    Semantic judgment of whether generated language follows from
    its cited deterministic evidence.
    """

    label: EntailmentLabel
    rationale: str


@dataclass
class InterpretationInput:
    """
    Evidence-grounded input contract for narrative interpretation.

    The interpretation layer must operate only on these validated
    claims and must not independently execute analytics.
    """

    question: ResearchQuestion
    intent: AnalysisIntent
    claims: list[EvidenceClaim]
    context: dict[str, Any] = field(
        default_factory=dict
    )
    warnings: list[str] = field(
        default_factory=list
    )
    limitations: list[str] = field(
        default_factory=list
    )


@dataclass(frozen=True)
class InterpretationStatement:
    """
    One narrative statement with explicit supporting evidence claims.
    """

    text: str
    supporting_claim_ids: list[str]


@dataclass(frozen=True)
class GroundedAnswer:
    """
    Direct answer with explicit supporting evidence claims.
    """

    text: str
    supporting_claim_ids: list[str]


@dataclass
class InterpretationResult:
    """
    Structured narrative interpretation of validated evidence.
    """

    direct_answer: GroundedAnswer
    interpretation: list[InterpretationStatement]
    limitations: list[str]
    follow_up_questions: list[str]
    warnings: list[str] = field(
        default_factory=list
    )


@dataclass
class ResearchAssistantOutcome:
    """
    Complete result of the validated research-assistant orchestration.

    This object preserves the intermediate deterministic artifacts required
    by user interfaces, regression tests, exports, and audit inspection.

    Exactly one of the following high-level states is expected:

    - "answer":
        The request was executed successfully and validated analytical
        evidence was produced.

    - "clarify":
        The request is potentially supported but requires additional
        information before safe deterministic execution.

    - "reject":
        The requested analytical operation is outside the currently
        supported validated analytical engine.
    """

    status: str

    semantic_request: SemanticAnalysisRequest

    policy_result: RequestPolicyResult

    classified_question: ClassifiedQuestion | None = None

    resolved_plan: AnalysisPlan | None = None

    evidence_bundle: EvidenceBundle | None = None

    interpretation_input: InterpretationInput | None = None

    interpretation_result: InterpretationResult | None = None

    clarification_question: str | None = None

    rejection_reason: str | None = None

    ai_error: str | None = None
    capability_decision: SemanticCapabilityDecision | None = None
    failure_reason: FailureReason | None = None
    conversation_response: ConversationResponse | None = None
    interpretation_digest: str | None = None
    runtime_diagnostics: tuple[dict, ...] = ()

class TelemetryOutcome(str, Enum):
    """
    High-level telemetry classification for one research-assistant run.
    """

    ANSWER = "answer"
    CLARIFY = "clarify"
    REJECT = "reject"
    ERROR = "error"
    PLANNED = "planned"
    UNAVAILABLE = "unavailable"
    INFRASTRUCTURE_ERROR = "infrastructure_error"
    CAPABILITY_SUMMARY = "capability_summary"


@dataclass(frozen=True)
class TelemetryContext:
    """
    Non-identifying provenance describing where a research-assistant
    request originated.

    This context is operational metadata only. It must not contain
    researcher names, email addresses, IP addresses, raw questions,
    or other directly identifying information.
    """

    environment: str = "development"
    traffic_source: str = "internal_manual"
    beta_cohort: str | None = None
    anonymous_session_id: str | None = None


@dataclass(frozen=True)
class ResearchTelemetryEvent:
    """
    Privacy-conscious structured telemetry for one research-assistant run.

    Raw research-question text is intentionally excluded. The event stores
    only operational metadata needed for beta evaluation and reliability
    monitoring.
    """

    event_id: str
    timestamp_utc: str

    outcome: TelemetryOutcome
    intent: str

    semantic_confidence: float
    policy_decision: str

    assumptions_count: int
    unresolved_items_count: int

    evidence_item_count: int
    evidence_warning_count: int

    interpretation_succeeded: bool
    ai_error_present: bool

    latency_ms: float | None = None

    county_resolved: bool = False
    cause_resolved: bool = False
    demographic_dimension_present: bool = False

    clarification_present: bool = False
    rejection_present: bool = False

    metadata: dict[str, Any] = field(
        default_factory=dict
    )
