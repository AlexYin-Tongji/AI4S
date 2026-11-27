"""M0 Cold-Start, Autonomous Literature Tool & Human Alignment Gate (HAG) package."""

from rsi.m0.bootstrapper import KBBootstrapper, detect_literature_conflicts
from rsi.m0.diff_logger import AlignmentDiffLogger, compute_alignment_diff
from rsi.m0.hag import HAGController
from rsi.m0.literature_tool import (
    AutonomousLiteratureTool,
    FullTextPaperFetcher,
    LiteratureReviewTrace,
    LiteratureToolAction,
)
from rsi.m0.pipeline import M0ColdStartPipeline
from rsi.m0.retriever import SnowballRetriever
from rsi.m0.schemas import (
    AmbiguitySlot,
    BootstrapEdgeProposal,
    BootstrapPlan,
    CalibrationPackage,
    EdgeDirectionFix,
    HumanRevisionPatch,
    IntentDecomposition,
    M0RunResult,
    NodeMergeInstruction,
    QuarantinedEvidenceCard,
    RawSearchHit,
)
from rsi.m0.scoper import IntentScoper
from rsi.m0.search_providers import (
    ArxivSearchProvider,
    CompositeSearchRouter,
    LLMNativeSearchProvider,
    MockCorpusSearchProvider,
    OpenAlexSearchProvider,
    SearchProvider,
    SemanticScholarSearchProvider,
    TavilySearchProvider,
)

__all__ = [
    "AlignmentDiffLogger",
    "AmbiguitySlot",
    "ArxivSearchProvider",
    "AutonomousLiteratureTool",
    "BootstrapEdgeProposal",
    "BootstrapPlan",
    "CalibrationPackage",
    "CompositeSearchRouter",
    "EdgeDirectionFix",
    "FullTextPaperFetcher",
    "HAGController",
    "HumanRevisionPatch",
    "IntentDecomposition",
    "IntentScoper",
    "KBBootstrapper",
    "LLMNativeSearchProvider",
    "LiteratureReviewTrace",
    "LiteratureToolAction",
    "M0ColdStartPipeline",
    "M0RunResult",
    "MockCorpusSearchProvider",
    "NodeMergeInstruction",
    "OpenAlexSearchProvider",
    "QuarantinedEvidenceCard",
    "RawSearchHit",
    "SearchProvider",
    "SemanticScholarSearchProvider",
    "SnowballRetriever",
    "TavilySearchProvider",
    "compute_alignment_diff",
    "detect_literature_conflicts",
]
