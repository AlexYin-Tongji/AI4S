"""Semantic presentation adapters translating 4-tier KB internals into clean, concise researcher views.

Strict rules:
1. Zero internal implementation jargon or leaked IDs ([src_xxx], [clm_xxx], gap_001, L1-L4, PAG, BOED, Pearl, Elo).
2. Concise, plain scientific Chinese focused on key takeaways, spatial relations, and temporal evolution.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from rsi.config import RSISettings
from rsi.kb.formal.models import ConstraintKind, ProblemParadigmType, ValueType
from rsi.kb.hypothesis.models import HypothesisRoleV3, QuestionTaxonomy
from rsi.kb.manager import KnowledgeBase
from rsi.kb.world.models import VariableCategory
from rsi.llm.gateway import LLMGateway
from rsi.types import (
    CallerContext,
    ClaimType,
    EffectSign,
    EvidenceScope,
    HardCoreStatus,
    HypothesisStatus,
    ModuleRole,
    PAGEndpoint,
    ReadingDepth,
    RelationKind,
    SectionRole,
    SourceTier,
    StudyDesign,
)

# ============================================================
# Plain-Language Label Maps (Concise & Natural Chinese)
# ============================================================
CATEGORY_META: Dict[VariableCategory, Dict[str, Any]] = {
    VariableCategory.CONFOUNDER_LATENT: {
        "label": "背景条件",
        "short": "背景条件",
        "column": 0,
        "column_title": "背景与环境",
        "accent": "amber",
    },
    VariableCategory.REGIME_CONTEXT: {
        "label": "背景条件",
        "short": "背景条件",
        "column": 0,
        "column_title": "背景与环境",
        "accent": "amber",
    },
    VariableCategory.INTERVENTION_DESIGN: {
        "label": "可控手段",
        "short": "可控手段",
        "column": 1,
        "column_title": "可控手段",
        "accent": "blue",
    },
    VariableCategory.MECHANISM_STATE: {
        "label": "中间过程",
        "short": "中间过程",
        "column": 2,
        "column_title": "中间过程",
        "accent": "teal",
    },
    VariableCategory.OUTCOME_METRIC: {
        "label": "最终结果",
        "short": "最终结果",
        "column": 3,
        "column_title": "最终结果",
        "accent": "violet",
    },
}

RELATION_LABEL: Dict[RelationKind, str] = {
    RelationKind.CAUSAL_EFFECT: "直接影响",
    RelationKind.MODERATES: "条件调节",
    RelationKind.TRADE_OFF: "此消彼长",
}

EFFECT_SIGN_LABEL: Dict[EffectSign, str] = {
    EffectSign.POSITIVE: "正向促进",
    EffectSign.NEGATIVE: "负向抑制",
    EffectSign.NONLINEAR: "非线性变化",
    EffectSign.UNKNOWN: "方向待确认",
}

ENDPOINT_STATUS_LABEL: Dict[PAGEndpoint, Dict[str, Any]] = {
    PAGEndpoint.DIRECTED_UV: {"label": "方向明确", "certainty_style": "solid", "oriented": True},
    PAGEndpoint.DIRECTED_VU: {"label": "方向明确", "certainty_style": "solid", "oriented": True},
    PAGEndpoint.PARTIAL_UV: {"label": "待进一步验证", "certainty_style": "dashed", "oriented": False},
    PAGEndpoint.PARTIAL_VU: {"label": "待进一步验证", "certainty_style": "dashed", "oriented": False},
    PAGEndpoint.CIRCLE: {"label": "关联存在，方向未定", "certainty_style": "dotted", "oriented": False},
    PAGEndpoint.BIDIRECTED: {"label": "存在共同干扰", "certainty_style": "bidirected", "oriented": False},
    PAGEndpoint.REFUTED: {"label": "已排除", "certainty_style": "refuted", "oriented": False},
    PAGEndpoint.NONE: {"label": "无直接关联", "certainty_style": "none", "oriented": False},
}

EVIDENCE_SCOPE_LABEL: Dict[EvidenceScope, str] = {
    EvidenceScope.EMPIRICAL: "实证数据支持",
    EvidenceScope.IN_SILICO: "模型仿真支持",
    EvidenceScope.LITERATURE_ONLY: "文献线索",
}

TAXONOMY_META: Dict[QuestionTaxonomy, Dict[str, str]] = {
    QuestionTaxonomy.CONTRADICTION: {"label": "结论分歧", "short": "分歧", "color": "rose", "desc": "不同研究结论相反，可能存在未识别的边界条件"},
    QuestionTaxonomy.MISSING_MEDIATOR: {"label": "机理空白", "short": "机理", "color": "teal", "desc": "已知前后关联，但中间如何传导尚不明确"},
    QuestionTaxonomy.BOUNDARY_ASSUMPTION_FAILURE: {"label": "失效边界", "short": "边界", "color": "amber", "desc": "已有规律在极端或特定场景下可能失效"},
    QuestionTaxonomy.CROSS_CLUSTER_BRIDGE: {"label": "跨界启发", "short": "跨界", "color": "indigo", "desc": "其他方向的成熟机制尚未在本课题中验证"},
    QuestionTaxonomy.TRADEOFF_FRONTIER: {"label": "权衡突破", "short": "权衡", "color": "violet", "desc": "探索同时改善两个互相牵制目标的新方案"},
    QuestionTaxonomy.CAUSAL_IDENTIFICATION_GAP: {"label": "因果待证", "short": "待证", "color": "blue", "desc": "因果方向尚不确定或存在干扰，需要受控验证"},
}

HYP_ROLE_META: Dict[HypothesisRoleV3, Dict[str, str]] = {
    HypothesisRoleV3.BASELINE_NULL: {"label": "保守对照", "tone": "slate"},
    HypothesisRoleV3.EXISTING_EXPLANATION: {"label": "主流观点", "tone": "blue"},
    HypothesisRoleV3.NOVEL_MECHANISM: {"label": "新机制猜想", "tone": "violet"},
    HypothesisRoleV3.BOUNDARY_MODERATOR: {"label": "边界条件猜想", "tone": "amber"},
}

HYP_STATUS_LABEL: Dict[HypothesisStatus, str] = {
    HypothesisStatus.DRAFT: "候选中",
    HypothesisStatus.PREREGISTERED: "已锁定方案",
    HypothesisStatus.TESTING: "验证中",
    HypothesisStatus.SUPPORTED: "已证实",
    HypothesisStatus.REFUTED: "已证伪",
    HypothesisStatus.INCONCLUSIVE: "暂未定论",
    HypothesisStatus.SUPERSEDED: "已更新",
}

STUDY_DESIGN_META: Dict[StudyDesign, Dict[str, Any]] = {
    StudyDesign.META_ANALYSIS_SYSTEMATIC_REVIEW: {"label": "综合综述", "stars": 5},
    StudyDesign.CONTROLLED_EXPERIMENT: {"label": "对照实验", "stars": 5},
    StudyDesign.QUASI_EXPERIMENTAL: {"label": "实证对照", "stars": 4},
    StudyDesign.OBSERVATIONAL_EMPIRICAL: {"label": "实证观测", "stars": 4},
    StudyDesign.THEORETICAL_FORMAL: {"label": "理论建模", "stars": 3},
    StudyDesign.SIMULATION_COMPUTATIONAL: {"label": "仿真模拟", "stars": 3},
    StudyDesign.SURVEY_REVIEW_OPINION: {"label": "观点综述", "stars": 2},
}

READING_DEPTH_LABEL: Dict[ReadingDepth, str] = {
    ReadingDepth.FULL_TEXT_CHUNKED: "全文精读",
    ReadingDepth.FULL_TEXT: "全文研读",
    ReadingDepth.SECTION_SELECTIVE: "重点精读",
    ReadingDepth.ABSTRACT_ONLY: "摘要速览",
}

SOURCE_TIER_LABEL: Dict[SourceTier, str] = {
    SourceTier.PEER_REVIEWED: "学术期刊",
    SourceTier.PREPRINT: "预印本",
    SourceTier.GREY_LITERATURE: "行业报告",
}

SECTION_ROLE_LABEL: Dict[SectionRole, str] = {
    SectionRole.ABSTRACT: "摘要",
    SectionRole.INTRODUCTION: "引言",
    SectionRole.BACKGROUND: "背景",
    SectionRole.METHODOLOGY: "方法",
    SectionRole.EXPERIMENTAL_SETUP: "实验设置",
    SectionRole.RESULTS: "主要结果",
    SectionRole.DISCUSSION: "讨论",
    SectionRole.LIMITATIONS: "局限性",
    SectionRole.CONCLUSION: "结论",
    SectionRole.APPENDIX: "附录",
    SectionRole.OTHER: "正文",
}

CLAIM_TYPE_LABEL: Dict[ClaimType, str] = {
    ClaimType.CAUSAL_MECHANISM: "机理",
    ClaimType.EMPIRICAL_FINDING: "实证",
    ClaimType.ABLATION_GAIN: "对比",
    ClaimType.TRADE_OFF: "权衡",
    ClaimType.THEORY_BOUND: "理论边界",
    ClaimType.FAILURE_MODE: "失效情形",
    ClaimType.MEASUREMENT_METHOD: "测量方法",
}

PARADIGM_LABEL: Dict[ProblemParadigmType, str] = {
    ProblemParadigmType.CAUSAL_EFFECT_IDENTIFICATION: "因果效应研究",
    ProblemParadigmType.MECHANISM_DISCOVERY: "机理探索",
    ProblemParadigmType.SCALING_LAW_MODELING: "规律建模",
    ProblemParadigmType.PARETO_OPTIMIZATION: "多目标平衡",
    ProblemParadigmType.BOUNDARY_FALSIFICATION: "边界条件验证",
    ProblemParadigmType.ATTRIBUTION_ESTIMATION: "多因素归因",
}

OBJECTIVE_DIRECTION_LABEL: Dict[str, str] = {
    "maximize": "力求提升",
    "minimize": "力求降低",
    "identify_effect": "精准识别净效应",
    "discover_law": "发现普适规律",
}

VALUE_TYPE_LABEL: Dict[ValueType, str] = {
    ValueType.CONTINUOUS_SCALAR: "数值",
    ValueType.DISCRETE_INT: "整数",
    ValueType.CATEGORICAL: "分类",
    ValueType.BINARY: "是否",
    ValueType.PROBABILITY_SIMPLEX: "比例",
    ValueType.DISTRIBUTION: "分布",
    ValueType.VECTOR_TENSOR: "多维指标",
    ValueType.GRAPH_STRUCTURE: "关系结构",
}

CONSTRAINT_KIND_LABEL: Dict[ConstraintKind, str] = {
    ConstraintKind.CONSERVATION_LAW: "守恒规律",
    ConstraintKind.BOUNDS: "取值边界",
    ConstraintKind.MONOTONICITY: "单调规律",
    ConstraintKind.DIMENSIONAL_HOMOGENEITY: "单位一致",
    ConstraintKind.FAIR_BASELINE: "公平对比",
    ConstraintKind.GUARDRAIL_THRESHOLD: "安全红线",
    ConstraintKind.DOMAIN_INVARIANT: "前提假设",
}


# ============================================================
# Text Sanitizer: Strip ALL Leaked IDs & Internal Architecture Jargon
# ============================================================
_BRACKET_ID_RE = re.compile(
    r"\[(?:src|clm|chk|gap|rq|hyp|sym|crt|deb|top|opc|cst|pubds|ds|e|drs)_[a-zA-Z0-9_-]+\]"
)
_BARE_ID_RE = re.compile(
    r"\b(?:src|clm|chk|gap|rq|hyp|sym|crt|deb|top|opc|cst|pubds|ds|drs)_[a-zA-Z0-9_-]+\b"
)
_PAREN_EMPTY_RE = re.compile(r"[（(]\s*[、，,;；\s]*[）)]")

_JARGON_REPLACEMENTS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<![A-Za-z0-9_])L4\s*跨文献矛盾"), "跨文献分歧"),
    (re.compile(r"(?<![A-Za-z0-9_])L4\s*信息层"), "文献库"),
    (re.compile(r"(?<![A-Za-z0-9_])L2\s*因果(?:世界)?模型(?:层)?"), "因果关系图"),
    (re.compile(r"(?<![A-Za-z0-9_])L3\s*(?:问题与)?假设层"), "核心问题与猜想"),
    (re.compile(r"(?<![A-Za-z0-9_])L1\s*(?:符号与)?形式化层"), "研究规范"),
    (re.compile(r"(?<![A-Za-z0-9_])L[1-4](?![A-Za-z0-9_])\s*"), ""),
    (re.compile(r"(?<![A-Za-z0-9_])T[0-3](?![A-Za-z0-9_])\s*"), ""),
    (re.compile(r"(?<![A-Za-z0-9_])Causal\s+BOED(?![A-Za-z0-9_])", re.I), "实验优先级评估"),
    (re.compile(r"(?<![A-Za-z0-9_])BOED(?![A-Za-z0-9_])"), "实验优先级"),
    (re.compile(r"(?<![A-Za-z0-9_])Pearl\s*(?:后门|前门)?(?:识别|准则)?", re.I), "因果控制分析"),
    (re.compile(r"(?<![A-Za-z0-9_])PAG\s*边?"), "因果关系"),
    (re.compile(r"(?<![A-Za-z0-9_])SCM\s*方程?"), "定量关系"),
    (re.compile(r"(?<![A-Za-z0-9_])RAPTOR\s*主题树", re.I), "主题导览"),
    (re.compile(r"(?<![A-Za-z0-9_])Meek\s*规则", re.I), "方向推演"),
    (re.compile(r"(?<![A-Za-z0-9_])Elo\s*(?:排位分|辩论|评分)?", re.I), "综合评估"),
    (re.compile(r"(?<![A-Za-z0-9_])rMAP(?![A-Za-z0-9_])"), ""),
    (re.compile(r"(?<![A-Za-z0-9_])CaMeL(?![A-Za-z0-9_])"), ""),
    (re.compile(r"identifiable\s*=\s*False", re.I), "尚待受控实验进一步识别"),
    (re.compile(r"identifiable\s*=\s*True", re.I), "可直接识别"),
    (re.compile(r"do\([A-Za-z_]+\)"), "主动干预"),
    (re.compile(r"、\s*\d+\s*个分块"), ""),
    (re.compile(r"\d+\s*个分块[、，,]?\s*"), ""),
    (re.compile(r"原子论断"), "核心结论"),
    (re.compile(r"未解[）)]"), "尚未完全明确）"),
]


def _make_source_ref_map(sources: Sequence[Any]) -> Dict[str, str]:
    ref_map: Dict[str, str] = {}
    for s in sources:
        first_author = ""
        if getattr(s, "authors", None):
            parts = str(s.authors[0]).replace(",", " ").split()
            first_author = parts[-1] if parts else ""
        yr = getattr(s, "pub_year", "")
        if first_author and yr:
            ref_map[s.source_id] = f"（{first_author}, {yr}）"
        elif yr:
            ref_map[s.source_id] = f"（{yr}年研究）"
        else:
            ref_map[s.source_id] = ""
    return ref_map


def sanitize_prose(text: str, source_refs: Optional[Dict[str, str]] = None) -> str:
    """Clean any internal codes ([src_xxx], [clm_xxx], gap_001) and engineering jargon from user-facing prose."""
    if not text:
        return ""
    out = str(text)

    # Remove inline bracketed system citation tags completely; papers are surfaced cleanly as clickable UI links
    out = _BRACKET_ID_RE.sub("", out)

    def _replace_bare(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("gap_"):
            return "待解问题"
        return ""

    out = _BARE_ID_RE.sub(_replace_bare, out)

    for pat, repl in _JARGON_REPLACEMENTS:
        out = pat.sub(repl, out)

    # Clean leftover awkward punctuation from removed tokens
    out = _PAREN_EMPTY_RE.sub("", out)
    out = re.sub(r"[（(]\s*[,，、;\s]*[）)]", "", out)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"([，。；：、])\1+", r"\1", out)
    out = re.sub(r"围绕最高优先级缺口\s*待解问题\s*[（(]", "围绕核心问题（", out)
    out = re.sub(r"待解问题\s*（([^）]+)）", r"「\1」", out)
    out = re.sub(r"（\s*待解问题[^）]{0,8}）", "", out)
    return out.strip()


def _friendly_milestone_label(label: str, index: int) -> str:
    raw = (label or "").strip()
    if raw == "KB_4TIER_SPIRAL_V1":
        return "首版四层知识库构建完成"
    if raw == "KB_v0":
        return "初始研究基准"
    if re.fullmatch(r"[A-Za-z0-9_.-]+", raw):
        return f"阶段 {index} 里程碑"
    return raw


def _ctx_m0() -> CallerContext:
    return CallerContext(role=ModuleRole.M0)


def _certainty_percent(opinion_b: float, opinion_u: float) -> int:
    raw = max(0.08, min(0.96, (1.0 - opinion_u) * 0.72 + opinion_b * 0.35))
    return int(round(raw * 100))


def _format_unit(unit: Optional[str]) -> str:
    if not unit or unit == "1":
        return "无单位"
    mapping = {
        "ratio": "比例",
        "binary": "二元",
        "index": "指数",
        "std dev": "标准差",
        "times": "倍",
        "count": "数量",
        "score": "评分",
    }
    return mapping.get(unit.strip().lower(), unit)


def _project_display_title(kb: KnowledgeBase, ctx: CallerContext) -> str:
    spec = kb.formal.get_spec(ctx)
    if spec and spec.query_raw:
        return spec.query_raw
    wm = kb.info.get_working_memory(ctx)
    if wm and wm.research_topic:
        return wm.research_topic
    landscape = kb.info.get_landscape(ctx)
    if landscape.root and landscape.root.title:
        return landscape.root.title
    return kb.project_id


# ============================================================
# 1. Project Summary & AI Executive Brief (Replaces 3D View)
# ============================================================
class ExecutiveBriefDraft(BaseModel):
    one_liner: str = Field(..., description="一句话凝练总结当前知识库的核心发现与研究进展（30-55字）")
    executive_summary: str = Field(..., description="2-3句通俗精炼的科研背景与核心结论综述，不出现任何技术代号")
    key_consensus: List[str] = Field(default_factory=list, description="2-3条最核心的领域共识，每条不超过35字")
    key_tensions: List[str] = Field(default_factory=list, description="2-3条最关键的分歧或未知边界，每条不超过35字")
    recommended_focus: str = Field(..., description="1-2句给研究员的下一步行动建议，指出最值得先看什么或验证什么")
    layer_notes: Dict[str, str] = Field(
        default_factory=dict,
        description="用各一句大白话（18-30字）概括四层各自的核心内容，key 固定为 evidence, causal, hypothesis, charter",
    )


def _build_fallback_brief(kb: KnowledgeBase) -> Dict[str, Any]:
    ctx = _ctx_m0()
    sources = kb.info.list_sources(ctx)
    srefs = _make_source_ref_map(sources)
    landscape = kb.info.get_landscape(ctx)
    world_state = kb.world.get_state(ctx)
    questions = kb.hypothesis.list_questions(ctx)
    hyps = kb.hypothesis.list_hypotheses(ctx)
    spec = kb.formal.get_spec(ctx)
    title = _project_display_title(kb, ctx)

    active_vars = world_state.active_variables()
    active_edges = world_state.active_edges()
    conflict_count = sum(1 for e in active_edges if e.recommend_regime_split or e.conflict_score >= 0.35)

    raw_summary = sanitize_prose(landscape.root.summary if landscape.root else "", srefs)
    # Compress to concise ~140 chars if very long
    if len(raw_summary) > 170:
        sentences = re.split(r"(?<=[。！？])", raw_summary)
        compressed = ""
        for sent in sentences:
            if len(compressed) + len(sent) <= 170 or not compressed:
                compressed += sent
            else:
                break
        exec_summary = compressed.strip()
    else:
        exec_summary = raw_summary or f"当前知识库已围绕「{title}」汇集 {len(sources)} 篇文献、梳理 {len(active_vars)} 个关键因素并提炼 {len(questions)} 项待解问题。"

    top_h = hyps[0] if hyps else None
    top_q = questions[0] if questions else None

    if top_h:
        one_liner = sanitize_prose(f"当前最受支持的解释指向「{top_h.title}」，尚有 {len(questions)} 项关键问题待实验检验。", srefs)
    elif sources:
        one_liner = f"已精读 {len(sources)} 篇相关研究，构建起含 {len(active_vars)} 项核心因素的因果关系脉络。"
    else:
        one_liner = "该项目尚未导入文献或完成构建，点击右上角「新建研究」即可开始。"

    consensus = [sanitize_prose(c, srefs) for c in (landscape.root.consensus_points[:3] if landscape.root else [])]
    if not consensus and sources:
        consensus = [sanitize_prose(s.key_results_summary or s.abstract_summary, srefs)[:56] for s in sources[:2] if (s.key_results_summary or s.abstract_summary)]

    tensions = [sanitize_prose(t, srefs) for t in (landscape.root.open_tensions[:3] if landscape.root else [])]
    if not tensions and questions:
        tensions = [sanitize_prose(q.title, srefs) for q in questions[:2]]

    if top_q:
        rec = sanitize_prose(f"建议优先聚焦「{top_q.title}」，在因果图谱中核对必控干扰因素后，对领先猜想开展验证。", srefs)
    else:
        rec = "建议先在文献脉络中浏览核心研究，再进入因果图谱梳理变量间的前因后果。"

    years = [s.pub_year for s in sources] if sources else []
    yr_span = f"{min(years)}–{max(years)} 年" if years and min(years) != max(years) else (f"{years[0]} 年" if years else "暂无")

    return {
        "generated_by": "digest",
        "one_liner": one_liner,
        "executive_summary": exec_summary,
        "key_consensus": consensus[:3],
        "key_tensions": tensions[:3],
        "recommended_focus": rec,
        "layer_notes": {
            "evidence": f"精读 {len(sources)} 篇文献（{yr_span}），按主题归类共识与分歧",
            "causal": f"梳理 {len(active_vars)} 个关键因素、{len(active_edges)} 条影响关系" + (f"（含 {conflict_count} 处争议）" if conflict_count else ""),
            "hypothesis": f"提炼 {len(questions)} 个核心科学问题与 {len(hyps)} 条竞争猜想",
            "charter": f"统一 {len(spec.symbols) if spec else 0} 项术语口径、考核指标与研究边界",
        },
    }


def _brief_cache_path(kb: KnowledgeBase) -> Path:
    return kb.project_dir / "ui_brief.json"


def get_cached_or_fallback_brief(kb: KnowledgeBase) -> Dict[str, Any]:
    event_count = kb.ledger.verify_chain_integrity().total_events
    cache_path = _brief_cache_path(kb)
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("ledger_events") == event_count and cached.get("brief"):
                return cached["brief"]
        except Exception:
            pass
    return _build_fallback_brief(kb)


async def generate_llm_brief(kb: KnowledgeBase, settings: RSISettings) -> Dict[str, Any]:
    """Use the configured LLM to synthesize a crystal-clear, jargon-free executive brief."""
    ctx = _ctx_m0()
    sources = kb.info.list_sources(ctx)
    srefs = _make_source_ref_map(sources)
    fallback = _build_fallback_brief(kb)

    if not settings.pllm_api_key:
        return fallback

    landscape = kb.info.get_landscape(ctx)
    world_state = kb.world.get_state(ctx)
    questions = kb.hypothesis.list_questions(ctx)
    hyps = kb.hypothesis.list_hypotheses(ctx)
    spec = kb.formal.get_spec(ctx)
    title = _project_display_title(kb, ctx)

    vars_preview = "、".join(v.name for v in world_state.active_variables()[:14])
    qs_preview = "\n".join(f"- {sanitize_prose(q.title, srefs)}" for q in questions[:4])
    hyps_preview = "\n".join(f"- {sanitize_prose(h.title, srefs)}：{sanitize_prose(h.mechanism_statement, srefs)[:80]}" for h in hyps[:4])
    land_text = sanitize_prose(landscape.root.summary if landscape.root else "", srefs)[:600]

    sys_prompt = (
        "你是一位极其擅长用大白话提炼重点的科研顾问。请阅读四层知识库摘要，为忙碌的研究人员写一份"
        "极简、清晰、好读的课题总览（ExecutiveBriefDraft）。"
        "严格遵守：1）绝不出现任何系统代号（如 src_xxx、clm_xxx、gap_001、L1-L4、T0-T3、PAG、Elo、BOED、Pearl 等）；"
        "2）语言凝练自然、直击重点，拒绝官话套话；3）每条要点短小精悍，30 秒就能看懂整个知识库。"
    )
    user_prompt = (
        f"研究课题：{title}\n"
        f"文献数量：{len(sources)} 篇\n"
        f"文献综述：{land_text or '暂无'}\n"
        f"关键因素：{vars_preview or '暂无'}\n"
        f"核心问题：\n{qs_preview or '暂无'}\n"
        f"领先猜想：\n{hyps_preview or '暂无'}\n"
        f"研究规范核心指标：{spec.primary_metric_symbol_id if spec else '暂无'}\n"
    )

    try:
        llm = LLMGateway.from_settings(settings)
        draft = await llm.privileged.complete_structured(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            schema_cls=ExecutiveBriefDraft,
            call_tag="ui_executive_brief",
        )
        brief = {
            "generated_by": "llm",
            "one_liner": sanitize_prose(draft.one_liner, srefs),
            "executive_summary": sanitize_prose(draft.executive_summary, srefs),
            "key_consensus": [sanitize_prose(x, srefs) for x in draft.key_consensus[:3]],
            "key_tensions": [sanitize_prose(x, srefs) for x in draft.key_tensions[:3]],
            "recommended_focus": sanitize_prose(draft.recommended_focus, srefs),
            "layer_notes": {
                k: sanitize_prose(draft.layer_notes.get(k) or fallback["layer_notes"][k], srefs)
                for k in ("evidence", "causal", "hypothesis", "charter")
            },
        }
        event_count = kb.ledger.verify_chain_integrity().total_events
        _brief_cache_path(kb).write_text(
            json.dumps({"ledger_events": event_count, "brief": brief}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return brief
    except Exception:
        return fallback


def present_project_summary(kb: KnowledgeBase) -> Dict[str, Any]:
    ctx = _ctx_m0()
    landscape = kb.info.get_landscape(ctx)
    world_state = kb.world.get_state(ctx)
    questions = kb.hypothesis.list_questions(ctx)
    hypotheses = kb.hypothesis.list_hypotheses(ctx)
    debates = kb.hypothesis.list_debates(ctx)
    spec = kb.formal.get_spec(ctx)
    snapshots = kb.ledger.list_snapshots()
    verify = kb.ledger.verify_chain_integrity()
    vault_entries = kb.vault.list_entries(ctx)

    title = _project_display_title(kb, ctx)
    updated_at = snapshots[-1].created_at if snapshots else (spec.created_at if spec else "")

    return {
        "project_id": kb.project_id,
        "title": title,
        "paradigm_label": PARADIGM_LABEL.get(spec.paradigm, "跨学科研究") if spec else "探索中",
        "charter_locked": bool(spec and spec.status == HardCoreStatus.LOCKED),
        "charter_version": spec.version if spec else 0,
        "integrity_verified": verify.ok,
        "updated_at": updated_at,
        "counts": {
            "sources": landscape.source_count,
            "claims": landscape.claim_count,
            "variables": len(world_state.active_variables()),
            "relations": len(world_state.active_edges()),
            "questions": len(questions),
            "hypotheses": len(hypotheses),
            "debates": len(debates),
            "symbols": len(spec.symbols) if spec else 0,
            "datasets": len(vault_entries) + len(kb.info.list_public_datasets(ctx)),
            "milestones": len(snapshots),
        },
    }


def present_overview(kb: KnowledgeBase) -> Dict[str, Any]:
    ctx = _ctx_m0()
    sources = kb.info.list_sources(ctx)
    srefs = _make_source_ref_map(sources)
    summary = present_project_summary(kb)
    brief = get_cached_or_fallback_brief(kb)
    world_state = kb.world.get_state(ctx)
    hyps = kb.hypothesis.list_hypotheses(ctx)
    questions = kb.hypothesis.list_questions(ctx)
    spec = kb.formal.get_spec(ctx)
    alerts = kb.formal.check_assumption_pressure(ctx, world_state, questions) if spec else []

    top_hyp = hyps[0] if hyps else None
    high_tension_edges = [
        e for e in world_state.active_edges() if e.recommend_regime_split or e.conflict_score >= 0.35
    ]

    return {
        **summary,
        "brief": brief,
        "landscape_summary": brief["executive_summary"],
        "consensus_highlights": brief["key_consensus"],
        "open_tensions": brief["key_tensions"],
        "top_hypothesis": (
            {
                "id": top_hyp.hypothesis_id,
                "title": sanitize_prose(top_hyp.title, srefs),
                "status_label": HYP_STATUS_LABEL.get(top_hyp.status, "候选中"),
                "mechanism": sanitize_prose(top_hyp.mechanism_statement, srefs),
            }
            if top_hyp
            else None
        ),
        "attention_count": len(high_tension_edges) + len(alerts),
        "has_simulation": len(world_state.equations) > 0,
    }


# ============================================================
# 2. Causal World Model View (Canva Whiteboard Ready)
# ============================================================
def present_causal_world(kb: KnowledgeBase) -> Dict[str, Any]:
    ctx = _ctx_m0()
    state = kb.world.get_state(ctx)
    sources = kb.info.list_sources(ctx)
    sources_map = {s.source_id: s for s in sources}
    srefs = _make_source_ref_map(sources)
    boed = kb.world.rank_interventions(ctx, top_k=5)
    questions = kb.hypothesis.list_questions(ctx)

    active_vars = state.active_variables()
    var_map = {v.node_id: v for v in active_vars}

    # Compute degree & backbone importance so dense graphs (e.g., 36 nodes, 149 edges) stay crisp by default
    degree: Dict[str, int] = defaultdict(int)
    for e in state.active_edges():
        if e.source_id in var_map and e.target_id in var_map:
            degree[e.source_id] += 1
            degree[e.target_id] += 1

    q_by_node: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for q in questions:
        for nid in q.target_node_ids:
            q_by_node[nid].append({"id": q.question_id, "title": sanitize_prose(q.title, srefs)})

    columns = [
        {"index": 0, "title": "背景与环境", "subtitle": "外部场景与潜在干扰", "accent": "amber"},
        {"index": 1, "title": "可控手段", "subtitle": "可主动调节的措施", "accent": "blue"},
        {"index": 2, "title": "中间过程", "subtitle": "内部传导机理", "accent": "teal"},
        {"index": 3, "title": "最终结果", "subtitle": "核心考核与关注指标", "accent": "violet"},
    ]

    nodes = []
    for v in active_vars:
        meta = CATEGORY_META[v.category]
        linked_papers = []
        seen_p: set[str] = set()
        for cr in v.claim_refs:
            if cr.paper_id in sources_map and cr.paper_id not in seen_p:
                seen_p.add(cr.paper_id)
                s = sources_map[cr.paper_id]
                linked_papers.append({"id": s.source_id, "title": s.title, "year": s.pub_year, "venue": s.venue})
        nodes.append({
            "id": v.node_id,
            "name": sanitize_prose(v.name, srefs),
            "symbol": v.symbol,
            "category_label": meta["label"],
            "short_category": meta["short"],
            "column": meta["column"],
            "accent": meta["accent"],
            "description": sanitize_prose(v.description, srefs),
            "unit": _format_unit(v.unit),
            "value_range": list(v.value_range) if v.value_range else None,
            "aliases": v.aliases,
            "is_latent": v.observability.value == "LATENT",
            "evidence_count": len(v.claim_refs),
            "degree": degree.get(v.node_id, 0),
            "linked_papers": linked_papers[:5],
            "linked_questions": q_by_node.get(v.node_id, [])[:4],
        })

    # Score edges to identify clean backbone subset for dense graphs
    scored_edges = []
    for e in state.active_edges():
        if e.source_id not in var_map or e.target_id not in var_map:
            continue
        certainty = _certainty_percent(e.opinion_b, e.opinion_u)
        has_conflict = bool(e.recommend_regime_split or e.conflict_score >= 0.35)
        score = (
            certainty
            + (22 if e.pag_endpoint in (PAGEndpoint.DIRECTED_UV, PAGEndpoint.DIRECTED_VU) else 0)
            + (18 if has_conflict else 0)
            + min(20, len(e.supporting_source_ids) * 6)
            + (12 if var_map[e.source_id].category.causal_tier < var_map[e.target_id].category.causal_tier else -8)
        )
        scored_edges.append((score, e))

    # Pick top backbone edges (ensuring every active node keeps at least 1 strong incident edge if possible)
    scored_edges.sort(key=lambda pair: -pair[0])
    backbone_ids: set[str] = set()
    if len(scored_edges) <= 28:
        backbone_ids = {e.edge_id for _, e in scored_edges}
    else:
        covered_nodes: set[str] = set()
        for _, e in scored_edges:
            if e.source_id not in covered_nodes or e.target_id not in covered_nodes:
                backbone_ids.add(e.edge_id)
                covered_nodes.add(e.source_id)
                covered_nodes.add(e.target_id)
        for _, e in scored_edges:
            if len(backbone_ids) >= max(28, len(active_vars)):
                break
            backbone_ids.add(e.edge_id)

    edges = []
    for _, e in scored_edges:
        ep_meta = ENDPOINT_STATUS_LABEL.get(
            e.pag_endpoint, {"label": "方向待确认", "certainty_style": "dashed", "oriented": False}
        )
        evidence_papers = [
            {
                "id": sid,
                "title": sources_map[sid].title,
                "year": sources_map[sid].pub_year,
                "venue": sources_map[sid].venue,
            }
            for sid in e.supporting_source_ids
            if sid in sources_map
        ]
        quotes = [
            {
                "paper_id": cr.paper_id,
                "paper_title": sources_map[cr.paper_id].title if cr.paper_id in sources_map else "",
                "year": sources_map[cr.paper_id].pub_year if cr.paper_id in sources_map else None,
                "quote": sanitize_prose(cr.quote, srefs),
                "location": cr.evidence_loc,
            }
            for cr in e.claim_refs
            if cr.quote
        ]
        cond_clean = "" if e.condition_context in ("global", "") else sanitize_prose(e.condition_context, srefs)
        edges.append({
            "id": e.edge_id,
            "source_id": e.source_id,
            "source_name": var_map[e.source_id].name,
            "target_id": e.target_id,
            "target_name": var_map[e.target_id].name,
            "relation_kind": e.relation_kind.value,
            "relation_label": RELATION_LABEL.get(e.relation_kind, "直接影响"),
            "effect_sign": e.effect_sign.value,
            "effect_sign_label": EFFECT_SIGN_LABEL.get(e.effect_sign, "方向待确认"),
            "summary": sanitize_prose(e.effect_summary, srefs),
            "condition_context": cond_clean,
            "direction_label": ep_meta["label"],
            "certainty_style": ep_meta["certainty_style"],
            "oriented": ep_meta["oriented"],
            "certainty_pct": _certainty_percent(e.opinion_b, e.opinion_u),
            "has_conflict": bool(e.recommend_regime_split or e.conflict_score >= 0.35),
            "is_backbone": e.edge_id in backbone_ids,
            "regime_split_hint": "不同文献在这条关系上结论存在分化，建议按场景区分看待。" if e.recommend_regime_split else "",
            "evidence_scope_label": EVIDENCE_SCOPE_LABEL.get(e.evidence_scope, "文献线索"),
            "effect_size": (
                {
                    "mean": round(e.effect_size.mean, 2),
                    "ci_low": round(e.effect_size.ci_low, 2),
                    "ci_high": round(e.effect_size.ci_high, 2),
                    "n_studies": e.effect_size.n_studies,
                    "unit": _format_unit(e.effect_size.unit),
                }
                if e.effect_size
                else None
            ),
            "supporting_papers": evidence_papers,
            "quotes": quotes,
        })

    priority_tests = [
        {
            "node_id": item.node_id,
            "node_name": sanitize_prose(item.node_name, srefs),
            "uncertain_links": item.uncertain_incident_edges,
            "conflicted_links": item.conflicted_incident_edges,
            "reason": (
                f"优先检验「{item.node_name}」可同步澄清 {item.uncertain_incident_edges} 条待证关系"
                + (f"和 {item.conflicted_incident_edges} 处文献分歧" if item.conflicted_incident_edges else "")
            ),
        }
        for item in boed
    ]

    sim_controls = []
    if state.equations:
        target_ids = {eq.target_node_id for eq in state.equations.values()}
        for v in active_vars:
            if v.node_id not in target_ids:
                lo, hi = v.value_range if v.value_range else (0.0, 1.0)
                default_val = round((lo + hi) * 0.45, 2)
                if v.node_id == "soil_moisture":
                    default_val = 0.22
                elif v.node_id == "canopy_cover":
                    default_val = 0.40
                elif v.node_id == "smart_irrigation":
                    default_val = 0.20
                elif v.node_id == "ambient_humidity":
                    default_val = 0.50
                elif v.node_id == "urban_density":
                    default_val = 0.45
                sim_controls.append({
                    "id": v.node_id,
                    "name": v.name,
                    "unit": _format_unit(v.unit),
                    "min": lo,
                    "max": hi,
                    "step": round((hi - lo) / 40.0, 3) if hi > lo else 0.05,
                    "default": default_val,
                    "is_intervention": v.category == VariableCategory.INTERVENTION_DESIGN,
                })

    sim_outputs = [
        {
            "id": v.node_id,
            "name": v.name,
            "unit": _format_unit(v.unit),
            "category": CATEGORY_META[v.category]["short"],
        }
        for v in active_vars
        if v.node_id in {eq.target_node_id for eq in state.equations.values()}
    ]

    return {
        "columns": columns,
        "nodes": nodes,
        "edges": edges,
        "is_dense": len(edges) > 28,
        "priority_tests": priority_tests,
        "simulation": {
            "available": len(state.equations) > 0,
            "controls": sim_controls,
            "outputs": sim_outputs,
        },
    }


def present_causal_identification(kb: KnowledgeBase, treatment_id: str, outcome_id: str) -> Dict[str, Any]:
    ctx = _ctx_m0()
    state = kb.world.get_state(ctx)
    var_map = {v.node_id: v.name for v in state.active_variables()}
    res = kb.world.identify_effect(ctx, treatment_id=treatment_id, outcome_id=outcome_id)

    method_text = {
        "no_confounding": "路径清晰，无需额外控制背景干扰",
        "backdoor": "控制下方干扰因素后即可准确评估",
        "frontdoor": "可借助中间过程变量间接剥离干扰",
        "unidentifiable": "存在难以直接观测的干扰，建议做对照实验",
    }.get(res.method, "已完成分析")

    adj: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for e in state.active_edges():
        adj[e.source_id].append((e.target_id, e.edge_id))

    path_nodes: set[str] = {treatment_id, outcome_id}
    path_edges: set[str] = set()

    def _dfs(curr: str, visited: set[str], edge_trail: List[str], node_trail: List[str]) -> None:
        if curr == outcome_id:
            path_nodes.update(node_trail)
            path_edges.update(edge_trail)
            return
        if len(node_trail) > 5:
            return
        for nxt, eid in adj.get(curr, ()):
            if nxt not in visited:
                _dfs(nxt, visited | {nxt}, edge_trail + [eid], node_trail + [nxt])

    _dfs(treatment_id, {treatment_id}, [], [treatment_id])

    adj_names = [var_map.get(n, n) for n in res.minimal_adjustment_set]
    trap_names = [var_map.get(n, n) for n in res.forbidden_colliders]

    if res.identifiable:
        guidance = (
            f"评估「{var_map.get(treatment_id, treatment_id)}」对「{var_map.get(outcome_id, outcome_id)}」的真实效果时："
            + (f"请固定控制【{'、'.join(adj_names)}】；" if adj_names else "无需额外控制干扰变量；")
            + (f"切勿将【{'、'.join(trap_names)}】当成控制变量。" if trap_names else "")
        )
    else:
        guidance = (
            f"仅靠现有观测数据较难彻底排除隐蔽干扰，建议围绕「{var_map.get(treatment_id, treatment_id)}」开展受控对比实验。"
        )

    return {
        "treatment_id": treatment_id,
        "treatment_name": var_map.get(treatment_id, treatment_id),
        "outcome_id": outcome_id,
        "outcome_name": var_map.get(outcome_id, outcome_id),
        "identifiable": res.identifiable,
        "method_label": method_text,
        "guidance": guidance,
        "must_control": [{"id": nid, "name": var_map.get(nid, nid)} for nid in res.minimal_adjustment_set],
        "forbidden_traps": [{"id": nid, "name": var_map.get(nid, nid)} for nid in res.forbidden_colliders],
        "mediators": [{"id": nid, "name": var_map.get(nid, nid)} for nid in res.mediators],
        "path_node_ids": sorted(path_nodes),
        "path_edge_ids": sorted(path_edges),
    }


def present_scm_simulation(kb: KnowledgeBase, inputs: Dict[str, float]) -> Dict[str, Any]:
    ctx = _ctx_m0()
    state = kb.world.get_state(ctx)
    if not state.equations:
        return {"available": False, "values": {}}

    any_control = next(iter(inputs.keys()), None)
    if any_control is None:
        return {"available": True, "values": {}}
    any_target = next(iter(state.equations.values())).target_node_id
    val = float(inputs[any_control])
    res = kb.world.simulate_intervention(
        ctx,
        treatment_id=any_control,
        outcome_id=any_target,
        baseline_inputs=inputs,
        do_low=val,
        do_high=val,
    )
    var_map = {v.node_id: v for v in state.active_variables()}
    outputs = []
    for eq in state.equations.values():
        nid = eq.target_node_id
        if nid in res.baseline_values and nid in var_map:
            v = var_map[nid]
            outputs.append({
                "id": nid,
                "name": v.name,
                "value": round(res.baseline_values[nid], 2),
                "unit": _format_unit(v.unit),
                "description": sanitize_prose(eq.description),
            })
    return {"available": True, "values": {o["id"]: o["value"] for o in outputs}, "outputs": outputs}


# ============================================================
# 3. Research Questions & Competing Hypotheses (Clean & Scannable)
# ============================================================
def present_hypotheses_arena(kb: KnowledgeBase) -> Dict[str, Any]:
    ctx = _ctx_m0()
    questions = kb.hypothesis.list_questions(ctx)
    hyps = kb.hypothesis.list_hypotheses(ctx)
    debates = kb.hypothesis.list_debates(ctx)
    world_state = kb.world.get_state(ctx)
    var_map = {v.node_id: v.name for v in world_state.active_variables()}
    sources = kb.info.list_sources(ctx)
    sources_map = {s.source_id: s for s in sources}
    srefs = _make_source_ref_map(sources)
    hyp_map = {h.hypothesis_id: h for h in hyps}

    q_items = []
    for q in questions:
        tmeta = TAXONOMY_META.get(q.taxonomy, {"label": "科学问题", "short": "问题", "color": "blue", "desc": ""})
        q_hyps = [h for h in hyps if h.question_id == q.question_id]
        q_debates = [d for d in debates if d.question_id == q.question_id]

        formatted_hyps = []
        for rank, h in enumerate(q_hyps, start=1):
            rmeta = HYP_ROLE_META.get(h.role, {"label": "候选猜想", "tone": "violet"})
            patch_type_label = {
                "ADD_MECHANISM_NODE": "补充中间机理",
                "SPLIT_REGIME": "按场景拆分关系",
                "CONFIRM_EDGE": "验证核心路径",
                "ADD_EDGE": "新增因果关联",
                "PRUNE_EDGE": "排除虚假关联",
            }.get(h.proposed_world_patch.patch_type, "更新因果图谱")

            critiques = [
                {
                    "verdict_label": {"PASS": "通过评议", "REVISE": "建议完善", "REJECT": "暂不采纳"}.get(c.verdict, c.verdict),
                    "verdict": c.verdict,
                    "warnings": [sanitize_prose(w, srefs) for w in c.confounder_warnings],
                    "suggestions": [sanitize_prose(s, srefs) for s in c.revision_suggestions],
                    "summary": sanitize_prose(c.summary, srefs),
                }
                for c in h.critiques
            ]

            strength_label = "领先方案" if rank == 1 else ("有力竞争" if h.elo_rating >= 1180 else "对照参考")

            formatted_hyps.append({
                "id": h.hypothesis_id,
                "rank": rank,
                "title": sanitize_prose(h.title, srefs),
                "role_label": rmeta["label"],
                "role_tone": rmeta["tone"],
                "strength_label": strength_label,
                "status": h.status.value,
                "status_label": HYP_STATUS_LABEL.get(h.status, "候选中"),
                "preregistered": bool(h.preregistration_hash),
                "mechanism": sanitize_prose(h.mechanism_statement, srefs),
                "baseline_ref": sanitize_prose(h.baseline_ref, srefs),
                "falsifiable_criteria": sanitize_prose(h.falsifiable_criteria, srefs),
                "patch_label": patch_type_label,
                "patch_summary": sanitize_prose(h.proposed_world_patch.summary, srefs),
                "treatment_id": h.treatment_node_id,
                "outcome_id": h.outcome_node_id,
                "must_control": [var_map.get(n, n) for n in h.required_adjustment_set],
                "forbidden_traps": [var_map.get(n, n) for n in h.forbidden_colliders],
                "critiques": critiques,
                "evidence_papers": [
                    {
                        "id": cr.paper_id,
                        "title": sources_map[cr.paper_id].title,
                        "year": sources_map[cr.paper_id].pub_year,
                        "quote": sanitize_prose(cr.quote, srefs),
                    }
                    for cr in h.grounded_in.claim_refs
                    if cr.paper_id in sources_map
                ],
            })

        formatted_debates = [
            {
                "id": d.match_id,
                "side_a_id": d.hypothesis_a_id,
                "side_a_title": sanitize_prose(hyp_map[d.hypothesis_a_id].title, srefs) if d.hypothesis_a_id in hyp_map else "方案 A",
                "side_b_id": d.hypothesis_b_id,
                "side_b_title": sanitize_prose(hyp_map[d.hypothesis_b_id].title, srefs) if d.hypothesis_b_id in hyp_map else "方案 B",
                "winner_id": d.winner_id,
                "margin_label": {"clear": "优势明显", "narrow": "略胜一筹", "tie": "旗鼓相当"}.get(d.margin, "胜出"),
                "reasoning": sanitize_prose(d.reasoning, srefs),
            }
            for d in q_debates
        ]

        q_items.append({
            "id": q.question_id,
            "title": sanitize_prose(q.title, srefs),
            "statement": sanitize_prose(q.question_statement, srefs),
            "rationale": sanitize_prose(q.rationale, srefs),
            "taxonomy_label": tmeta["label"],
            "taxonomy_short": tmeta["short"],
            "taxonomy_color": tmeta["color"],
            "taxonomy_desc": tmeta["desc"],
            "priority_label": "高优先" if q.priority_score >= 0.82 else ("中优先" if q.priority_score >= 0.65 else "常规"),
            "related_variables": [
                {"id": nid, "name": var_map[nid]} for nid in q.target_node_ids if nid in var_map
            ],
            "hypotheses": formatted_hyps,
            "debates": formatted_debates,
        })

    return {"questions": q_items}


# ============================================================
# 4. Literature & Evidence Atlas (Clean Hierarchy + Timeline + Inline Reader)
# ============================================================
def present_evidence_atlas(kb: KnowledgeBase) -> Dict[str, Any]:
    ctx = _ctx_m0()
    landscape = kb.info.get_landscape(ctx)
    sources = kb.info.list_sources(ctx)
    srefs = _make_source_ref_map(sources)
    claims = kb.info.list_claims(ctx)
    citation_pairs = kb.info.store.list_internal_citation_pairs(ctx)
    vault_entries = kb.vault.list_entries(ctx)
    pub_datasets = kb.info.list_public_datasets(ctx)
    world_state = kb.world.get_state(ctx)
    var_map = {v.node_id: v.name for v in world_state.active_variables()}

    sources_map = {s.source_id: s for s in sources}
    claims_by_source: Dict[str, List[Any]] = defaultdict(list)
    for clm in claims:
        claims_by_source[clm.source_id].append(clm)

    # Link each paper directly to the causal variables it supports (for inline spatial links!)
    vars_by_source: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    seen_vs: set[Tuple[str, str]] = set()
    for v in world_state.active_variables():
        for cr in v.claim_refs:
            if (cr.paper_id, v.node_id) not in seen_vs:
                seen_vs.add((cr.paper_id, v.node_id))
                vars_by_source[cr.paper_id].append({"id": v.node_id, "name": v.name})
    for e in world_state.active_edges():
        for sid in e.supporting_source_ids:
            for nid in (e.source_id, e.target_id):
                if nid in var_map and (sid, nid) not in seen_vs:
                    seen_vs.add((sid, nid))
                    vars_by_source[sid].append({"id": nid, "name": var_map[nid]})

    cluster_for_source: Dict[str, str] = {}
    for c in landscape.clusters:
        for sid in c.member_source_ids:
            cluster_for_source.setdefault(sid, c.node_id)

    def _present_source_card(s: Any) -> Dict[str, Any]:
        design_meta = STUDY_DESIGN_META.get(s.study_design, {"label": "学术研究", "stars": 3})
        s_claims = claims_by_source.get(s.source_id, [])
        return {
            "id": s.source_id,
            "title": sanitize_prose(s.title, srefs),
            "authors": s.authors,
            "pub_year": s.pub_year,
            "venue": s.venue or "学术文献",
            "url": s.url or (f"https://doi.org/{s.doi}" if s.doi else ""),
            "citation_count": s.citation_count,
            "sample_size": s.sample_size,
            "design_label": design_meta["label"],
            "rigor_stars": design_meta["stars"],
            "reading_depth_label": READING_DEPTH_LABEL.get(s.reading_depth, "文献研读"),
            "tier_label": SOURCE_TIER_LABEL.get(s.source_tier, "学术出版"),
            "abstract_summary": sanitize_prose(s.abstract_summary, srefs),
            "key_results": sanitize_prose(s.key_results_summary, srefs),
            "limitations": [sanitize_prose(x, srefs) for x in s.limitations],
            "tags": s.tags,
            "cluster_id": cluster_for_source.get(s.source_id, ""),
            "linked_variables": vars_by_source.get(s.source_id, [])[:5],
            "claims": [
                {
                    "id": c.claim_id,
                    "statement": sanitize_prose(c.statement or f"{c.subject} {c.predicate} {c.obj}", srefs),
                    "type_label": CLAIM_TYPE_LABEL.get(c.claim_type, "核心结论"),
                    "effect_sign": c.effect_direction.value,
                    "quote": sanitize_prose(c.verbatim_quote, srefs),
                    "location": c.evidence_loc,
                    "quant": sanitize_prose(c.quantitative_summary, srefs),
                }
                for c in s_claims
            ],
        }

    formatted_sources = [_present_source_card(s) for s in sorted(sources, key=lambda x: (-x.pub_year, -x.citation_count))]

    clusters = [
        {
            "id": c.node_id,
            "title": sanitize_prose(c.title, srefs),
            "summary": sanitize_prose(c.summary, srefs),
            "consensus_points": [sanitize_prose(x, srefs) for x in c.consensus_points[:3]],
            "open_tensions": [sanitize_prose(x, srefs) for x in c.open_tensions[:3]],
            "source_ids": [sid for sid in c.member_source_ids if sid in sources_map],
        }
        for c in landscape.clusters
    ]

    datasets = []
    for entry in vault_entries:
        completeness = (
            int(round((1.0 - sum(entry.missing_rates.values()) / max(1, len(entry.missing_rates))) * 100))
            if entry.missing_rates
            else 100
        )
        datasets.append({
            "id": entry.dataset_id,
            "name": entry.original_filename,
            "kind_label": "本地实验数据" if entry.source_kind == "private_upload" else "公开归档数据",
            "description": sanitize_prose(entry.description or "已归档只读数据集", srefs),
            "row_count": entry.row_count,
            "columns": entry.columns[:10],
            "completeness_pct": completeness,
            "url": entry.catalog_url or "",
        })
    for pd in pub_datasets:
        datasets.append({
            "id": pd.dataset_id,
            "name": pd.name,
            "kind_label": "公开数据集",
            "description": sanitize_prose(pd.description, srefs),
            "row_count": pd.sample_size,
            "columns": pd.variables[:10],
            "completeness_pct": 100,
            "url": pd.url or "",
        })

    return {
        "landscape": {
            "title": sanitize_prose(landscape.root.title if landscape.root else _project_display_title(kb, ctx), srefs),
            "summary": sanitize_prose(landscape.root.summary if landscape.root else "", srefs),
            "consensus_points": [sanitize_prose(x, srefs) for x in (landscape.root.consensus_points[:3] if landscape.root else [])],
            "open_tensions": [sanitize_prose(x, srefs) for x in (landscape.root.open_tensions[:3] if landscape.root else [])],
        },
        "clusters": clusters,
        "sources": formatted_sources,
        "citation_edges": [{"citing": a, "cited": b} for a, b in citation_pairs],
        "datasets": datasets,
    }


def present_source_detail(kb: KnowledgeBase, source_id: str) -> Optional[Dict[str, Any]]:
    ctx = _ctx_m0()
    src = kb.info.get_source(ctx, source_id)
    if src is None:
        return None
    all_sources = kb.info.list_sources(ctx)
    sources_map = {s.source_id: s for s in all_sources}
    srefs = _make_source_ref_map(all_sources)
    chunks = kb.info.read_source_sections(ctx, source_id)
    claims = kb.info.list_claims(ctx, source_id=source_id)
    neighbors = kb.info.get_citation_neighborhood(ctx, source_id)
    design_meta = STUDY_DESIGN_META.get(src.study_design, {"label": "学术研究", "stars": 3})

    # Spatial links into causal variables & hypotheses
    world_state = kb.world.get_state(ctx)
    var_map = {v.node_id: v.name for v in world_state.active_variables()}
    linked_vars: List[Dict[str, str]] = []
    seen_v: set[str] = set()
    for e in world_state.active_edges():
        if source_id in e.supporting_source_ids or any(cr.paper_id == source_id for cr in e.claim_refs):
            for nid in (e.source_id, e.target_id):
                if nid in var_map and nid not in seen_v:
                    seen_v.add(nid)
                    linked_vars.append({"id": nid, "name": var_map[nid]})

    return {
        "id": src.source_id,
        "title": sanitize_prose(src.title, srefs),
        "authors": src.authors,
        "pub_year": src.pub_year,
        "venue": src.venue or "学术文献",
        "url": src.url or (f"https://doi.org/{src.doi}" if src.doi else ""),
        "citation_count": src.citation_count,
        "sample_size": src.sample_size,
        "design_label": design_meta["label"],
        "rigor_stars": design_meta["stars"],
        "reading_depth_label": READING_DEPTH_LABEL.get(src.reading_depth, "文献研读"),
        "abstract_summary": sanitize_prose(src.abstract_summary, srefs),
        "problem_summary": sanitize_prose(src.problem_summary, srefs),
        "method_summary": sanitize_prose(src.method_summary, srefs),
        "key_results": sanitize_prose(src.key_results_summary, srefs),
        "limitations": [sanitize_prose(x, srefs) for x in src.limitations],
        "linked_variables": linked_vars[:6],
        "claims": [
            {
                "id": c.claim_id,
                "statement": sanitize_prose(c.statement or f"{c.subject} {c.predicate} {c.obj}", srefs),
                "type_label": CLAIM_TYPE_LABEL.get(c.claim_type, "核心结论"),
                "quote": sanitize_prose(c.verbatim_quote, srefs),
                "location": c.evidence_loc,
            }
            for c in claims
        ],
        "sections": [
            {
                "role": ch.section_role.value,
                "role_label": SECTION_ROLE_LABEL.get(ch.section_role, "正文"),
                "heading": ch.heading_path or SECTION_ROLE_LABEL.get(ch.section_role, "正文"),
                "text": sanitize_prose(ch.text, srefs),
            }
            for ch in chunks
        ],
        "references": [
            {"id": e.cited_source_id, "title": sources_map[e.cited_source_id].title, "year": sources_map[e.cited_source_id].pub_year}
            for e in neighbors.references
            if e.cited_source_id and e.cited_source_id in sources_map
        ],
        "cited_by": [
            {"id": e.citing_source_id, "title": sources_map[e.citing_source_id].title, "year": sources_map[e.citing_source_id].pub_year}
            for e in neighbors.cited_by
            if e.citing_source_id in sources_map
        ],
    }


async def present_evidence_search(
    kb: KnowledgeBase,
    query: str,
    section: Optional[str] = None,
    top_k: int = 8,
) -> Dict[str, Any]:
    ctx = _ctx_m0()
    srefs = _make_source_ref_map(kb.info.list_sources(ctx))
    roles: Optional[Sequence[SectionRole]] = None
    if section and section != "ALL":
        try:
            roles = [SectionRole(section)]
        except ValueError:
            roles = None

    chunk_hits = await kb.info.retrieve_chunks(ctx, query=query, top_k=top_k, section_roles=roles)
    claim_hits = await kb.info.retrieve_claims(ctx, query=query, top_k=top_k)

    return {
        "query": query,
        "claims": [
            {
                "id": h.claim.claim_id,
                "statement": sanitize_prose(h.claim.statement or f"{h.claim.subject} {h.claim.predicate} {h.claim.obj}", srefs),
                "type_label": CLAIM_TYPE_LABEL.get(h.claim.claim_type, "核心结论"),
                "quote": sanitize_prose(h.claim.verbatim_quote, srefs),
                "source_id": h.source.source_id,
                "source_title": h.source.title,
                "pub_year": h.source.pub_year,
                "venue": h.source.venue,
            }
            for h in claim_hits
        ],
        "passages": [
            {
                "section_label": SECTION_ROLE_LABEL.get(h.chunk.section_role, "正文"),
                "heading": h.chunk.heading_path or SECTION_ROLE_LABEL.get(h.chunk.section_role, "正文"),
                "text": sanitize_prose(h.chunk.text, srefs),
                "source_id": h.source.source_id,
                "source_title": h.source.title,
                "pub_year": h.source.pub_year,
                "venue": h.source.venue,
            }
            for h in chunk_hits
        ],
    }


# ============================================================
# 5. Simplified Evolution Timeline & Clean Research Charter
# ============================================================
def present_charter(kb: KnowledgeBase) -> Dict[str, Any]:
    ctx = _ctx_m0()
    spec = kb.formal.get_spec(ctx)
    if spec is None:
        return {"available": False}

    srefs = _make_source_ref_map(kb.info.list_sources(ctx))
    world_state = kb.world.get_state(ctx)
    questions = kb.hypothesis.list_questions(ctx)
    hyps = kb.hypothesis.list_hypotheses(ctx)
    validation = kb.formal.validate_all(spec, world_state=world_state, hypotheses=hyps)
    alerts = kb.formal.check_assumption_pressure(ctx, world_state, questions)

    sym_map = {s.symbol_id: s for s in spec.symbols}
    alert_map = {a.constraint_id: a for a in alerts}

    symbols = [
        {
            "id": s.symbol_id,
            "name": sanitize_prose(s.canonical_name, srefs),
            "latex": s.latex_symbol or s.code_identifier,
            "unit": _format_unit(s.unit),
            "range": (
                f"{s.domain_min:g} ～ {s.domain_max:g}"
                if s.domain_min is not None and s.domain_max is not None
                else (f"≥ {s.domain_min:g}" if s.domain_min is not None else "按实际场景")
            ),
            "aliases": s.aliases,
            "definition": sanitize_prose(s.definition, srefs),
            "linked_variable_id": s.linked_world_node_id,
            "is_primary": s.symbol_id == spec.primary_metric_symbol_id,
            "is_intervention": s.symbol_id in spec.intervention_symbol_ids,
        }
        for s in spec.symbols
    ]

    guardrails = [
        {
            "symbol_name": sym_map[g.symbol_id].canonical_name if g.symbol_id in sym_map else "",
            "requirement": sanitize_prose(g.requirement, srefs),
        }
        for g in spec.guardrails
    ]

    invariants = []
    assumptions = []
    for c in spec.constraints:
        alert = alert_map.get(c.constraint_id)
        item = {
            "id": c.constraint_id,
            "name": sanitize_prose(c.name, srefs),
            "kind_label": CONSTRAINT_KIND_LABEL.get(c.kind, "规则"),
            "description": sanitize_prose(c.description, srefs),
            "locked": c.status == HardCoreStatus.LOCKED,
            "revision_alert": (
                {
                    "challenge_count": alert.challenging_evidence_count,
                    "recommendation": "近期新证据与分歧对这条前提提出了挑战，建议核验后修订。",
                }
                if alert
                else None
            ),
        }
        if c.is_hard_invariant:
            invariants.append(item)
        else:
            assumptions.append(item)

    primary_sym = sym_map.get(spec.primary_metric_symbol_id)
    return {
        "available": True,
        "version": spec.version,
        "locked": spec.status == HardCoreStatus.LOCKED,
        "status_label": "已锁定" if spec.status == HardCoreStatus.LOCKED else "待审阅锁定",
        "topic": spec.query_raw,
        "paradigm_label": PARADIGM_LABEL.get(spec.paradigm, "跨学科研究"),
        "objective_direction_label": OBJECTIVE_DIRECTION_LABEL.get(spec.objective_direction, "识别核心效应"),
        "primary_metric": (
            {"id": primary_sym.symbol_id, "name": primary_sym.canonical_name, "latex": primary_sym.latex_symbol}
            if primary_sym
            else None
        ),
        "domain_space": {
            "system": sanitize_prose(spec.domain_space.system_or_population, srefs),
            "scenario": sanitize_prose(spec.domain_space.scenario, srefs),
            "time_window": spec.domain_space.time_window,
            "region": sanitize_prose(spec.domain_space.region_or_environment, srefs),
            "exclusions": [sanitize_prose(x, srefs) for x in spec.domain_space.exclusions],
        },
        "baseline_definition": sanitize_prose(spec.baseline_definition, srefs),
        "guardrails": guardrails,
        "symbols": symbols,
        "invariants": invariants,
        "assumptions": assumptions,
        "consistency_ok": validation.ok,
    }


def _compress_sentence(text: str, max_len: int = 92) -> str:
    clean = text.strip()
    if len(clean) <= max_len:
        return clean
    first = re.split(r"[。！？]", clean)[0].strip()
    if 12 <= len(first) <= max_len:
        return first + "。"
    return clean[: max_len - 1].rstrip("，、； ") + "…"


def present_timeline(kb: KnowledgeBase) -> Dict[str, Any]:
    ctx = _ctx_m0()
    srefs = _make_source_ref_map(kb.info.list_sources(ctx))
    snapshots = kb.ledger.list_snapshots()
    wm = kb.info.get_working_memory(ctx)
    round_summaries = kb.info.list_round_summaries(ctx, wm.session_id) if wm else []

    milestones = []
    prev_metrics = {"sources": 0, "variables": 0, "relations": 0, "hypotheses": 0}
    for idx, snap in enumerate(snapshots):
        state = kb.ledger.get_snapshot_state(snap.snapshot_id) or {}
        l4_srcs = state.get("t3", {}).get("l4_sources", [])
        l2_vars = state.get("t1", {}).get("l2_world", {}).get("variables", {})
        l2_edges = state.get("t1", {}).get("l2_world", {}).get("edges", {})
        l3_hyps = state.get("t2", {}).get("l3_hypotheses", [])
        l1_spec = state.get("t0", {}).get("l1_formal_spec")

        curr = {
            "sources": len(l4_srcs),
            "variables": len(l2_vars),
            "relations": len([e for e in l2_edges.values() if e.get("active", True)]),
            "hypotheses": len(l3_hyps),
            "has_charter": bool(l1_spec),
        }
        deltas = {
            "sources": max(0, curr["sources"] - prev_metrics["sources"]),
            "variables": max(0, curr["variables"] - prev_metrics["variables"]),
            "relations": max(0, curr["relations"] - prev_metrics["relations"]),
            "hypotheses": max(0, curr["hypotheses"] - prev_metrics["hypotheses"]),
        }
        prev_metrics = {k: curr[k] for k in ("sources", "variables", "relations", "hypotheses")}

        raw_summary = str(snap.metadata.get("summary") or "")
        if not raw_summary:
            raw_summary = f"形成包含 {curr['sources']} 篇文献、{curr['variables']} 个因素与 {curr['hypotheses']} 条猜想的阶段成果。"

        milestones.append({
            "id": snap.snapshot_id,
            "index": idx + 1,
            "label": _friendly_milestone_label(snap.label, idx + 1),
            "created_at": snap.created_at,
            "summary": sanitize_prose(raw_summary, srefs),
            "metrics": curr,
            "deltas": deltas,
        })

    rounds = [
        {
            "round_num": r.round_num,
            "focus": _compress_sentence(sanitize_prose(r.strategy_summary, srefs), 88),
            "takeaway": _compress_sentence(sanitize_prose(r.reflection_summary, srefs), 108),
            "full_reflection": sanitize_prose(r.reflection_summary, srefs),
            "new_sources": r.new_sources_ingested,
            "new_claims": r.new_claims_extracted,
        }
        for r in round_summaries
    ]

    return {
        "milestones": milestones,
        "research_rounds": rounds,
        "integrity_verified": kb.ledger.verify_chain_integrity().ok,
    }


def present_milestone_diff(kb: KnowledgeBase, from_id: str, to_id: str) -> Dict[str, Any]:
    ctx = _ctx_m0()
    srefs = _make_source_ref_map(kb.info.list_sources(ctx))
    before = kb.ledger.get_snapshot_state(from_id)
    after = kb.ledger.get_snapshot_state(to_id)
    if before is None or after is None:
        raise KeyError("未找到对应的里程碑快照。")

    b_srcs = {s["source_id"]: s for s in before.get("t3", {}).get("l4_sources", [])}
    a_srcs = {s["source_id"]: s for s in after.get("t3", {}).get("l4_sources", [])}
    added_sources = [
        {"id": sid, "title": a_srcs[sid]["title"], "year": a_srcs[sid]["pub_year"], "venue": a_srcs[sid].get("venue", "")}
        for sid in a_srcs
        if sid not in b_srcs
    ]

    b_vars = before.get("t1", {}).get("l2_world", {}).get("variables", {})
    a_vars = after.get("t1", {}).get("l2_world", {}).get("variables", {})
    added_vars = [{"id": vid, "name": a_vars[vid]["name"]} for vid in a_vars if vid not in b_vars]

    b_edges = before.get("t1", {}).get("l2_world", {}).get("edges", {})
    a_edges = after.get("t1", {}).get("l2_world", {}).get("edges", {})
    added_relations = [
        {
            "id": eid,
            "source_name": a_vars.get(e["source_id"], {}).get("name", e["source_id"]),
            "target_name": a_vars.get(e["target_id"], {}).get("name", e["target_id"]),
            "summary": sanitize_prose(e.get("effect_summary", ""), srefs),
            "condition": "" if e.get("condition_context") == "global" else sanitize_prose(e.get("condition_context", ""), srefs),
        }
        for eid, e in a_edges.items()
        if eid not in b_edges and e.get("active", True)
    ]

    b_hyps = {h["hypothesis_id"]: h for h in before.get("t2", {}).get("l3_hypotheses", [])}
    a_hyps = {h["hypothesis_id"]: h for h in after.get("t2", {}).get("l3_hypotheses", [])}
    added_hyps = [
        {"id": hid, "title": sanitize_prose(a_hyps[hid]["title"], srefs)}
        for hid in a_hyps
        if hid not in b_hyps
    ]

    b_has_spec = bool(before.get("t0", {}).get("l1_formal_spec"))
    a_has_spec = bool(after.get("t0", {}).get("l1_formal_spec"))

    return {
        "added_sources": added_sources,
        "added_variables": added_vars,
        "added_relations": added_relations,
        "added_hypotheses": added_hyps,
        "charter_created": (not b_has_spec) and a_has_spec,
    }


def present_unified_lineage(kb: KnowledgeBase, entity_id: str) -> Dict[str, Any]:
    """Bidirectional spatial provenance across all 4 tiers (rendered inline in contextual panels)."""
    ctx = _ctx_m0()
    spec = kb.formal.get_spec(ctx)
    world_state = kb.world.get_state(ctx)
    questions = kb.hypothesis.list_questions(ctx)
    hyps = kb.hypothesis.list_hypotheses(ctx)
    sources = kb.info.list_sources(ctx)
    srefs = _make_source_ref_map(sources)

    sources_map = {s.source_id: s for s in sources}
    var_map = {v.node_id: v for v in world_state.active_variables()}
    edge_map = {e.edge_id: e for e in world_state.active_edges()}
    q_map = {q.question_id: q for q in questions}
    h_map = {h.hypothesis_id: h for h in hyps}
    sym_map = {s.symbol_id: s for s in (spec.symbols if spec else [])}

    upstream: List[Dict[str, Any]] = []
    downstream: List[Dict[str, Any]] = []

    def _add_unique(bucket: List[Dict[str, Any]], item: Dict[str, Any]) -> None:
        if not any(x["id"] == item["id"] for x in bucket):
            bucket.append(item)

    if entity_id in sources_map:
        src = sources_map[entity_id]
        for v in var_map.values():
            if any(cr.paper_id == entity_id for cr in v.claim_refs):
                _add_unique(downstream, {"id": v.node_id, "layer": "causal", "layer_label": "因果因素", "title": v.name, "detail": sanitize_prose(v.description, srefs)})
        for h in hyps:
            if any(cr.paper_id == entity_id for cr in h.grounded_in.claim_refs):
                _add_unique(downstream, {"id": h.hypothesis_id, "layer": "hypothesis", "layer_label": "相关猜想", "title": sanitize_prose(h.title, srefs), "detail": sanitize_prose(h.mechanism_statement, srefs)})
        return {
            "id": entity_id,
            "layer": "evidence",
            "layer_label": "文献",
            "title": src.title,
            "subtitle": f"{src.venue or '期刊'} · {src.pub_year}",
            "summary": sanitize_prose(src.abstract_summary or src.key_results_summary, srefs),
            "upstream": upstream,
            "downstream": downstream,
        }

    if entity_id in var_map:
        var = var_map[entity_id]
        for cr in var.claim_refs:
            if cr.paper_id in sources_map:
                s = sources_map[cr.paper_id]
                _add_unique(upstream, {"id": s.source_id, "layer": "evidence", "layer_label": "支撑文献", "title": f"{s.title}（{s.pub_year}）", "detail": sanitize_prose(cr.quote or s.abstract_summary, srefs)})
        for e in edge_map.values():
            if e.target_id == entity_id and e.source_id in var_map:
                _add_unique(upstream, {"id": e.source_id, "layer": "causal", "layer_label": "上游原因", "title": var_map[e.source_id].name, "detail": sanitize_prose(e.effect_summary, srefs)})
            if e.source_id == entity_id and e.target_id in var_map:
                _add_unique(downstream, {"id": e.target_id, "layer": "causal", "layer_label": "下游影响", "title": var_map[e.target_id].name, "detail": sanitize_prose(e.effect_summary, srefs)})
        for q in questions:
            if entity_id in q.target_node_ids:
                _add_unique(downstream, {"id": q.question_id, "layer": "hypothesis", "layer_label": "关联问题", "title": sanitize_prose(q.title, srefs), "detail": sanitize_prose(q.question_statement, srefs)})
        return {
            "id": entity_id,
            "layer": "causal",
            "layer_label": CATEGORY_META[var.category]["label"],
            "title": var.name,
            "subtitle": f"单位：{_format_unit(var.unit)}",
            "summary": sanitize_prose(var.description, srefs),
            "upstream": upstream,
            "downstream": downstream,
        }

    if entity_id in h_map:
        h = h_map[entity_id]
        for cr in h.grounded_in.claim_refs:
            if cr.paper_id in sources_map:
                s = sources_map[cr.paper_id]
                _add_unique(upstream, {"id": s.source_id, "layer": "evidence", "layer_label": "依据文献", "title": f"{s.title}（{s.pub_year}）", "detail": sanitize_prose(cr.quote or s.abstract_summary, srefs)})
        if h.treatment_node_id in var_map:
            _add_unique(upstream, {"id": h.treatment_node_id, "layer": "causal", "layer_label": "干预因素", "title": var_map[h.treatment_node_id].name, "detail": ""})
        if h.outcome_node_id in var_map:
            _add_unique(downstream, {"id": h.outcome_node_id, "layer": "causal", "layer_label": "目标结果", "title": var_map[h.outcome_node_id].name, "detail": ""})
        return {
            "id": entity_id,
            "layer": "hypothesis",
            "layer_label": HYP_ROLE_META[h.role]["label"],
            "title": sanitize_prose(h.title, srefs),
            "subtitle": HYP_STATUS_LABEL.get(h.status, ""),
            "summary": sanitize_prose(h.mechanism_statement, srefs),
            "upstream": upstream,
            "downstream": downstream,
        }

    if entity_id in q_map:
        q = q_map[entity_id]
        for nid in q.target_node_ids:
            if nid in var_map:
                _add_unique(upstream, {"id": nid, "layer": "causal", "layer_label": "涉及因素", "title": var_map[nid].name, "detail": ""})
        for h in hyps:
            if h.question_id == entity_id:
                _add_unique(downstream, {"id": h.hypothesis_id, "layer": "hypothesis", "layer_label": "候选猜想", "title": sanitize_prose(h.title, srefs), "detail": ""})
        return {
            "id": entity_id,
            "layer": "hypothesis",
            "layer_label": TAXONOMY_META[q.taxonomy]["label"],
            "title": sanitize_prose(q.title, srefs),
            "subtitle": "",
            "summary": sanitize_prose(q.question_statement, srefs),
            "upstream": upstream,
            "downstream": downstream,
        }

    if entity_id in sym_map:
        sym = sym_map[entity_id]
        if sym.linked_world_node_id and sym.linked_world_node_id in var_map:
            v = var_map[sym.linked_world_node_id]
            _add_unique(upstream, {"id": v.node_id, "layer": "causal", "layer_label": "对应因果因素", "title": v.name, "detail": sanitize_prose(v.description, srefs)})
        return {
            "id": entity_id,
            "layer": "charter",
            "layer_label": "标准术语",
            "title": sym.canonical_name,
            "subtitle": f"单位：{_format_unit(sym.unit)}",
            "summary": sanitize_prose(sym.definition, srefs),
            "upstream": upstream,
            "downstream": downstream,
        }

    raise KeyError("未找到对应的知识条目。")
