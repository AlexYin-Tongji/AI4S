export type ViewTab = 'overview' | 'causal' | 'hypotheses' | 'evidence' | 'evolution';
export type ThemeMode = 'light' | 'dark';
export type LayerKey = 'charter' | 'hypothesis' | 'causal' | 'evidence';

export interface ProjectSummary {
  project_id: string;
  title: string;
  paradigm_label: string;
  charter_locked: boolean;
  charter_version: number;
  integrity_verified: boolean;
  updated_at: string;
  is_demo?: boolean;
  counts: {
    sources: number;
    claims: number;
    variables: number;
    relations: number;
    questions: number;
    hypotheses: number;
    debates: number;
    symbols: number;
    datasets: number;
    milestones: number;
  };
}

export interface ExecutiveBrief {
  generated_by: 'llm' | 'digest';
  one_liner: string;
  executive_summary: string;
  key_consensus: string[];
  key_tensions: string[];
  recommended_focus: string;
  layer_notes: {
    evidence: string;
    causal: string;
    hypothesis: string;
    charter: string;
  };
}

export interface ProjectOverview extends ProjectSummary {
  brief: ExecutiveBrief;
  landscape_summary: string;
  consensus_highlights: string[];
  open_tensions: string[];
  top_hypothesis: {
    id: string;
    title: string;
    status_label: string;
    mechanism: string;
  } | null;
  attention_count: number;
  has_simulation: boolean;
}

export interface CausalColumn {
  index: number;
  title: string;
  subtitle: string;
  accent: string;
}

export interface CausalNode {
  id: string;
  name: string;
  symbol: string;
  category_label: string;
  short_category: string;
  column: number;
  accent: string;
  description: string;
  unit: string;
  value_range: [number, number] | null;
  aliases: string[];
  is_latent: boolean;
  evidence_count: number;
  degree: number;
  linked_papers: { id: string; title: string; year: number; venue: string }[];
  linked_questions: { id: string; title: string }[];
}

export interface CausalEdge {
  id: string;
  source_id: string;
  source_name: string;
  target_id: string;
  target_name: string;
  relation_kind: string;
  relation_label: string;
  effect_sign: string;
  effect_sign_label: string;
  summary: string;
  condition_context: string;
  direction_label: string;
  certainty_style: string;
  oriented: boolean;
  certainty_pct: number;
  has_conflict: boolean;
  is_backbone: boolean;
  regime_split_hint: string;
  evidence_scope_label: string;
  effect_size: {
    mean: number;
    ci_low: number;
    ci_high: number;
    n_studies: number;
    unit: string;
  } | null;
  supporting_papers: { id: string; title: string; year: number; venue: string }[];
  quotes: { paper_id: string; paper_title: string; year: number | null; quote: string; location: string }[];
}

export interface PriorityTest {
  node_id: string;
  node_name: string;
  uncertain_links: number;
  conflicted_links: number;
  reason: string;
}

export interface SimControl {
  id: string;
  name: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  default: number;
  is_intervention: boolean;
}

export interface CausalWorldData {
  columns: CausalColumn[];
  nodes: CausalNode[];
  edges: CausalEdge[];
  is_dense: boolean;
  priority_tests: PriorityTest[];
  simulation: {
    available: boolean;
    controls: SimControl[];
    outputs: { id: string; name: string; unit: string; category: string }[];
  };
}

export interface CausalIdentification {
  treatment_id: string;
  treatment_name: string;
  outcome_id: string;
  outcome_name: string;
  identifiable: boolean;
  method_label: string;
  guidance: string;
  must_control: { id: string; name: string }[];
  forbidden_traps: { id: string; name: string }[];
  mediators: { id: string; name: string }[];
  path_node_ids: string[];
  path_edge_ids: string[];
}

export interface SimResult {
  available: boolean;
  values: Record<string, number>;
  outputs: { id: string; name: string; value: number; unit: string; description: string }[];
}

export interface HypothesisCritiqueView {
  verdict_label: string;
  verdict: string;
  warnings: string[];
  suggestions: string[];
  summary: string;
}

export interface HypothesisView {
  id: string;
  rank: number;
  title: string;
  role_label: string;
  role_tone: string;
  strength_label: string;
  status: string;
  status_label: string;
  preregistered: boolean;
  mechanism: string;
  baseline_ref: string;
  falsifiable_criteria: string;
  patch_label: string;
  patch_summary: string;
  treatment_id: string | null;
  outcome_id: string | null;
  must_control: string[];
  forbidden_traps: string[];
  critiques: HypothesisCritiqueView[];
  evidence_papers: { id: string; title: string; year: number; quote: string }[];
}

export interface DebateView {
  id: string;
  side_a_id: string;
  side_a_title: string;
  side_b_id: string;
  side_b_title: string;
  winner_id: string;
  margin_label: string;
  reasoning: string;
}

export interface ResearchQuestionView {
  id: string;
  title: string;
  statement: string;
  rationale: string;
  taxonomy_label: string;
  taxonomy_short: string;
  taxonomy_color: string;
  taxonomy_desc: string;
  priority_label: string;
  related_variables: { id: string; name: string }[];
  hypotheses: HypothesisView[];
  debates: DebateView[];
}

export interface SourceCardView {
  id: string;
  title: string;
  authors: string[];
  pub_year: number;
  venue: string;
  url: string;
  citation_count: number;
  sample_size: number;
  design_label: string;
  rigor_stars: number;
  reading_depth_label: string;
  tier_label: string;
  abstract_summary: string;
  key_results: string;
  limitations: string[];
  tags: string[];
  cluster_id: string;
  linked_variables: { id: string; name: string }[];
  claims: {
    id: string;
    statement: string;
    type_label: string;
    effect_sign: string;
    quote: string;
    location: string;
    quant: string;
  }[];
}

export interface SourceDetailView {
  id: string;
  title: string;
  authors: string[];
  pub_year: number;
  venue: string;
  url: string;
  citation_count: number;
  sample_size: number;
  design_label: string;
  rigor_stars: number;
  reading_depth_label: string;
  abstract_summary: string;
  problem_summary: string;
  method_summary: string;
  key_results: string;
  limitations: string[];
  linked_variables: { id: string; name: string }[];
  claims: { id: string; statement: string; type_label: string; quote: string; location: string }[];
  sections: { role: string; role_label: string; heading: string; text: string }[];
  references: { id: string; title: string; year: number }[];
  cited_by: { id: string; title: string; year: number }[];
}

export interface EvidenceAtlasData {
  landscape: {
    title: string;
    summary: string;
    consensus_points: string[];
    open_tensions: string[];
  };
  clusters: {
    id: string;
    title: string;
    summary: string;
    consensus_points: string[];
    open_tensions: string[];
    source_ids: string[];
  }[];
  sources: SourceCardView[];
  citation_edges: { citing: string; cited: string }[];
  datasets: {
    id: string;
    name: string;
    kind_label: string;
    description: string;
    row_count: number | null;
    columns: string[];
    completeness_pct: number;
    url: string;
  }[];
}

export interface SearchResultData {
  query: string;
  claims: {
    id: string;
    statement: string;
    type_label: string;
    quote: string;
    source_id: string;
    source_title: string;
    pub_year: number;
    venue: string;
  }[];
  passages: {
    section_label: string;
    heading: string;
    text: string;
    source_id: string;
    source_title: string;
    pub_year: number;
    venue: string;
  }[];
}

export interface CharterData {
  available: boolean;
  version?: number;
  locked?: boolean;
  status_label?: string;
  topic?: string;
  paradigm_label?: string;
  objective_direction_label?: string;
  primary_metric?: { id: string; name: string; latex: string } | null;
  domain_space?: {
    system: string;
    scenario: string;
    time_window: string;
    region: string;
    exclusions: string[];
  };
  baseline_definition?: string;
  guardrails?: { symbol_name: string; requirement: string }[];
  symbols?: {
    id: string;
    name: string;
    latex: string;
    unit: string;
    range: string;
    aliases: string[];
    definition: string;
    linked_variable_id: string | null;
    is_primary: boolean;
    is_intervention: boolean;
  }[];
  invariants?: {
    id: string;
    name: string;
    kind_label: string;
    description: string;
    locked: boolean;
    revision_alert: { challenge_count: number; recommendation: string } | null;
  }[];
  assumptions?: {
    id: string;
    name: string;
    kind_label: string;
    description: string;
    locked: boolean;
    revision_alert: { challenge_count: number; recommendation: string } | null;
  }[];
  consistency_ok?: boolean;
}

export interface TimelineData {
  milestones: {
    id: string;
    index: number;
    label: string;
    created_at: string;
    summary: string;
    metrics: {
      sources: number;
      variables: number;
      relations: number;
      hypotheses: number;
      has_charter: boolean;
    };
    deltas: {
      sources: number;
      variables: number;
      relations: number;
      hypotheses: number;
    };
  }[];
  research_rounds: {
    round_num: number;
    focus: string;
    takeaway: string;
    full_reflection: string;
    new_sources: number;
    new_claims: number;
  }[];
  integrity_verified: boolean;
}

export interface MilestoneDiffData {
  added_sources: { id: string; title: string; year: number; venue: string }[];
  added_variables: { id: string; name: string }[];
  added_relations: { id: string; source_name: string; target_name: string; summary: string; condition: string }[];
  added_hypotheses: { id: string; title: string }[];
  charter_created: boolean;
}
