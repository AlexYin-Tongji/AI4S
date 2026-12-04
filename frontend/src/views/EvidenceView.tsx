import { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Database,
  ExternalLink,
  FolderTree,
  GitCommitHorizontal,
  GitFork,
  Loader2,
  Search,
  Star,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type { EvidenceAtlasData, SearchResultData, SourceCardView, SourceDetailView } from '../types/api';

interface EvidenceViewProps {
  projectId: string;
  data: EvidenceAtlasData;
  focusSourceId?: string | null;
  onJumpToCausal: (nodeId?: string) => void;
}

type EvidenceMode = 'topics' | 'timeline' | 'datasets';

const SECTION_FILTERS = [
  { key: 'ALL', label: '全部章节' },
  { key: 'RESULTS', label: '主要结果' },
  { key: 'LIMITATIONS', label: '局限性' },
  { key: 'METHODOLOGY', label: '研究方法' },
];

export function EvidenceView({ projectId, data, focusSourceId, onJumpToCausal }: EvidenceViewProps) {
  const [mode, setMode] = useState<EvidenceMode>('topics');
  const [activeClusterId, setActiveClusterId] = useState<string>('ALL');

  // Inline right-side reader (NOT a floating popup!)
  const [selectedSourceId, setSelectedSourceId] = useState<string | null>(focusSourceId || null);
  const [sourceDetail, setSourceDetail] = useState<SourceDetailView | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [activeSectionFilter, setActiveSectionFilter] = useState<string>('ALL');

  // Top unified search
  const [query, setQuery] = useState('');
  const [searchSection, setSearchSection] = useState('ALL');
  const [searching, setSearching] = useState(false);
  const [searchResult, setSearchResult] = useState<SearchResultData | null>(null);

  // Timeline hover
  const [hoveredPaperId, setHoveredPaperId] = useState<string | null>(null);

  useEffect(() => {
    if (focusSourceId) {
      setMode('topics');
      setSelectedSourceId(focusSourceId);
    }
  }, [focusSourceId]);

  // Load full paper detail inline whenever selectedSourceId changes
  useEffect(() => {
    if (!selectedSourceId) {
      setSourceDetail(null);
      return;
    }
    let cancelled = false;
    setDetailLoading(true);
    setActiveSectionFilter('ALL');
    api
      .getSourceDetail(projectId, selectedSourceId)
      .then((res) => {
        if (!cancelled) setSourceDetail(res);
      })
      .catch(() => {
        if (!cancelled) setSourceDetail(null);
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [projectId, selectedSourceId]);

  const handleSearch = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!query.trim()) {
      setSearchResult(null);
      return;
    }
    setSearching(true);
    try {
      const res = await api.searchEvidence(projectId, query.trim(), searchSection);
      setSearchResult(res);
    } finally {
      setSearching(false);
    }
  };

  const activeCluster = data.clusters.find((c) => c.id === activeClusterId) || null;
  const filteredSources = useMemo(() => {
    if (!activeCluster) return data.sources;
    const allowed = new Set(activeCluster.source_ids);
    return data.sources.filter((s) => allowed.has(s.id));
  }, [data.sources, activeCluster]);

  // Publication Year & Citation River coordinates
  const timelineLayout = useMemo(() => {
    const svgW = 1120;
    const svgH = 440;
    const padX = 95;
    const padTop = 58;
    const padBottom = 68;

    const years = data.sources.map((s) => s.pub_year);
    const minY = years.length ? Math.min(...years) : 2020;
    const maxY = years.length ? Math.max(...years) : 2026;
    const spanY = Math.max(1, maxY - minY);
    const maxCit = Math.max(10, ...data.sources.map((s) => s.citation_count));

    const sameYearCount = new Map<number, number>();
    const sameYearIdx = new Map<number, number>();
    data.sources.forEach((s) => sameYearCount.set(s.pub_year, (sameYearCount.get(s.pub_year) || 0) + 1));

    const items: { id: string; x: number; y: number; r: number; src: SourceCardView; labelAbove: boolean }[] = [];
    data.sources.forEach((src) => {
      const totalInYear = sameYearCount.get(src.pub_year) || 1;
      const idx = sameYearIdx.get(src.pub_year) || 0;
      sameYearIdx.set(src.pub_year, idx + 1);

      const baseX = padX + ((src.pub_year - minY) / spanY) * (svgW - padX * 2);
      const jitterX = totalInYear > 1 ? ((idx % 3) - 1) * 32 : 0;
      const x = Math.max(padX - 24, Math.min(svgW - padX + 24, baseX + jitterX));

      const normCit = Math.log10(src.citation_count + 5) / Math.log10(maxCit + 15);
      const yBand = totalInYear > 1 ? (idx / Math.max(1, totalInYear - 1) - 0.5) * 180 : 0;
      const y = Math.max(
        padTop + 26,
        Math.min(svgH - padBottom - 30, svgH - padBottom - normCit * (svgH - padTop - padBottom - 46) + yBand * 0.6),
      );
      const r = 12 + Math.min(10, Math.sqrt(src.citation_count) * 0.45);
      items.push({ id: src.id, x, y, r, src, labelAbove: idx % 2 === 0 });
    });

    // Deterministic circle-repulsion pass so dense year clusters (e.g., 2025/2026) never overlap
    for (let iter = 0; iter < 24; iter++) {
      for (let i = 0; i < items.length; i++) {
        for (let j = i + 1; j < items.length; j++) {
          const a = items[i];
          const b = items[j];
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const dist = Math.hypot(dx, dy) || 0.01;
          const minDist = a.r + b.r + 12;
          if (dist < minDist) {
            const push = (minDist - dist) / 2;
            const ux = dx / dist;
            const uy = dy / dist;
            a.x = Math.max(padX - 28, Math.min(svgW - padX + 28, a.x - ux * push * 0.45));
            b.x = Math.max(padX - 28, Math.min(svgW - padX + 28, b.x + ux * push * 0.45));
            a.y = Math.max(padTop + 26, Math.min(svgH - padBottom - 28, a.y - uy * push));
            b.y = Math.max(padTop + 26, Math.min(svgH - padBottom - 28, b.y + uy * push));
          }
        }
      }
    }

    const pos = new Map<string, { x: number; y: number; r: number; src: SourceCardView; labelAbove: boolean }>();
    items.forEach((it) => pos.set(it.id, it));

    const yearTicks: number[] = [];
    const step = spanY > 8 ? 2 : 1;
    for (let y = minY; y <= maxY; y += step) yearTicks.push(y);
    if (yearTicks[yearTicks.length - 1] !== maxY) yearTicks.push(maxY);

    const arcs = data.citation_edges
      .map((ce) => {
        const from = pos.get(ce.citing);
        const to = pos.get(ce.cited);
        if (!from || !to) return null;
        const mx = (from.x + to.x) / 2;
        const lift = Math.max(36, Math.abs(from.x - to.x) * 0.22);
        const my = Math.min(from.y, to.y) - lift;
        return { citing: ce.citing, cited: ce.cited, path: `M ${from.x} ${from.y} Q ${mx} ${my}, ${to.x} ${to.y}` };
      })
      .filter(Boolean) as { citing: string; cited: string; path: string }[];

    return { svgW, svgH, padX, padBottom, minY, spanY, yearTicks, pos, arcs };
  }, [data]);

  const activeRiverId = hoveredPaperId || selectedSourceId || data.sources[0]?.id || null;
  const focusedRiverSource = data.sources.find((s) => s.id === activeRiverId) || data.sources[0] || null;

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 px-6 py-7">
      {/* Top Unified Search & Mode Bar */}
      <div className="surface-card flex flex-wrap items-center justify-between gap-4 p-4">
        <form onSubmit={handleSearch} className="flex min-w-[280px] flex-1 items-center gap-2.5">
          <div
            className="flex flex-1 items-center gap-2.5 rounded-xl border px-3.5 py-2.5"
            style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-subtle)' }}
          >
            <Search className="h-4 w-4 shrink-0" style={{ color: 'var(--text-muted)' }} />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={`在 ${data.sources.length} 篇文献中搜索结论或原文段落…`}
              className="w-full bg-transparent text-[15.5px] outline-none"
              style={{ color: 'var(--text-primary)' }}
            />
            {query && (
              <button
                type="button"
                onClick={() => {
                  setQuery('');
                  setSearchResult(null);
                }}
                className="cursor-pointer"
                style={{ color: 'var(--text-muted)' }}
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
          <select
            value={searchSection}
            onChange={(e) => setSearchSection(e.target.value)}
            className="hidden shrink-0 cursor-pointer whitespace-nowrap rounded-xl border px-3 py-2.5 text-[14.5px] sm:block"
            style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}
          >
            {SECTION_FILTERS.map((sf) => (
              <option key={sf.key} value={sf.key}>
                {sf.label}
              </option>
            ))}
          </select>
          <button
            type="submit"
            disabled={searching}
            className="cursor-pointer rounded-xl px-5 py-2.5 text-[15px] font-semibold text-white"
            style={{ backgroundColor: 'var(--tier-evidence)' }}
          >
            {searching ? '检索中…' : '搜索'}
          </button>
        </form>

        {/* View Mode Switcher */}
        <div className="flex gap-1 rounded-xl p-1" style={{ backgroundColor: 'var(--bg-subtle)' }}>
          {[
            { key: 'topics', label: '主题脉络', icon: FolderTree },
            { key: 'timeline', label: '时间引证轴', icon: GitCommitHorizontal },
            ...(data.datasets.length > 0
              ? [{ key: 'datasets', label: `数据集 (${data.datasets.length})`, icon: Database }]
              : []),
          ].map((t) => {
            const active = !searchResult && mode === t.key;
            const Icon = t.icon;
            return (
              <button
                key={t.key}
                onClick={() => {
                  setSearchResult(null);
                  setMode(t.key as EvidenceMode);
                }}
                className="flex cursor-pointer items-center gap-1.5 rounded-lg px-3.5 py-2 text-[14.5px] font-semibold transition-all"
                style={{
                  backgroundColor: active ? 'var(--bg-surface)' : 'transparent',
                  color: active ? 'var(--text-primary)' : 'var(--text-secondary)',
                  boxShadow: active ? '0 2px 6px rgba(15, 23, 42, 0.08)' : 'none',
                }}
              >
                <Icon className="h-4 w-4" style={{ color: active ? 'var(--tier-evidence)' : 'var(--text-muted)' }} />
                {t.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* SEARCH RESULTS VIEW */}
      {searchResult && (
        <div className="space-y-5">
          <div className="flex items-center justify-between">
            <h2 className="text-[19px] font-bold">
              关于「{searchResult.query}」的检索结果（{searchResult.passages.length} 段原文 · {searchResult.claims.length} 条结论）
            </h2>
            <button
              onClick={() => {
                setSearchResult(null);
                setQuery('');
              }}
              className="cursor-pointer text-[14.5px] font-semibold hover:underline"
              style={{ color: 'var(--tier-evidence)' }}
            >
              返回文献浏览
            </button>
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            <div className="space-y-3 lg:col-span-7">
              {searchResult.passages.map((p, idx) => (
                <button
                  key={idx}
                  onClick={() => {
                    setSearchResult(null);
                    setMode('topics');
                    setSelectedSourceId(p.source_id);
                  }}
                  className="surface-card w-full cursor-pointer space-y-2 p-5 text-left transition-all hover:-translate-y-0.5"
                >
                  <div className="flex items-center gap-2 text-[14px]">
                    <span
                      className="rounded-lg px-2.5 py-0.5 font-semibold"
                      style={{ backgroundColor: 'var(--tier-evidence-soft)', color: 'var(--tier-evidence)' }}
                    >
                      {p.section_label}
                    </span>
                    <span style={{ color: 'var(--text-muted)' }}>
                      {p.venue} ({p.pub_year})
                    </span>
                  </div>
                  <div className="text-[16px] font-bold">{p.source_title}</div>
                  <p className="text-[15.5px] leading-[1.72]" style={{ color: 'var(--text-secondary)' }}>
                    {p.text}
                  </p>
                </button>
              ))}
            </div>
            <div className="space-y-3 lg:col-span-5">
              {searchResult.claims.map((c) => (
                <button
                  key={c.id}
                  onClick={() => {
                    setSearchResult(null);
                    setMode('topics');
                    setSelectedSourceId(c.source_id);
                  }}
                  className="surface-card w-full cursor-pointer space-y-1.5 p-5 text-left"
                >
                  <div className="text-[13.5px] font-semibold" style={{ color: 'var(--tier-causal)' }}>
                    {c.type_label} · {c.pub_year}
                  </div>
                  <div className="text-[15.5px] font-semibold leading-relaxed">{c.statement}</div>
                  {c.quote && (
                    <p className="text-[14.5px] italic" style={{ color: 'var(--text-muted)' }}>
                      “{c.quote}”
                    </p>
                  )}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* MODE 1: CLEAN TOPIC HIERARCHY + INLINE RIGHT READER */}
      {!searchResult && mode === 'topics' && (
        <div className="grid gap-6 md:grid-cols-12">
          {/* Left Slim Topic Tree Outline */}
          <aside className="space-y-2.5 md:col-span-3">
            <div className="px-1 text-[14px] font-semibold" style={{ color: 'var(--text-muted)' }}>
              按主题筛选
            </div>
            <button
              onClick={() => setActiveClusterId('ALL')}
              className="flex w-full cursor-pointer items-center justify-between rounded-2xl border px-4 py-3 text-left text-[15.5px] font-semibold transition-colors"
              style={{
                backgroundColor: activeClusterId === 'ALL' ? 'var(--tier-evidence-soft)' : 'var(--bg-surface)',
                borderColor: activeClusterId === 'ALL' ? 'var(--tier-evidence)' : 'var(--border-subtle)',
                color: activeClusterId === 'ALL' ? 'var(--tier-evidence)' : 'var(--text-primary)',
              }}
            >
              <span>全部文献</span>
              <span className="text-[14px]">{data.sources.length}</span>
            </button>

            {data.clusters.map((c) => {
              const active = activeClusterId === c.id;
              return (
                <button
                  key={c.id}
                  onClick={() => setActiveClusterId(c.id)}
                  className="w-full cursor-pointer rounded-2xl border px-4 py-3.5 text-left transition-colors"
                  style={{
                    backgroundColor: active ? 'var(--tier-evidence-soft)' : 'var(--bg-surface)',
                    borderColor: active ? 'var(--tier-evidence)' : 'var(--border-subtle)',
                  }}
                >
                  <div className="flex items-start justify-between gap-2">
                    <span
                      className="text-[15px] font-bold leading-snug"
                      style={{ color: active ? 'var(--tier-evidence)' : 'var(--text-primary)' }}
                    >
                      {c.title}
                    </span>
                    <span className="shrink-0 text-[13.5px] font-semibold" style={{ color: 'var(--text-muted)' }}>
                      {c.source_ids.length}
                    </span>
                  </div>
                </button>
              );
            })}
          </aside>

          {/* Center Paper List */}
          <div className={selectedSourceId ? 'space-y-4 md:col-span-5' : 'space-y-4 md:col-span-9'}>
            {/* Active Topic Consensus / Tension Strip (Compact!) */}
            {activeCluster && (
              <div className="surface-card space-y-3 p-5">
                <h2 className="text-[18px] font-bold">{activeCluster.title}</h2>
                <p className="text-[15px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                  {activeCluster.summary}
                </p>
                <div className="grid gap-3 pt-1 sm:grid-cols-2">
                  {activeCluster.consensus_points[0] && (
                    <div className="flex items-start gap-2 rounded-xl p-3 text-[14px]" style={{ backgroundColor: 'var(--tier-causal-soft)' }}>
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" style={{ color: 'var(--tier-causal)' }} />
                      <span>{activeCluster.consensus_points[0]}</span>
                    </div>
                  )}
                  {activeCluster.open_tensions[0] && (
                    <div className="flex items-start gap-2 rounded-xl p-3 text-[14px]" style={{ backgroundColor: 'var(--accent-rose-soft)' }}>
                      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" style={{ color: 'var(--accent-rose)' }} />
                      <span>{activeCluster.open_tensions[0]}</span>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Clean Scannable Literature Cards */}
            <div className={selectedSourceId ? 'space-y-3' : 'grid gap-4 md:grid-cols-2'}>
              {filteredSources.map((src) => {
                const isSelected = selectedSourceId === src.id;
                return (
                  <div
                    key={src.id}
                    onClick={() => setSelectedSourceId(src.id)}
                    className="surface-card cursor-pointer space-y-2.5 p-5 transition-all hover:-translate-y-0.5"
                    style={{
                      borderColor: isSelected ? 'var(--tier-evidence)' : 'var(--border-subtle)',
                      borderWidth: isSelected ? 2 : 1,
                      backgroundColor: isSelected ? 'var(--tier-evidence-soft)' : 'var(--bg-surface)',
                    }}
                  >
                    <div className="flex items-center justify-between gap-2 text-[13.5px]">
                      <span className="truncate font-semibold" style={{ color: 'var(--tier-evidence)' }}>
                        {src.venue} · {src.pub_year}
                      </span>
                      <span style={{ color: 'var(--text-muted)' }}>{src.design_label}</span>
                    </div>

                    <h3 className="text-[17px] font-bold leading-snug">{src.title}</h3>

                    <p className="line-clamp-2 text-[15px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                      {src.key_results || src.abstract_summary}
                    </p>

                    {src.linked_variables.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {src.linked_variables.slice(0, 3).map((v) => (
                          <button
                            key={v.id}
                            onClick={(e) => {
                              e.stopPropagation();
                              onJumpToCausal(v.id);
                            }}
                            className="inline-flex cursor-pointer items-center gap-1 rounded-lg px-2.5 py-0.5 text-[13px] font-medium"
                            style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}
                          >
                            <GitFork className="h-3 w-3" />
                            {v.name}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* RIGHT: INTEGRATED INLINE READER PANE (NO FLOATING POPUP!) */}
          {selectedSourceId && (
            <aside className="md:col-span-4">
              <div className="surface-card sticky top-[88px] flex max-h-[calc(100vh-110px)] flex-col overflow-hidden">
                <div className="flex items-start justify-between gap-3 border-b px-5 py-4" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 text-[13.5px] font-semibold" style={{ color: 'var(--tier-evidence)' }}>
                      <BookOpen className="h-4 w-4" />
                      文献精读与上下游关联
                    </div>
                  </div>
                  <button
                    onClick={() => setSelectedSourceId(null)}
                    className="flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg"
                    style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>

                <div className="flex-1 space-y-5 overflow-y-auto px-5 py-5">
                  {detailLoading && (
                    <div className="flex items-center justify-center py-12">
                      <Loader2 className="h-6 w-6 animate-spin" style={{ color: 'var(--tier-evidence)' }} />
                    </div>
                  )}

                  {!detailLoading && sourceDetail && (
                    <>
                      <div className="space-y-2">
                        <h3 className="text-[19px] font-bold leading-snug">{sourceDetail.title}</h3>
                        <div className="flex flex-wrap items-center gap-2 text-[14px]" style={{ color: 'var(--text-muted)' }}>
                          <span>{sourceDetail.authors.slice(0, 3).join('、')}</span>
                          <span>· {sourceDetail.venue} ({sourceDetail.pub_year})</span>
                        </div>
                        <div className="flex items-center justify-between pt-1">
                          <div className="flex items-center gap-1">
                            {Array.from({ length: 5 }).map((_, i) => (
                              <Star
                                key={i}
                                className="h-4 w-4"
                                fill={i < sourceDetail.rigor_stars ? 'var(--tier-charter)' : 'none'}
                                style={{ color: i < sourceDetail.rigor_stars ? 'var(--tier-charter)' : 'var(--border-strong)' }}
                              />
                            ))}
                            <span className="ml-1.5 text-[13.5px]" style={{ color: 'var(--text-muted)' }}>
                              {sourceDetail.design_label}
                            </span>
                          </div>
                          {sourceDetail.url && (
                            <a
                              href={sourceDetail.url}
                              target="_blank"
                              rel="noreferrer"
                              className="inline-flex items-center gap-1 text-[14px] font-semibold hover:underline"
                              style={{ color: 'var(--tier-evidence)' }}
                            >
                              原文链接 <ExternalLink className="h-3.5 w-3.5" />
                            </a>
                          )}
                        </div>
                      </div>

                      {/* Key Findings & Limitations */}
                      {sourceDetail.key_results && (
                        <div className="rounded-2xl p-4 text-[15px] leading-relaxed" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                          <div className="mb-1 text-[13.5px] font-bold" style={{ color: 'var(--tier-causal)' }}>
                            核心发现
                          </div>
                          {sourceDetail.key_results}
                        </div>
                      )}

                      {sourceDetail.limitations[0] && (
                        <div className="rounded-2xl p-4 text-[15px] leading-relaxed" style={{ backgroundColor: 'var(--tier-charter-soft)' }}>
                          <div className="mb-1 text-[13.5px] font-bold" style={{ color: 'var(--tier-charter)' }}>
                            研究局限
                          </div>
                          {sourceDetail.limitations[0]}
                        </div>
                      )}

                      {/* Spatial Links to Causal Graph */}
                      {sourceDetail.linked_variables.length > 0 && (
                        <div className="space-y-2">
                          <div className="text-[14px] font-bold" style={{ color: 'var(--text-secondary)' }}>
                            支撑的因果因素
                          </div>
                          <div className="flex flex-wrap gap-2">
                            {sourceDetail.linked_variables.map((v) => (
                              <button
                                key={v.id}
                                onClick={() => onJumpToCausal(v.id)}
                                className="inline-flex cursor-pointer items-center gap-1 rounded-xl px-3 py-1 text-[14px] font-medium"
                                style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}
                              >
                                <GitFork className="h-3.5 w-3.5" />
                                {v.name}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Temporal Citation Links (References & Cited By) */}
                      {(sourceDetail.references.length > 0 || sourceDetail.cited_by.length > 0) && (
                        <div className="space-y-2.5 border-t pt-4" style={{ borderColor: 'var(--border-subtle)' }}>
                          <div className="text-[14px] font-bold" style={{ color: 'var(--text-secondary)' }}>
                            引证前后脉络
                          </div>
                          {sourceDetail.references.map((r) => (
                            <button
                              key={r.id}
                              onClick={() => setSelectedSourceId(r.id)}
                              className="w-full cursor-pointer rounded-xl px-3 py-2 text-left text-[14px] hover:underline"
                              style={{ backgroundColor: 'var(--bg-subtle)' }}
                            >
                              <span className="font-semibold" style={{ color: 'var(--tier-evidence)' }}>
                                参考早期 ({r.year})：
                              </span>
                              {r.title}
                            </button>
                          ))}
                          {sourceDetail.cited_by.map((r) => (
                            <button
                              key={r.id}
                              onClick={() => setSelectedSourceId(r.id)}
                              className="w-full cursor-pointer rounded-xl px-3 py-2 text-left text-[14px] hover:underline"
                              style={{ backgroundColor: 'var(--bg-subtle)' }}
                            >
                              <span className="font-semibold" style={{ color: 'var(--tier-causal)' }}>
                                后续引用 ({r.year})：
                              </span>
                              {r.title}
                            </button>
                          ))}
                        </div>
                      )}

                      {/* Structured Verbatim Passages */}
                      {sourceDetail.sections.length > 0 && (
                        <div className="space-y-3 border-t pt-4" style={{ borderColor: 'var(--border-subtle)' }}>
                          <div className="flex items-center justify-between">
                            <span className="text-[14px] font-bold" style={{ color: 'var(--text-secondary)' }}>
                              原文摘录
                            </span>
                            <select
                              value={activeSectionFilter}
                              onChange={(e) => setActiveSectionFilter(e.target.value)}
                              className="cursor-pointer rounded-lg border px-2.5 py-1 text-[13.5px]"
                              style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-subtle)' }}
                            >
                              <option value="ALL">全部章节</option>
                              {Array.from(new Set(sourceDetail.sections.map((s) => s.role_label))).map((lbl) => (
                                <option key={lbl} value={lbl}>
                                  {lbl}
                                </option>
                              ))}
                            </select>
                          </div>
                          {sourceDetail.sections
                            .filter((s) => activeSectionFilter === 'ALL' || s.role_label === activeSectionFilter)
                            .slice(0, 6)
                            .map((sec, idx) => (
                              <div key={idx} className="rounded-xl border p-3.5" style={{ borderColor: 'var(--border-subtle)' }}>
                                <div className="mb-1 text-[13.5px] font-semibold" style={{ color: 'var(--tier-evidence)' }}>
                                  {sec.role_label}
                                </div>
                                <p className="text-[14.5px] leading-[1.72]" style={{ color: 'var(--text-secondary)' }}>
                                  {sec.text}
                                </p>
                              </div>
                            ))}
                        </div>
                      )}
                    </>
                  )}
                </div>
              </div>
            </aside>
          )}
        </div>
      )}

      {/* MODE 2: CHRONOLOGICAL CITATION RIVER */}
      {!searchResult && mode === 'timeline' && (
        <div className="space-y-5">
          <div className="surface-card p-6">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-[19px] font-bold">文献发表与引证脉络</h2>
                <p className="text-[14.5px]" style={{ color: 'var(--text-muted)' }}>
                  沿年份查看研究如何一步步演进，点击任意节点即可点亮前后引用关系
                </p>
              </div>
              <div className="flex items-center gap-4 text-[14px]" style={{ color: 'var(--text-secondary)' }}>
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: 'var(--tier-evidence)' }} />
                  参考的早期文献
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: 'var(--tier-causal)' }} />
                  后续引证文献
                </span>
              </div>
            </div>

            <div className="overflow-x-auto">
              <svg viewBox={`0 0 ${timelineLayout.svgW} ${timelineLayout.svgH}`} className="mx-auto block min-w-[900px] w-full">
                {timelineLayout.yearTicks.map((yr) => {
                  const x =
                    timelineLayout.padX +
                    ((yr - timelineLayout.minY) / timelineLayout.spanY) *
                      (timelineLayout.svgW - timelineLayout.padX * 2);
                  return (
                    <g key={yr}>
                      <line
                        x1={x}
                        y1={30}
                        x2={x}
                        y2={timelineLayout.svgH - timelineLayout.padBottom + 8}
                        stroke="var(--border-subtle)"
                        strokeDasharray="4 4"
                      />
                      <text
                        x={x}
                        y={timelineLayout.svgH - 22}
                        textAnchor="middle"
                        fontSize={15}
                        fontWeight={700}
                        fill="var(--text-secondary)"
                      >
                        {yr}
                      </text>
                    </g>
                  );
                })}
                <line
                  x1={timelineLayout.padX - 30}
                  y1={timelineLayout.svgH - timelineLayout.padBottom + 8}
                  x2={timelineLayout.svgW - timelineLayout.padX + 30}
                  y2={timelineLayout.svgH - timelineLayout.padBottom + 8}
                  stroke="var(--border-strong)"
                  strokeWidth={1.5}
                />

                {timelineLayout.arcs.map((arc, idx) => {
                  const isOut = activeRiverId === arc.citing;
                  const isIn = activeRiverId === arc.cited;
                  const active = isOut || isIn;
                  return (
                    <path
                      key={idx}
                      d={arc.path}
                      fill="none"
                      stroke={isOut ? 'var(--tier-evidence)' : isIn ? 'var(--tier-causal)' : 'var(--border-strong)'}
                      strokeWidth={active ? 2.8 : 1.3}
                      strokeOpacity={active ? 0.9 : 0.2}
                      className={active ? 'causal-flow-active' : undefined}
                    />
                  );
                })}

                {Array.from(timelineLayout.pos.values()).map(({ x, y, r, src, labelAbove }) => {
                  const selected = activeRiverId === src.id;
                  const isRef = Boolean(activeRiverId && timelineLayout.arcs.some((a) => a.citing === activeRiverId && a.cited === src.id));
                  const isCitedBy = Boolean(activeRiverId && timelineLayout.arcs.some((a) => a.cited === activeRiverId && a.citing === src.id));
                  const dimmed = Boolean(activeRiverId && !selected && !isRef && !isCitedBy);
                  const author = src.authors[0]?.split(' ').slice(-1)[0] || '研究';
                  const showLabel = data.sources.length <= 12 || selected || isRef || isCitedBy;

                  return (
                    <g
                      key={src.id}
                      transform={`translate(${x}, ${y})`}
                      onMouseEnter={() => setHoveredPaperId(src.id)}
                      onMouseLeave={() => setHoveredPaperId(null)}
                      onClick={() => setSelectedSourceId(src.id)}
                      style={{ cursor: 'pointer', opacity: dimmed ? 0.25 : 1, transition: 'opacity 180ms ease' }}
                    >
                      <circle
                        r={r}
                        fill={selected ? 'var(--tier-evidence)' : isCitedBy ? 'var(--tier-causal)' : isRef ? 'var(--tier-hypothesis)' : 'var(--bg-surface)'}
                        stroke={isCitedBy ? 'var(--tier-causal)' : 'var(--tier-evidence)'}
                        strokeWidth={2.3}
                      />
                      <text
                        y={4.5}
                        textAnchor="middle"
                        fontSize={12}
                        fontWeight={700}
                        fill={selected || isCitedBy || isRef ? '#ffffff' : 'var(--tier-evidence)'}
                      >
                        {src.pub_year.toString().slice(2)}
                      </text>
                      {showLabel && (
                        <text
                          y={labelAbove ? -(r + 10) : r + 18}
                          textAnchor="middle"
                          fontSize={13.5}
                          fontWeight={600}
                          fill="var(--text-primary)"
                        >
                          {author} ({src.pub_year})
                        </text>
                      )}
                    </g>
                  );
                })}
              </svg>
            </div>
          </div>

          {focusedRiverSource && (
            <div className="surface-card flex flex-wrap items-center justify-between gap-4 p-6">
              <div className="min-w-0 flex-1 space-y-1.5">
                <div className="text-[14px] font-semibold" style={{ color: 'var(--tier-evidence)' }}>
                  {focusedRiverSource.venue} · {focusedRiverSource.pub_year} · {focusedRiverSource.authors.slice(0, 3).join('、')}
                </div>
                <h3 className="text-[19px] font-bold">{focusedRiverSource.title}</h3>
                <p className="text-[15.5px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                  {focusedRiverSource.key_results || focusedRiverSource.abstract_summary}
                </p>
              </div>
              <button
                onClick={() => {
                  setSelectedSourceId(focusedRiverSource.id);
                  setMode('topics');
                }}
                className="shrink-0 cursor-pointer rounded-xl px-5 py-2.5 text-[15px] font-semibold text-white"
                style={{ backgroundColor: 'var(--tier-evidence)' }}
              >
                展开全文精读
              </button>
            </div>
          )}
        </div>
      )}

      {/* MODE 3: DATASETS */}
      {!searchResult && mode === 'datasets' && (
        <div className="grid gap-5 md:grid-cols-2">
          {data.datasets.map((ds) => (
            <div key={ds.id} className="surface-card space-y-3.5 p-6">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <span
                    className="rounded-full px-3 py-0.5 text-[13.5px] font-semibold"
                    style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}
                  >
                    {ds.kind_label}
                  </span>
                  <h3 className="mt-2 text-[19px] font-bold">{ds.name}</h3>
                </div>
                {ds.row_count !== null && (
                  <div className="text-right">
                    <div className="text-[20px] font-bold" style={{ color: 'var(--tier-evidence)' }}>
                      {ds.row_count.toLocaleString()}
                    </div>
                    <div className="text-[13.5px]" style={{ color: 'var(--text-muted)' }}>
                      条记录
                    </div>
                  </div>
                )}
              </div>
              <p className="text-[15.5px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                {ds.description}
              </p>
              <div className="flex flex-wrap gap-2">
                {ds.columns.map((col) => (
                  <span
                    key={col}
                    className="rounded-lg px-2.5 py-1 text-[13.5px]"
                    style={{ backgroundColor: 'var(--bg-subtle)' }}
                  >
                    {col}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
