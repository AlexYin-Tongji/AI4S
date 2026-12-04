import { useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Compass,
  FileCheck2,
  GitFork,
  Lightbulb,
  Loader2,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import { api } from '../api/client';
import type { ExecutiveBrief, ProjectOverview, ViewTab } from '../types/api';

interface OverviewViewProps {
  projectId: string;
  overview: ProjectOverview;
  onJumpToView: (tab: ViewTab) => void;
  onBriefUpdated: (brief: ExecutiveBrief) => void;
}

export function OverviewView({
  projectId,
  overview,
  onJumpToView,
  onBriefUpdated,
}: OverviewViewProps) {
  const [refreshing, setRefreshing] = useState(false);
  const brief = overview.brief;

  const handleRefreshBrief = async () => {
    setRefreshing(true);
    try {
      const res = await api.refreshBrief(projectId);
      onBriefUpdated(res.brief);
    } finally {
      setRefreshing(false);
    }
  };

  const layerCards: {
    key: 'evidence' | 'causal' | 'hypothesis' | 'charter';
    step: string;
    title: string;
    countLabel: string;
    note: string;
    tab: ViewTab;
    icon: typeof BookOpen;
    color: string;
    soft: string;
    border: string;
  }[] = [
    {
      key: 'evidence',
      step: '01 证据底座',
      title: '文献脉络',
      countLabel: `${overview.counts.sources} 篇文献`,
      note: brief.layer_notes.evidence,
      tab: 'evidence',
      icon: BookOpen,
      color: 'var(--tier-evidence)',
      soft: 'var(--tier-evidence-soft)',
      border: 'var(--tier-evidence-border)',
    },
    {
      key: 'causal',
      step: '02 关系骨架',
      title: '因果图谱',
      countLabel: `${overview.counts.variables} 因素 · ${overview.counts.relations} 关系`,
      note: brief.layer_notes.causal,
      tab: 'causal',
      icon: GitFork,
      color: 'var(--tier-causal)',
      soft: 'var(--tier-causal-soft)',
      border: 'var(--tier-causal-border)',
    },
    {
      key: 'hypothesis',
      step: '03 探索前沿',
      title: '核心问题与猜想',
      countLabel: `${overview.counts.questions} 问题 · ${overview.counts.hypotheses} 猜想`,
      note: brief.layer_notes.hypothesis,
      tab: 'hypotheses',
      icon: Lightbulb,
      color: 'var(--tier-hypothesis)',
      soft: 'var(--tier-hypothesis-soft)',
      border: 'var(--tier-hypothesis-border)',
    },
    {
      key: 'charter',
      step: '04 统一口径',
      title: '演化与研究规范',
      countLabel: `${overview.counts.symbols} 项标准术语`,
      note: brief.layer_notes.charter,
      tab: 'evolution',
      icon: FileCheck2,
      color: 'var(--tier-charter)',
      soft: 'var(--tier-charter-soft)',
      border: 'var(--tier-charter-border)',
    },
  ];

  return (
    <div className="mx-auto max-w-[1160px] space-y-8 px-6 py-9">
      {/* 1. Hero Executive Summary Card */}
      <section className="surface-card relative overflow-hidden p-8 md:p-9">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <span
              className="inline-flex items-center gap-1.5 rounded-full px-3.5 py-1 text-[14px] font-semibold"
              style={{ backgroundColor: 'var(--tier-evidence-soft)', color: 'var(--tier-evidence)' }}
            >
              <Sparkles className="h-4 w-4" />
              {brief.generated_by === 'llm' ? 'AI 知识库精炼概述' : '知识库核心概述'}
            </span>
            <span className="text-[14px]" style={{ color: 'var(--text-muted)' }}>
              {overview.paradigm_label}
            </span>
          </div>

          <button
            onClick={handleRefreshBrief}
            disabled={refreshing}
            className="flex cursor-pointer items-center gap-2 rounded-xl border px-4 py-2 text-[14.5px] font-medium transition-colors hover:opacity-85 disabled:opacity-50"
            style={{
              backgroundColor: 'var(--bg-subtle)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            {refreshing ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}
            {refreshing ? '正在用 AI 提炼…' : '用 AI 刷新概述'}
          </button>
        </div>

        <h1 className="mt-5 text-[28px] font-bold leading-snug md:text-[32px]" style={{ color: 'var(--text-primary)' }}>
          {overview.title}
        </h1>

        {/* One-liner Highlight */}
        <div
          className="mt-5 rounded-2xl border-l-4 px-5 py-4 text-[17.5px] font-semibold leading-relaxed"
          style={{
            backgroundColor: 'var(--tier-evidence-soft)',
            borderLeftColor: 'var(--tier-evidence)',
            color: 'var(--text-primary)',
          }}
        >
          {brief.one_liner}
        </div>

        {/* Concise Plain Summary */}
        <p className="mt-5 text-[16.5px] leading-[1.82]" style={{ color: 'var(--text-secondary)' }}>
          {brief.executive_summary}
        </p>

        {/* Recommended Next Step */}
        <div
          className="mt-6 flex flex-wrap items-center justify-between gap-4 rounded-2xl px-5 py-4"
          style={{ backgroundColor: 'var(--bg-subtle)' }}
        >
          <div className="flex items-start gap-3">
            <Compass className="mt-0.5 h-5 w-5 shrink-0" style={{ color: 'var(--tier-causal)' }} />
            <div className="text-[15.5px] leading-relaxed" style={{ color: 'var(--text-primary)' }}>
              <span className="font-bold" style={{ color: 'var(--tier-causal)' }}>
                下一步建议：
              </span>
              {brief.recommended_focus}
            </div>
          </div>
          <button
            onClick={() => onJumpToView('causal')}
            className="flex shrink-0 cursor-pointer items-center gap-1.5 rounded-xl px-4 py-2 text-[14.5px] font-semibold text-white transition-opacity hover:opacity-90"
            style={{ backgroundColor: 'var(--tier-causal)' }}
          >
            打开因果图谱
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </section>

      {/* 2. Two Crisp Columns: Core Consensus vs Key Open Tensions */}
      <section className="grid gap-6 md:grid-cols-2">
        <div className="surface-card space-y-4 p-7">
          <div className="flex items-center gap-2.5">
            <CheckCircle2 className="h-5 w-5" style={{ color: 'var(--tier-causal)' }} />
            <h2 className="text-[19px] font-bold">目前已经明确的共识</h2>
          </div>
          <ul className="space-y-3.5">
            {brief.key_consensus.length > 0 ? (
              brief.key_consensus.map((item, idx) => (
                <li
                  key={idx}
                  className="flex items-start gap-3 text-[16px] leading-[1.72]"
                  style={{ color: 'var(--text-primary)' }}
                >
                  <span
                    className="mt-2.5 h-2 w-2 shrink-0 rounded-full"
                    style={{ backgroundColor: 'var(--tier-causal)' }}
                  />
                  <span>{item}</span>
                </li>
              ))
            ) : (
              <li className="text-[15.5px]" style={{ color: 'var(--text-muted)' }}>
                暂无汇总共识，可先导入或检索文献。
              </li>
            )}
          </ul>
        </div>

        <div className="surface-card space-y-4 p-7">
          <div className="flex items-center gap-2.5">
            <AlertCircle className="h-5 w-5" style={{ color: 'var(--accent-rose)' }} />
            <h2 className="text-[19px] font-bold">尚未解决的分歧与空白</h2>
          </div>
          <ul className="space-y-3.5">
            {brief.key_tensions.length > 0 ? (
              brief.key_tensions.map((item, idx) => (
                <li
                  key={idx}
                  className="flex items-start gap-3 text-[16px] leading-[1.72]"
                  style={{ color: 'var(--text-primary)' }}
                >
                  <span
                    className="mt-2.5 h-2 w-2 shrink-0 rounded-full"
                    style={{ backgroundColor: 'var(--accent-rose)' }}
                  />
                  <span>{item}</span>
                </li>
              ))
            ) : (
              <li className="text-[15.5px]" style={{ color: 'var(--text-muted)' }}>
                暂未发现明显分歧。
              </li>
            )}
          </ul>
        </div>
      </section>

      {/* 3. Four-Tier Spatial Progression Map (Clean Connected Flow) */}
      <section className="space-y-4">
        <div className="flex items-baseline justify-between">
          <h2 className="text-[19px] font-bold">知识库四层脉络</h2>
          <span className="text-[14.5px]" style={{ color: 'var(--text-muted)' }}>
            从底层文献出发，逐层凝练为因果图谱、待解问题与研究规范
          </span>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {layerCards.map((card) => {
            const Icon = card.icon;
            return (
              <button
                key={card.key}
                onClick={() => onJumpToView(card.tab)}
                className="surface-card group flex cursor-pointer flex-col justify-between p-6 text-left transition-all hover:-translate-y-1"
                style={{ borderTop: `4px solid ${card.color}` }}
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="text-[13.5px] font-semibold" style={{ color: card.color }}>
                      {card.step}
                    </span>
                    <div
                      className="flex h-9 w-9 items-center justify-center rounded-xl"
                      style={{ backgroundColor: card.soft, color: card.color }}
                    >
                      <Icon className="h-4 w-4" />
                    </div>
                  </div>
                  <h3 className="mt-3 text-[19px] font-bold">{card.title}</h3>
                  <div className="mt-1 text-[14.5px] font-semibold" style={{ color: card.color }}>
                    {card.countLabel}
                  </div>
                  <p className="mt-3 text-[15px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                    {card.note}
                  </p>
                </div>

                <div
                  className="mt-5 flex items-center gap-1 text-[14.5px] font-semibold transition-transform group-hover:translate-x-1"
                  style={{ color: card.color }}
                >
                  进入查看 <ArrowRight className="h-4 w-4" />
                </div>
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
}
