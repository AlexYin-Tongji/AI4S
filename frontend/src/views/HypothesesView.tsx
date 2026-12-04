import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  GitFork,
  Lightbulb,
  Lock,
  ShieldCheck,
  Swords,
} from 'lucide-react';
import { api } from '../api/client';
import type { ResearchQuestionView } from '../types/api';

interface HypothesesViewProps {
  projectId: string;
  questions: ResearchQuestionView[];
  focusQuestionId?: string | null;
  onRefresh: () => void;
  onJumpToCausal: (nodeId?: string) => void;
  onJumpToSource: (sourceId: string) => void;
}

const TAX_COLORS: Record<string, { bg: string; text: string }> = {
  rose: { bg: 'var(--accent-rose-soft)', text: 'var(--accent-rose)' },
  amber: { bg: 'var(--tier-charter-soft)', text: 'var(--tier-charter)' },
  teal: { bg: 'var(--tier-causal-soft)', text: 'var(--tier-causal)' },
  violet: { bg: 'var(--tier-hypothesis-soft)', text: 'var(--tier-hypothesis)' },
  indigo: { bg: 'var(--tier-hypothesis-soft)', text: 'var(--tier-hypothesis)' },
  blue: { bg: 'var(--tier-evidence-soft)', text: 'var(--tier-evidence)' },
};

export function HypothesesView({
  projectId,
  questions,
  focusQuestionId,
  onRefresh,
  onJumpToCausal,
  onJumpToSource,
}: HypothesesViewProps) {
  const [activeQId, setActiveQId] = useState<string>(focusQuestionId || questions[0]?.id || '');
  const [expandedHyps, setExpandedHyps] = useState<Record<string, boolean>>({});
  const [debatesOpen, setDebatesOpen] = useState(false);
  const [lockingId, setLockingId] = useState<string | null>(null);
  const [toast, setToast] = useState('');

  useEffect(() => {
    if (focusQuestionId && questions.some((q) => q.id === focusQuestionId)) {
      setActiveQId(focusQuestionId);
    } else if (!questions.some((q) => q.id === activeQId) && questions[0]) {
      setActiveQId(questions[0].id);
    }
  }, [focusQuestionId, questions, activeQId]);

  const activeQ = questions.find((q) => q.id === activeQId) || questions[0] || null;

  const handlePreregister = async (hypothesisId: string) => {
    setLockingId(hypothesisId);
    try {
      await api.preregisterHypothesis(projectId, hypothesisId);
      setToast('已锁定该研究方案！');
      onRefresh();
      setTimeout(() => setToast(''), 3000);
    } catch (e) {
      setToast(e instanceof Error ? e.message : '操作失败');
    } finally {
      setLockingId(null);
    }
  };

  if (questions.length === 0) {
    return (
      <div className="mx-auto max-w-2xl px-6 py-24 text-center">
        <Lightbulb className="mx-auto mb-4 h-11 w-11" style={{ color: 'var(--tier-hypothesis)' }} />
        <h2 className="text-[22px] font-bold">当前课题还没有待解科学问题</h2>
        <p className="mt-2 text-[16px]" style={{ color: 'var(--text-muted)' }}>
          完成完整研究构建后，系统会自动提炼出值得深入验证的核心问题与候选方案。
        </p>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-[1320px] px-6 py-8">
      {toast && (
        <motion.div
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          className="fixed right-6 top-24 z-50 flex items-center gap-2 rounded-2xl px-5 py-3 text-[15px] font-semibold text-white shadow-xl"
          style={{ backgroundColor: 'var(--tier-causal)' }}
        >
          <CheckCircle2 className="h-5 w-5" />
          {toast}
        </motion.div>
      )}

      <div className="grid gap-7 md:grid-cols-12">
        {/* LEFT: Calm Slim Question List */}
        <aside className="space-y-3 md:col-span-4">
          <div className="px-1 pb-1">
            <h1 className="text-[20px] font-bold">待解核心问题（{questions.length}）</h1>
            <p className="mt-1 text-[14.5px]" style={{ color: 'var(--text-muted)' }}>
              点击任意问题，查看不同解释方案与验证标准
            </p>
          </div>

          <div className="space-y-2.5">
            {questions.map((q) => {
              const selected = activeQ?.id === q.id;
              const tc = TAX_COLORS[q.taxonomy_color] || TAX_COLORS.blue;
              return (
                <button
                  key={q.id}
                  onClick={() => {
                    setActiveQId(q.id);
                    setDebatesOpen(false);
                  }}
                  className="surface-card w-full cursor-pointer p-4 text-left transition-all"
                  style={{
                    borderColor: selected ? 'var(--tier-hypothesis)' : 'var(--border-subtle)',
                    borderWidth: selected ? 2 : 1,
                    backgroundColor: selected ? 'var(--tier-hypothesis-soft)' : 'var(--bg-surface)',
                  }}
                >
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <span
                      className="rounded-lg px-2.5 py-0.5 text-[13.5px] font-semibold"
                      style={{ backgroundColor: tc.bg, color: tc.text }}
                    >
                      {q.taxonomy_label}
                    </span>
                    <span className="text-[13.5px]" style={{ color: 'var(--text-muted)' }}>
                      {q.hypotheses.length} 个方案
                    </span>
                  </div>
                  <div className="line-clamp-2 text-[16px] font-bold leading-snug" style={{ color: 'var(--text-primary)' }}>
                    {q.title}
                  </div>
                </button>
              );
            })}
          </div>
        </aside>

        {/* RIGHT: Clean Editorial Question & Competing Hypotheses Stage */}
        {activeQ && (
          <div className="space-y-6 md:col-span-8">
            {/* Focused Question Header */}
            <section className="surface-card space-y-4 p-7">
              <div className="flex flex-wrap items-center gap-2.5">
                <span
                  className="rounded-full px-3.5 py-1 text-[14px] font-semibold"
                  style={{
                    backgroundColor: (TAX_COLORS[activeQ.taxonomy_color] || TAX_COLORS.blue).bg,
                    color: (TAX_COLORS[activeQ.taxonomy_color] || TAX_COLORS.blue).text,
                  }}
                >
                  {activeQ.taxonomy_label}
                </span>
                <span className="text-[14.5px]" style={{ color: 'var(--text-muted)' }}>
                  {activeQ.taxonomy_desc}
                </span>
              </div>

              <h2 className="text-[24px] font-bold leading-snug">{activeQ.title}</h2>
              <p className="text-[16.5px] leading-[1.78]" style={{ color: 'var(--text-primary)' }}>
                {activeQ.statement}
              </p>

              {/* Inline Spatial Links to Causal Graph */}
              {activeQ.related_variables.length > 0 && (
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <span className="text-[14px] font-medium" style={{ color: 'var(--text-muted)' }}>
                    关联因果因素：
                  </span>
                  {activeQ.related_variables.map((v) => (
                    <button
                      key={v.id}
                      onClick={() => onJumpToCausal(v.id)}
                      className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3 py-1 text-[14px] font-medium transition-opacity hover:opacity-80"
                      style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}
                    >
                      <GitFork className="h-3.5 w-3.5" />
                      {v.name}
                    </button>
                  ))}
                </div>
              )}
            </section>

            {/* Competing Hypotheses: Clean & Scannable */}
            <section className="space-y-4">
              <h3 className="text-[18px] font-bold">竞争解释方案（按综合胜出排序）</h3>

              {activeQ.hypotheses.map((h) => {
                const isWinner = h.rank === 1;
                const expanded = Boolean(expandedHyps[h.id]);
                return (
                  <div
                    key={h.id}
                    className="surface-card space-y-4 p-6"
                    style={{
                      borderColor: isWinner ? 'var(--tier-hypothesis-border)' : 'var(--border-subtle)',
                      borderWidth: isWinner ? 2 : 1,
                    }}
                  >
                    {/* Header Row */}
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div className="min-w-0 flex-1 space-y-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className="rounded-full px-3 py-0.5 text-[13.5px] font-bold"
                            style={{
                              backgroundColor: isWinner ? 'var(--tier-hypothesis)' : 'var(--bg-subtle)',
                              color: isWinner ? '#ffffff' : 'var(--text-secondary)',
                            }}
                          >
                            {h.strength_label}
                          </span>
                          <span
                            className="rounded-full px-3 py-0.5 text-[13.5px] font-medium"
                            style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
                          >
                            {h.role_label}
                          </span>
                          {h.preregistered && (
                            <span
                              className="inline-flex items-center gap-1 rounded-full px-3 py-0.5 text-[13.5px] font-semibold"
                              style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}
                            >
                              <Lock className="h-3.5 w-3.5" /> 已锁定方案
                            </span>
                          )}
                        </div>
                        <h4 className="text-[19px] font-bold leading-snug">{h.title}</h4>
                      </div>

                      {!h.preregistered && (
                        <button
                          onClick={() => handlePreregister(h.id)}
                          disabled={lockingId === h.id}
                          className="shrink-0 cursor-pointer rounded-xl border px-4 py-2 text-[14.5px] font-semibold transition-colors hover:opacity-85 disabled:opacity-50"
                          style={{
                            borderColor: 'var(--tier-causal)',
                            backgroundColor: 'var(--tier-causal-soft)',
                            color: 'var(--tier-causal)',
                          }}
                        >
                          {lockingId === h.id ? '锁定中…' : '锁定为验证方案'}
                        </button>
                      )}
                    </div>

                    {/* Core Mechanism */}
                    <p className="text-[16px] leading-[1.75]" style={{ color: 'var(--text-primary)' }}>
                      {h.mechanism}
                    </p>

                    {/* Single Crisp Verification Line */}
                    <div
                      className="rounded-2xl px-4 py-3 text-[15px] leading-relaxed"
                      style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-primary)' }}
                    >
                      <span className="font-bold" style={{ color: 'var(--accent-rose)' }}>
                        推翻标准：
                      </span>
                      {h.falsifiable_criteria}
                    </div>

                    {/* Clean Toggle for Secondary Details */}
                    <div className="flex items-center justify-between pt-1">
                      <button
                        onClick={() => setExpandedHyps((p) => ({ ...p, [h.id]: !p[h.id] }))}
                        className="inline-flex cursor-pointer items-center gap-1.5 text-[14.5px] font-semibold"
                        style={{ color: 'var(--tier-evidence)' }}
                      >
                        {expanded ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                        {expanded ? '收起细节' : '展开依据文献、实验控制与图谱改动'}
                      </button>

                      {h.treatment_id && (
                        <button
                          onClick={() => onJumpToCausal(h.treatment_id || undefined)}
                          className="cursor-pointer text-[14.5px] font-medium hover:underline"
                          style={{ color: 'var(--tier-causal)' }}
                        >
                          在因果图谱中定位 →
                        </button>
                      )}
                    </div>

                    {/* Collapsible Secondary Details */}
                    {expanded && (
                      <div className="space-y-3 border-t pt-4 text-[15px]" style={{ borderColor: 'var(--border-subtle)' }}>
                        {h.patch_summary && (
                          <div>
                            <span className="font-semibold" style={{ color: 'var(--tier-causal)' }}>
                              对因果图谱的建议（{h.patch_label}）：
                            </span>
                            <span style={{ color: 'var(--text-secondary)' }}>{h.patch_summary}</span>
                          </div>
                        )}
                        {h.must_control.length > 0 && (
                          <div className="flex items-center gap-2" style={{ color: 'var(--tier-charter)' }}>
                            <ShieldCheck className="h-4 w-4 shrink-0" />
                            <span>验证实验需控制：{h.must_control.join('、')}</span>
                          </div>
                        )}
                        {h.critiques[0]?.summary && (
                          <div style={{ color: 'var(--text-secondary)' }}>
                            <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                              评审意见：
                            </span>
                            {h.critiques[0].summary}
                          </div>
                        )}
                        {h.evidence_papers.length > 0 && (
                          <div className="flex flex-wrap items-center gap-2 pt-1">
                            <span className="flex items-center gap-1 text-[14px]" style={{ color: 'var(--text-muted)' }}>
                              <BookOpen className="h-4 w-4" /> 依据文献：
                            </span>
                            {h.evidence_papers.map((p) => (
                              <button
                                key={p.id}
                                onClick={() => onJumpToSource(p.id)}
                                className="cursor-pointer rounded-xl px-3 py-1 text-[14px] font-medium hover:underline"
                                style={{ backgroundColor: 'var(--tier-evidence-soft)', color: 'var(--tier-evidence)' }}
                              >
                                {p.title.slice(0, 26)}…（{p.year}）
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </section>

            {/* Collapsible Pairwise Debate Summary */}
            {activeQ.debates.length > 0 && (
              <section className="surface-card overflow-hidden">
                <button
                  onClick={() => setDebatesOpen((o) => !o)}
                  className="flex w-full cursor-pointer items-center justify-between px-6 py-4 text-left"
                >
                  <div className="flex items-center gap-2.5">
                    <Swords className="h-5 w-5" style={{ color: 'var(--tier-hypothesis)' }} />
                    <span className="text-[17px] font-bold">查看方案对比辩论记录（{activeQ.debates.length} 场）</span>
                  </div>
                  {debatesOpen ? <ChevronUp className="h-5 w-5" /> : <ChevronDown className="h-5 w-5" />}
                </button>

                {debatesOpen && (
                  <div className="space-y-3 border-t px-6 py-5" style={{ borderColor: 'var(--border-subtle)' }}>
                    {activeQ.debates.map((d) => {
                      const aWon = d.winner_id === d.side_a_id;
                      return (
                        <div key={d.id} className="rounded-2xl p-4" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                          <div className="flex flex-wrap items-center gap-2 text-[15px] font-bold">
                            <span style={{ color: aWon ? 'var(--tier-causal)' : 'var(--text-muted)' }}>
                              {aWon ? '★ ' : ''}
                              {d.side_a_title}
                            </span>
                            <span className="text-[13.5px] font-normal" style={{ color: 'var(--text-muted)' }}>
                              对比
                            </span>
                            <span style={{ color: !aWon ? 'var(--tier-causal)' : 'var(--text-muted)' }}>
                              {!aWon ? '★ ' : ''}
                              {d.side_b_title}
                            </span>
                            <span
                              className="ml-auto rounded-full px-2.5 py-0.5 text-[13px] font-semibold"
                              style={{ backgroundColor: 'var(--bg-surface)', color: 'var(--tier-hypothesis)' }}
                            >
                              {d.margin_label}
                            </span>
                          </div>
                          <p className="mt-2 text-[15px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                            {d.reasoning}
                          </p>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
