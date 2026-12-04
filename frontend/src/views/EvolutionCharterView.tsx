import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  GitFork,
  Lock,
  Search,
  Shield,
  ShieldCheck,
} from 'lucide-react';
import { api } from '../api/client';
import type { CharterData, MilestoneDiffData, TimelineData } from '../types/api';
import { MathSymbol } from '../components/MathSymbol';

interface EvolutionCharterViewProps {
  projectId: string;
  timeline: TimelineData;
  charter: CharterData;
  onRefresh: () => void;
  onJumpToCausal: (nodeId?: string) => void;
  onJumpToSource: (sourceId: string) => void;
}

export function EvolutionCharterView({
  projectId,
  timeline,
  charter,
  onRefresh,
  onJumpToCausal,
  onJumpToSource,
}: EvolutionCharterViewProps) {
  const [section, setSection] = useState<'timeline' | 'charter'>('timeline');
  const [fromId, setFromId] = useState('');
  const [toId, setToId] = useState('');
  const [diff, setDiff] = useState<MilestoneDiffData | null>(null);
  const [symFilter, setSymFilter] = useState('');
  const [locking, setLocking] = useState(false);
  const [toast, setToast] = useState('');

  useEffect(() => {
    if (timeline.milestones.length >= 2) {
      setFromId(timeline.milestones[0].id);
      setToId(timeline.milestones[timeline.milestones.length - 1].id);
    } else {
      setFromId('');
      setToId('');
      setDiff(null);
    }
  }, [timeline]);

  useEffect(() => {
    if (!fromId || !toId || fromId === toId) {
      setDiff(null);
      return;
    }
    api
      .getMilestoneDiff(projectId, fromId, toId)
      .then(setDiff)
      .catch(() => setDiff(null));
  }, [projectId, fromId, toId]);

  const handleLockCharter = async () => {
    setLocking(true);
    try {
      await api.lockCharter(projectId);
      setToast('研究规范已批准锁定！');
      onRefresh();
      setTimeout(() => setToast(''), 3000);
    } catch (e) {
      setToast(e instanceof Error ? e.message : '锁定失败');
    } finally {
      setLocking(false);
    }
  };

  const filteredSymbols = (charter.symbols || []).filter((s) => {
    const q = symFilter.trim().toLowerCase();
    if (!q) return true;
    return (
      s.name.toLowerCase().includes(q) ||
      s.definition.toLowerCase().includes(q) ||
      s.aliases.some((a) => a.toLowerCase().includes(q))
    );
  });

  return (
    <div className="mx-auto max-w-[1160px] space-y-6 px-6 py-8">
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

      {/* Clean Centered Segmented Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-[24px] font-bold">
            {section === 'timeline' ? '知识演化时间轴' : '研究规范与术语'}
          </h1>
          <p className="mt-1 text-[15px]" style={{ color: 'var(--text-muted)' }}>
            {section === 'timeline'
              ? '按时间顺序看清知识库如何从零生长、每轮新发现了什么'
              : '统一核心术语、适用边界与不可违背的底线准则'}
          </p>
        </div>

        <div className="flex gap-1 rounded-2xl p-1" style={{ backgroundColor: 'var(--bg-subtle)' }}>
          <button
            onClick={() => setSection('timeline')}
            className="flex cursor-pointer items-center gap-2 rounded-xl px-5 py-2 text-[15px] font-semibold transition-all"
            style={{
              backgroundColor: section === 'timeline' ? 'var(--bg-surface)' : 'transparent',
              color: section === 'timeline' ? 'var(--text-primary)' : 'var(--text-secondary)',
              boxShadow: section === 'timeline' ? '0 2px 6px rgba(15, 23, 42, 0.08)' : 'none',
            }}
          >
            <Clock className="h-4 w-4" style={{ color: section === 'timeline' ? 'var(--tier-charter)' : 'var(--text-muted)' }} />
            演化时间轴
          </button>
          <button
            onClick={() => setSection('charter')}
            className="flex cursor-pointer items-center gap-2 rounded-xl px-5 py-2 text-[15px] font-semibold transition-all"
            style={{
              backgroundColor: section === 'charter' ? 'var(--bg-surface)' : 'transparent',
              color: section === 'charter' ? 'var(--text-primary)' : 'var(--text-secondary)',
              boxShadow: section === 'charter' ? '0 2px 6px rgba(15, 23, 42, 0.08)' : 'none',
            }}
          >
            <Shield className="h-4 w-4" style={{ color: section === 'charter' ? 'var(--tier-charter)' : 'var(--text-muted)' }} />
            研究规范
          </button>
        </div>
      </div>

      {/* SECTION A: SIMPLE NARRATIVE EVOLUTION TIMELINE */}
      {section === 'timeline' && (
        <div className="space-y-8">
          {/* 1. Research Rounds Story Timeline */}
          {timeline.research_rounds.length > 0 && (
            <section className="surface-card p-7">
              <h2 className="mb-6 text-[19px] font-bold">深度调研推进过程</h2>
              <div className="relative space-y-6 border-l-2 pl-7" style={{ borderColor: 'var(--tier-evidence-border)' }}>
                {timeline.research_rounds.map((r) => (
                  <div key={r.round_num} className="relative">
                    <span
                      className="absolute -left-[39px] top-1 flex h-6 w-6 items-center justify-center rounded-full text-[13px] font-bold text-white"
                      style={{ backgroundColor: 'var(--tier-evidence)' }}
                    >
                      {r.round_num}
                    </span>
                    <div className="flex flex-wrap items-center gap-2.5">
                      <span className="text-[17px] font-bold">第 {r.round_num} 轮探索</span>
                      <span
                        className="rounded-full px-3 py-0.5 text-[13.5px] font-semibold"
                        style={{ backgroundColor: 'var(--tier-evidence-soft)', color: 'var(--tier-evidence)' }}
                      >
                        新增 {r.new_sources} 篇文献 · {r.new_claims} 条结论
                      </span>
                    </div>
                    <p className="mt-2 text-[15.5px] leading-relaxed" style={{ color: 'var(--text-primary)' }}>
                      <strong style={{ color: 'var(--text-secondary)' }}>探索重点：</strong>
                      {r.focus}
                    </p>
                    <p className="mt-1.5 text-[15.5px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                      <strong style={{ color: 'var(--tier-causal)' }}>关键收获：</strong>
                      {r.takeaway}
                    </p>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* 2. Milestone Snapshots */}
          <section className="surface-card space-y-5 p-7">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-[19px] font-bold">阶段成果快照（{timeline.milestones.length}）</h2>
              {timeline.integrity_verified && (
                <span
                  className="inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[13.5px] font-semibold"
                  style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}
                >
                  <ShieldCheck className="h-4 w-4" /> 历史记录完整可追溯
                </span>
              )}
            </div>

            {timeline.milestones.length > 0 ? (
              <div className="space-y-4">
                {timeline.milestones.map((m) => (
                  <div
                    key={m.id}
                    className="flex flex-wrap items-start justify-between gap-4 rounded-2xl border p-5"
                    style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)' }}
                  >
                    <div className="min-w-0 flex-1 space-y-1.5">
                      <div className="flex items-center gap-2.5">
                        <span
                          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-[13.5px] font-bold text-white"
                          style={{ backgroundColor: 'var(--tier-charter)' }}
                        >
                          {m.index}
                        </span>
                        <h3 className="text-[18px] font-bold">{m.label}</h3>
                      </div>
                      <p className="pl-9 text-[15.5px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                        {m.summary}
                      </p>
                    </div>

                    <div className="flex shrink-0 flex-wrap gap-2 pl-9 sm:pl-0">
                      <span className="rounded-xl px-3 py-1.5 text-[14px] font-semibold" style={{ backgroundColor: 'var(--bg-surface)' }}>
                        文献 {m.metrics.sources}
                        {m.deltas.sources > 0 && m.index > 1 && (
                          <span className="ml-1" style={{ color: 'var(--tier-evidence)' }}>
                            (+{m.deltas.sources})
                          </span>
                        )}
                      </span>
                      <span className="rounded-xl px-3 py-1.5 text-[14px] font-semibold" style={{ backgroundColor: 'var(--bg-surface)' }}>
                        因素 {m.metrics.variables}
                      </span>
                      <span className="rounded-xl px-3 py-1.5 text-[14px] font-semibold" style={{ backgroundColor: 'var(--bg-surface)' }}>
                        猜想 {m.metrics.hypotheses}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-[15.5px]" style={{ color: 'var(--text-muted)' }}>
                暂无封存的阶段里程碑。
              </p>
            )}

            {/* Simple Two-Milestone Diff Bar (only when >= 2 milestones exist) */}
            {timeline.milestones.length >= 2 && (
              <div className="space-y-4 border-t pt-5" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="flex flex-wrap items-center gap-3">
                  <span className="text-[16px] font-bold">对比两期变化：</span>
                  <select
                    value={fromId}
                    onChange={(e) => setFromId(e.target.value)}
                    className="cursor-pointer rounded-xl border px-3.5 py-2 text-[14.5px]"
                    style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-subtle)', color: 'var(--text-primary)' }}
                  >
                    {timeline.milestones.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                  <ArrowRight className="h-4 w-4" style={{ color: 'var(--text-muted)' }} />
                  <select
                    value={toId}
                    onChange={(e) => setToId(e.target.value)}
                    className="cursor-pointer rounded-xl border px-3.5 py-2 text-[14.5px]"
                    style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-subtle)', color: 'var(--text-primary)' }}
                  >
                    {timeline.milestones.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </div>

                {diff && (
                  <div className="grid gap-4 md:grid-cols-3">
                    <div className="rounded-2xl p-4" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                      <div className="mb-2 text-[15px] font-bold" style={{ color: 'var(--tier-evidence)' }}>
                        新增文献（+{diff.added_sources.length}）
                      </div>
                      <ul className="space-y-1.5 text-[14.5px]">
                        {diff.added_sources.slice(0, 5).map((s) => (
                          <li key={s.id}>
                            <button
                              onClick={() => onJumpToSource(s.id)}
                              className="cursor-pointer text-left hover:underline"
                              style={{ color: 'var(--text-primary)' }}
                            >
                              • {s.title}（{s.year}）
                            </button>
                          </li>
                        ))}
                      </ul>
                    </div>

                    <div className="rounded-2xl p-4" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                      <div className="mb-2 text-[15px] font-bold" style={{ color: 'var(--tier-causal)' }}>
                        新增因果关系（+{diff.added_relations.length}）
                      </div>
                      <ul className="space-y-1.5 text-[14.5px]" style={{ color: 'var(--text-secondary)' }}>
                        {diff.added_relations.slice(0, 5).map((r) => (
                          <li key={r.id}>
                            • {r.source_name} → {r.target_name}
                          </li>
                        ))}
                      </ul>
                    </div>

                    <div className="rounded-2xl p-4" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                      <div className="mb-2 text-[15px] font-bold" style={{ color: 'var(--tier-hypothesis)' }}>
                        新晋猜想（+{diff.added_hypotheses.length}）
                      </div>
                      <ul className="space-y-1.5 text-[14.5px]" style={{ color: 'var(--text-secondary)' }}>
                        {diff.added_hypotheses.slice(0, 4).map((h) => (
                          <li key={h.id}>• {h.title}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>
        </div>
      )}

      {/* SECTION B: CLEAN 1-PAGE RESEARCH CHARTER */}
      {section === 'charter' && (
        <>
          {!charter.available ? (
            <div className="surface-card py-16 text-center">
              <h2 className="text-[20px] font-bold">尚未生成研究规范</h2>
              <p className="mt-2 text-[15.5px]" style={{ color: 'var(--text-muted)' }}>
                完成研究构建后，系统会自动汇总统一术语与边界规则。
              </p>
            </div>
          ) : (
            <div className="space-y-6">
              {/* Top 3-Item Executive Spec Strip */}
              <section className="surface-card space-y-5 p-7">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span
                      className="rounded-full px-3.5 py-1 text-[14px] font-bold"
                      style={{
                        backgroundColor: charter.locked ? 'var(--tier-causal-soft)' : 'var(--tier-charter-soft)',
                        color: charter.locked ? 'var(--tier-causal)' : 'var(--tier-charter)',
                      }}
                    >
                      v{charter.version} · {charter.status_label}
                    </span>
                    <span className="text-[14.5px]" style={{ color: 'var(--text-muted)' }}>
                      {charter.paradigm_label}
                    </span>
                  </div>

                  {!charter.locked && (
                    <button
                      onClick={handleLockCharter}
                      disabled={locking}
                      className="flex cursor-pointer items-center gap-1.5 rounded-xl px-5 py-2.5 text-[15px] font-semibold text-white disabled:opacity-50"
                      style={{ backgroundColor: 'var(--tier-charter)' }}
                    >
                      <Lock className="h-4 w-4" />
                      {locking ? '锁定中…' : '批准并锁定规范'}
                    </button>
                  )}
                </div>

                <div className="grid gap-4 md:grid-cols-3">
                  <div className="rounded-2xl p-4" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                    <div className="text-[13.5px] font-semibold" style={{ color: 'var(--text-muted)' }}>
                      研究适用场景
                    </div>
                    <div className="mt-1.5 text-[15.5px] font-semibold leading-relaxed">
                      {charter.domain_space?.system} · {charter.domain_space?.scenario}
                    </div>
                  </div>

                  <div className="rounded-2xl p-4" style={{ backgroundColor: 'var(--tier-evidence-soft)' }}>
                    <div className="text-[13.5px] font-semibold" style={{ color: 'var(--tier-evidence)' }}>
                      主考核指标（{charter.objective_direction_label}）
                    </div>
                    <div className="mt-1.5 text-[17px] font-bold">
                      {charter.primary_metric ? (
                        <>
                          {charter.primary_metric.name}{' '}
                          <span className="ml-1.5 font-normal" style={{ color: 'var(--tier-evidence)' }}>
                            <MathSymbol latex={charter.primary_metric.latex} />
                          </span>
                        </>
                      ) : (
                        '未指定'
                      )}
                    </div>
                  </div>

                  <div className="rounded-2xl p-4" style={{ backgroundColor: 'var(--accent-rose-soft)' }}>
                    <div className="text-[13.5px] font-semibold" style={{ color: 'var(--accent-rose)' }}>
                      安全底线与对照基线
                    </div>
                    <div className="mt-1.5 text-[15px] leading-relaxed">
                      {charter.guardrails?.[0]?.requirement || charter.baseline_definition || '遵守公平对照原则'}
                    </div>
                  </div>
                </div>
              </section>

              {/* Clean 2-Column Rules Checklist */}
              <section className="grid gap-6 md:grid-cols-2">
                <div className="surface-card space-y-3.5 p-6">
                  <h2 className="flex items-center gap-2 text-[18px] font-bold" style={{ color: 'var(--tier-causal)' }}>
                    <ShieldCheck className="h-5 w-5" /> 不可违背底线（{charter.invariants?.length || 0}）
                  </h2>
                  {(charter.invariants || []).map((inv) => (
                    <div key={inv.id} className="rounded-xl p-4" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                      <div className="text-[16px] font-bold">{inv.name}</div>
                      <p className="mt-1 text-[15px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                        {inv.description}
                      </p>
                    </div>
                  ))}
                </div>

                <div className="surface-card space-y-3.5 p-6">
                  <h2 className="flex items-center gap-2 text-[18px] font-bold" style={{ color: 'var(--tier-charter)' }}>
                    <AlertTriangle className="h-5 w-5" /> 待验证前提（{charter.assumptions?.length || 0}）
                  </h2>
                  {(charter.assumptions || []).map((asm) => (
                    <div
                      key={asm.id}
                      className="rounded-xl border p-4"
                      style={{
                        backgroundColor: asm.revision_alert ? 'var(--accent-rose-soft)' : 'var(--bg-subtle)',
                        borderColor: asm.revision_alert ? 'var(--accent-rose-border)' : 'transparent',
                      }}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[16px] font-bold">{asm.name}</span>
                        {asm.revision_alert && (
                          <span
                            className="shrink-0 rounded-full px-2.5 py-0.5 text-[13px] font-bold text-white"
                            style={{ backgroundColor: 'var(--accent-rose)' }}
                          >
                            建议修订
                          </span>
                        )}
                      </div>
                      <p className="mt-1 text-[15px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                        {asm.description}
                      </p>
                    </div>
                  ))}
                </div>
              </section>

              {/* Searchable Compact Symbol Glossary */}
              <section className="surface-card space-y-4 p-6">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <h2 className="text-[19px] font-bold">统一术语词典（{charter.symbols?.length || 0}）</h2>
                  {(charter.symbols?.length || 0) > 8 && (
                    <div
                      className="flex items-center gap-2 rounded-xl border px-3 py-2"
                      style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-subtle)' }}
                    >
                      <Search className="h-4 w-4" style={{ color: 'var(--text-muted)' }} />
                      <input
                        type="text"
                        value={symFilter}
                        onChange={(e) => setSymFilter(e.target.value)}
                        placeholder="筛选术语…"
                        className="w-44 bg-transparent text-[14.5px] outline-none"
                      />
                    </div>
                  )}
                </div>

                <div className="grid gap-3 md:grid-cols-2">
                  {filteredSymbols.map((sym) => (
                    <div
                      key={sym.id}
                      className="flex items-start justify-between gap-3 rounded-2xl border p-4"
                      style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)' }}
                    >
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className="inline-flex items-center rounded-lg px-2.5 py-0.5 text-[16px]"
                            style={{ backgroundColor: 'var(--bg-surface)', color: 'var(--tier-charter)' }}
                          >
                            <MathSymbol latex={sym.latex} />
                          </span>
                          <span className="text-[16px] font-bold">{sym.name}</span>
                          <span className="text-[13.5px]" style={{ color: 'var(--text-muted)' }}>
                            ({sym.unit})
                          </span>
                        </div>
                        <p className="text-[14.5px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                          {sym.definition}
                        </p>
                      </div>
                      {sym.linked_variable_id && (
                        <button
                          onClick={() => onJumpToCausal(sym.linked_variable_id || undefined)}
                          title="在因果图谱中定位"
                          className="flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-xl"
                          style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}
                        >
                          <GitFork className="h-4 w-4" />
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              </section>
            </div>
          )}
        </>
      )}
    </div>
  );
}
