import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { CheckCircle2, Compass, FolderOpen, Globe, Layers, Loader2, Sparkles, X } from 'lucide-react';
import { api } from '../api/client';

interface NewStudyModalProps {
  open: boolean;
  onClose: () => void;
  onCompleted: (projectId: string) => void;
}

const STAGES = [
  { step: 1, title: '多视角文献深度研读', desc: '拆解研究视角、精读文献章节并整理主题导览' },
  { step: 2, title: '构建因果世界图谱', desc: '归一化核心变量、梳理前因后果与混杂控制' },
  { step: 3, title: '问题挖掘与假设辩论', desc: '定位领域盲区、提出竞争猜想并开展排位辩论' },
  { step: 4, title: '编制研究规范与快照', desc: '统一术语单位、核验研究边界并封存里程碑' },
];

export function NewStudyModal({ open, onClose, onCompleted }: NewStudyModalProps) {
  const [topic, setTopic] = useState('');
  const [mode, setMode] = useState<'online' | 'local_only' | 'hybrid'>('online');
  const [localDir, setLocalDir] = useState('');
  const [maxRounds, setMaxRounds] = useState(3);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  // Live build progress state
  const [jobState, setJobState] = useState<{
    projectId: string;
    status: 'running' | 'completed' | 'failed';
    stage: number;
    stageTitle: string;
    message: string;
  } | null>(null);

  const handleStart = async () => {
    if (!topic.trim()) {
      setError('请输入你想探索的科研课题。');
      return;
    }
    if ((mode === 'local_only' || mode === 'hybrid') && !localDir.trim()) {
      setError('请填写包含本地文献或数据的文件夹路径。');
      return;
    }
    setError('');
    setSubmitting(true);
    try {
      const res = await api.startBuild({
        topic: topic.trim(),
        mode,
        local_dir: localDir.trim() || undefined,
        max_rounds: maxRounds,
      });
      setJobState({
        projectId: res.project_id,
        status: 'running',
        stage: 1,
        stageTitle: '正在启动四层科研知识库构建',
        message: '已创建独立研究空间，正在准备进入多视角文献调研…',
      });
      const es = new EventSource(`/api/jobs/${res.job_id}/events`);
      es.onmessage = (ev) => {
        try {
          const payload = JSON.parse(ev.data);
          setJobState({
            projectId: payload.project_id,
            status: payload.status,
            stage: payload.stage || 1,
            stageTitle: payload.stage_title || '',
            message: payload.message || '',
          });
          if (payload.status === 'completed') {
            es.close();
          } else if (payload.status === 'failed') {
            es.close();
          }
        } catch {
          // ignore
        }
      };
      es.onerror = () => {
        // The SSE stream can drop without the job ending (server restart, proxy idle timeout).
        // Fall back to polling so the dialog never silently freezes at "running".
        es.close();
        let attempts = 0;
        const timer = window.setInterval(async () => {
          attempts += 1;
          try {
            const snap = await api.getJob(res.job_id, res.project_id);
            setJobState({
              projectId: snap.project_id,
              status: snap.status,
              stage: snap.stage || 1,
              stageTitle: snap.stage_title || '',
              message: snap.message || '',
            });
            if (snap.status === 'completed' || snap.status === 'failed') {
              window.clearInterval(timer);
            }
          } catch {
            if (attempts >= 5) {
              window.clearInterval(timer);
              setJobState((prev) =>
                prev
                  ? { ...prev, status: 'failed', message: '与构建服务的连接已中断，请确认服务仍在运行后重试。' }
                  : prev,
              );
            }
          }
        }, 3000);
      };
    } catch (e) {
      setError(e instanceof Error ? e.message : '启动构建失败');
    } finally {
      setSubmitting(false);
    }
  };

  const resetAndClose = () => {
    setJobState(null);
    setError('');
    onClose();
  };

  return (
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={jobState?.status === 'running' ? undefined : resetAndClose}
            className="absolute inset-0 bg-slate-950/45 backdrop-blur-sm"
          />

          <motion.div
            initial={{ opacity: 0, scale: 0.95, y: 14 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: 10 }}
            transition={{ type: 'spring', damping: 26, stiffness: 300 }}
            className="surface-card relative z-10 w-full max-w-2xl overflow-hidden p-7"
          >
            <div className="mb-6 flex items-start justify-between gap-4">
              <div className="flex items-center gap-3">
                <div
                  className="flex h-12 w-12 items-center justify-center rounded-2xl"
                  style={{ backgroundColor: 'var(--tier-evidence-soft)', color: 'var(--tier-evidence)' }}
                >
                  <Sparkles className="h-6 w-6" />
                </div>
                <div>
                  <h2 className="text-[22px] font-bold" style={{ color: 'var(--text-primary)' }}>
                    {jobState ? '四层科研知识库构建进度' : '发起新的科研探索'}
                  </h2>
                  <p className="text-[14px]" style={{ color: 'var(--text-muted)' }}>
                    {jobState
                      ? `当前课题：${topic}`
                      : '自动完成文献精读、因果构图、竞争假设辩论与研究规范编制'}
                  </p>
                </div>
              </div>
              {jobState?.status !== 'running' && (
                <button
                  onClick={resetAndClose}
                  className="flex h-10 w-10 cursor-pointer items-center justify-center rounded-xl"
                  style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
                >
                  <X className="h-5 w-5" />
                </button>
              )}
            </div>

            {!jobState ? (
              <div className="space-y-5">
                <div>
                  <label className="mb-2 block text-[15px] font-semibold" style={{ color: 'var(--text-primary)' }}>
                    研究课题描述
                  </label>
                  <textarea
                    rows={3}
                    value={topic}
                    onChange={(e) => setTopic(e.target.value)}
                    placeholder="例如：快充策略如何影响锂离子电池循环寿命及其低温析锂边界？"
                    className="w-full rounded-2xl border px-4 py-3 text-[16px] leading-relaxed outline-none transition-colors focus:ring-2"
                    style={{
                      backgroundColor: 'var(--bg-subtle)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </div>

                <div>
                  <label className="mb-2 block text-[15px] font-semibold" style={{ color: 'var(--text-primary)' }}>
                    资料来源模式
                  </label>
                  <div className="grid grid-cols-3 gap-3">
                    {[
                      { id: 'online', icon: Globe, title: '全网深度调研', desc: '自主多轮检索并精读' },
                      { id: 'local_only', icon: FolderOpen, title: '仅本地资料库', desc: '直接解析本地论文与数据' },
                      { id: 'hybrid', icon: Layers, title: '本地 + 全网补查', desc: '先读本地再联网拓展' },
                    ].map((opt) => {
                      const active = mode === opt.id;
                      const Icon = opt.icon;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => setMode(opt.id as 'online' | 'local_only' | 'hybrid')}
                          className="cursor-pointer rounded-2xl border p-4 text-left transition-all"
                          style={{
                            backgroundColor: active ? 'var(--tier-evidence-soft)' : 'var(--bg-subtle)',
                            borderColor: active ? 'var(--tier-evidence)' : 'var(--border-subtle)',
                          }}
                        >
                          <Icon
                            className="mb-2 h-5 w-5"
                            style={{ color: active ? 'var(--tier-evidence)' : 'var(--text-secondary)' }}
                          />
                          <div className="text-[15px] font-semibold" style={{ color: 'var(--text-primary)' }}>
                            {opt.title}
                          </div>
                          <div className="mt-1 text-[13.5px]" style={{ color: 'var(--text-muted)' }}>
                            {opt.desc}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {(mode === 'local_only' || mode === 'hybrid') && (
                  <div>
                    <label className="mb-2 block text-[15px] font-semibold" style={{ color: 'var(--text-primary)' }}>
                      本地文献与数据目录路径
                    </label>
                    <input
                      type="text"
                      value={localDir}
                      onChange={(e) => setLocalDir(e.target.value)}
                      placeholder="/path/to/your/papers_and_datasets"
                      className="w-full rounded-2xl border px-4 py-3 text-[15px] outline-none"
                      style={{
                        backgroundColor: 'var(--bg-subtle)',
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--text-primary)',
                      }}
                    />
                  </div>
                )}

                {mode !== 'local_only' && (
                  <div className="flex items-center justify-between rounded-2xl px-4 py-3" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                    <div>
                      <div className="text-[15px] font-semibold" style={{ color: 'var(--text-primary)' }}>
                        深度调研探索轮数
                      </div>
                      <div className="text-[14px]" style={{ color: 'var(--text-muted)' }}>
                        轮数越多，引证追踪与反例挖掘越深入
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <input
                        type="range"
                        min={1}
                        max={6}
                        value={maxRounds}
                        onChange={(e) => setMaxRounds(Number(e.target.value))}
                        className="w-28 accent-blue-600"
                      />
                      <span className="w-14 text-right text-[16px] font-bold" style={{ color: 'var(--tier-evidence)' }}>
                        {maxRounds} 轮
                      </span>
                    </div>
                  </div>
                )}

                {error && (
                  <div
                    className="rounded-2xl px-4 py-3 text-[14px] font-medium"
                    style={{ backgroundColor: 'var(--accent-rose-soft)', color: 'var(--accent-rose)' }}
                  >
                    {error}
                  </div>
                )}

                <div className="flex justify-end gap-3 pt-2">
                  <button
                    onClick={resetAndClose}
                    className="cursor-pointer rounded-2xl px-5 py-3 text-[15px] font-medium"
                    style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
                  >
                    取消
                  </button>
                  <button
                    onClick={handleStart}
                    disabled={submitting}
                    className="flex cursor-pointer items-center gap-2 rounded-2xl px-6 py-3 text-[15px] font-semibold text-white transition-opacity hover:opacity-90 disabled:opacity-60"
                    style={{ backgroundColor: 'var(--tier-evidence)' }}
                  >
                    {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Compass className="h-4 w-4" />}
                    开始构建知识库
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-6">
                {/* 4-Stage Visual Progress Track */}
                <div className="space-y-3">
                  {STAGES.map((st) => {
                    const done = jobState.status === 'completed' || jobState.stage > st.step;
                    const active = jobState.status === 'running' && jobState.stage === st.step;
                    return (
                      <div
                        key={st.step}
                        className="flex items-center gap-4 rounded-2xl border p-4 transition-all"
                        style={{
                          backgroundColor: active ? 'var(--tier-evidence-soft)' : 'var(--bg-subtle)',
                          borderColor: active ? 'var(--tier-evidence)' : 'var(--border-subtle)',
                          opacity: done || active ? 1 : 0.6,
                        }}
                      >
                        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full">
                          {done ? (
                            <CheckCircle2 className="h-6 w-6" style={{ color: 'var(--tier-causal)' }} />
                          ) : active ? (
                            <Loader2 className="h-6 w-6 animate-spin" style={{ color: 'var(--tier-evidence)' }} />
                          ) : (
                            <span className="text-[15px] font-bold" style={{ color: 'var(--text-muted)' }}>
                              0{st.step}
                            </span>
                          )}
                        </div>
                        <div>
                          <div className="text-[16px] font-semibold" style={{ color: 'var(--text-primary)' }}>
                            {st.title}
                          </div>
                          <div className="text-[14px]" style={{ color: 'var(--text-secondary)' }}>
                            {st.desc}
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div
                  className="rounded-2xl p-4 text-[15px] leading-relaxed"
                  style={{
                    backgroundColor:
                      jobState.status === 'failed' ? 'var(--accent-rose-soft)' : 'var(--bg-subtle)',
                    color: jobState.status === 'failed' ? 'var(--accent-rose)' : 'var(--text-primary)',
                  }}
                >
                  <div className="font-semibold">{jobState.stageTitle}</div>
                  <div className="mt-1 opacity-90">{jobState.message}</div>
                </div>

                <div className="flex justify-end gap-3">
                  {jobState.status === 'completed' && (
                    <button
                      onClick={() => {
                        const pid = jobState.projectId;
                        setJobState(null);
                        onCompleted(pid);
                      }}
                      className="cursor-pointer rounded-2xl px-6 py-3 text-[15px] font-semibold text-white"
                      style={{ backgroundColor: 'var(--tier-causal)' }}
                    >
                      立即进入立体知识沙盘
                    </button>
                  )}
                  {jobState.status === 'failed' && (
                    <button
                      onClick={resetAndClose}
                      className="cursor-pointer rounded-2xl px-6 py-3 text-[15px] font-semibold"
                      style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-primary)' }}
                    >
                      关闭返回
                    </button>
                  )}
                </div>
              </div>
            )}
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
}
