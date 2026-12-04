import { useState } from 'react';
import {
  BookOpen,
  ChevronDown,
  Clock,
  Compass,
  GitFork,
  Lightbulb,
  Moon,
  Plus,
  Sun,
} from 'lucide-react';
import type { ProjectSummary, ThemeMode, ViewTab } from '../types/api';

interface TopNavProps {
  projects: ProjectSummary[];
  currentProject: ProjectSummary | null;
  activeTab: ViewTab;
  theme: ThemeMode;
  onSelectProject: (projectId: string) => void;
  onSelectTab: (tab: ViewTab) => void;
  onToggleTheme: () => void;
  onOpenNewStudy: () => void;
}

const NAV_ITEMS: { key: ViewTab; label: string; icon: typeof Compass }[] = [
  { key: 'overview', label: '课题总览', icon: Compass },
  { key: 'causal', label: '因果图谱', icon: GitFork },
  { key: 'hypotheses', label: '核心问题', icon: Lightbulb },
  { key: 'evidence', label: '文献脉络', icon: BookOpen },
  { key: 'evolution', label: '演化与规范', icon: Clock },
];

export function TopNav({
  projects,
  currentProject,
  activeTab,
  theme,
  onSelectProject,
  onSelectTab,
  onToggleTheme,
  onOpenNewStudy,
}: TopNavProps) {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <header
      className="sticky top-0 z-30 flex h-[68px] items-center justify-between gap-3 border-b px-5"
      style={{
        backgroundColor: 'var(--bg-surface)',
        borderColor: 'var(--border-subtle)',
        boxShadow: '0 2px 12px rgba(15, 23, 42, 0.04)',
      }}
    >
      {/* Left: Project Selector */}
      <div className="relative flex min-w-0 items-center gap-3">
        <div
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-white shadow-sm"
          style={{
            background: 'linear-gradient(135deg, #1d4ed8 0%, #5b3fd9 55%, #0f766e 100%)',
          }}
        >
          <Compass className="h-5 w-5" />
        </div>

        <div className="relative min-w-0">
          <button
            onClick={() => setMenuOpen((o) => !o)}
            className="flex max-w-[180px] cursor-pointer items-center gap-1.5 rounded-xl px-2 py-1.5 text-left transition-colors lg:max-w-[260px] xl:max-w-[340px]"
            style={{ backgroundColor: menuOpen ? 'var(--bg-subtle)' : 'transparent' }}
          >
            <div className="min-w-0">
              <div className="truncate text-[16px] font-bold leading-tight" style={{ color: 'var(--text-primary)' }}>
                {currentProject?.title || '科研知识库'}
              </div>
              <div className="mt-0.5 flex items-center gap-2 text-[13.5px]" style={{ color: 'var(--text-muted)' }}>
                <span>
                  {currentProject
                    ? `${currentProject.counts.sources} 篇文献 · ${currentProject.counts.variables} 项因素`
                    : '选择研究课题'}
                </span>
                {currentProject?.is_demo && (
                  <span
                    className="rounded px-1.5 py-0.5 text-[12px] font-semibold leading-none"
                    style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}
                  >
                    示例
                  </span>
                )}
              </div>
            </div>
            <ChevronDown className="h-4 w-4 shrink-0" style={{ color: 'var(--text-muted)' }} />
          </button>

          {menuOpen && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setMenuOpen(false)} />
              <div
                className="surface-card absolute left-0 top-[54px] z-50 w-[380px] p-2"
                style={{ boxShadow: 'var(--shadow-float)' }}
              >
                <div className="px-3 py-2 text-[13.5px] font-semibold" style={{ color: 'var(--text-muted)' }}>
                  切换研究课题（{projects.length}）
                </div>
                <div className="max-h-[320px] space-y-1 overflow-y-auto">
                  {projects.map((p) => {
                    const selected = p.project_id === currentProject?.project_id;
                    return (
                      <button
                        key={p.project_id}
                        onClick={() => {
                          onSelectProject(p.project_id);
                          setMenuOpen(false);
                        }}
                        className="w-full cursor-pointer rounded-xl px-3 py-2.5 text-left transition-colors"
                        style={{
                          backgroundColor: selected ? 'var(--tier-evidence-soft)' : 'transparent',
                        }}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate text-[15px] font-semibold" style={{ color: 'var(--text-primary)' }}>
                            {p.title}
                          </span>
                          {p.is_demo && (
                            <span
                              className="shrink-0 rounded-full px-2 py-0.5 text-[12px] font-medium"
                              style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}
                            >
                              示例
                            </span>
                          )}
                        </div>
                        <div className="mt-1 text-[13.5px]" style={{ color: 'var(--text-muted)' }}>
                          {p.counts.sources} 篇文献 · {p.counts.variables} 项因素 · {p.counts.questions} 个问题
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Center: 5 Calm Navigation Tabs */}
      <nav
        className="hidden items-center gap-1 rounded-2xl p-1 md:flex"
        style={{ backgroundColor: 'var(--bg-subtle)' }}
      >
        {NAV_ITEMS.map((item) => {
          const active = activeTab === item.key;
          const Icon = item.icon;
          return (
            <button
              key={item.key}
              onClick={() => onSelectTab(item.key)}
              className="flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-xl px-3.5 py-2 text-[14.5px] font-semibold transition-all"
              style={{
                backgroundColor: active ? 'var(--bg-surface)' : 'transparent',
                color: active ? 'var(--text-primary)' : 'var(--text-secondary)',
                boxShadow: active ? '0 2px 8px rgba(15, 23, 42, 0.08)' : 'none',
              }}
            >
              <Icon
                className="h-4 w-4 shrink-0"
                style={{ color: active ? 'var(--tier-evidence)' : 'var(--text-muted)' }}
              />
              {item.label}
            </button>
          );
        })}
      </nav>

      {/* Right: Theme Toggle & New Study */}
      <div className="flex shrink-0 items-center gap-2.5">
        <button
          onClick={onToggleTheme}
          title={theme === 'light' ? '切换深色模式' : '切换浅色模式'}
          className="flex h-10 w-10 cursor-pointer items-center justify-center rounded-xl border transition-colors"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-subtle)',
            color: 'var(--text-secondary)',
          }}
        >
          {theme === 'light' ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
        </button>

        <button
          onClick={onOpenNewStudy}
          className="flex cursor-pointer items-center gap-1.5 rounded-xl px-4 py-2 text-[15px] font-semibold text-white transition-opacity hover:opacity-90"
          style={{ backgroundColor: 'var(--tier-evidence)' }}
        >
          <Plus className="h-4 w-4" />
          新建研究
        </button>
      </div>
    </header>
  );
}
