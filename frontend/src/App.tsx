import { useCallback, useEffect, useState } from 'react';
import { BookOpen, Clock, Compass, GitFork, Lightbulb, Loader2 } from 'lucide-react';
import { api } from './api/client';
import type {
  CausalWorldData,
  CharterData,
  EvidenceAtlasData,
  ExecutiveBrief,
  ProjectOverview,
  ProjectSummary,
  ResearchQuestionView,
  ThemeMode,
  TimelineData,
  ViewTab,
} from './types/api';
import { TopNav } from './components/TopNav';
import { NewStudyModal } from './components/NewStudyModal';
import { OverviewView } from './views/OverviewView';
import { CausalView } from './views/CausalView';
import { HypothesesView } from './views/HypothesesView';
import { EvidenceView } from './views/EvidenceView';
import { EvolutionCharterView } from './views/EvolutionCharterView';

export function App() {
  const [theme, setTheme] = useState<ThemeMode>('light');
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [projectId, setProjectId] = useState<string>('');
  const [activeTab, setActiveTab] = useState<ViewTab>('overview');
  const [newModalOpen, setNewModalOpen] = useState(false);

  // Cross-view contextual focus targets (integrated inline, NO floating modals!)
  const [causalFocusNode, setCausalFocusNode] = useState<string | null>(null);
  const [focusSourceId, setFocusSourceId] = useState<string | null>(null);
  const [focusQuestionId, setFocusQuestionId] = useState<string | null>(null);

  // Loaded data per active project
  const [loading, setLoading] = useState(true);
  const [overview, setOverview] = useState<ProjectOverview | null>(null);
  const [causal, setCausal] = useState<CausalWorldData | null>(null);
  const [questions, setQuestions] = useState<ResearchQuestionView[]>([]);
  const [evidence, setEvidence] = useState<EvidenceAtlasData | null>(null);
  const [charter, setCharter] = useState<CharterData | null>(null);
  const [timeline, setTimeline] = useState<TimelineData | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, [activeTab]);

  const loadProjects = useCallback(
    async (preferredId?: string) => {
      const res = await api.listProjects();
      setProjects(res.projects);
      if (preferredId && res.projects.some((p) => p.project_id === preferredId)) {
        setProjectId(preferredId);
      } else if (!projectId && res.projects.length > 0) {
        setProjectId(res.projects[0].project_id);
      }
    },
    [projectId],
  );

  useEffect(() => {
    loadProjects().catch(() => {});
  }, []);

  const loadProjectData = useCallback(async (pid: string) => {
    if (!pid) return;
    setLoading(true);
    try {
      const [ov, cw, hy, ev, ch, tl] = await Promise.all([
        api.getOverview(pid),
        api.getCausal(pid),
        api.getHypotheses(pid),
        api.getEvidence(pid),
        api.getCharter(pid),
        api.getTimeline(pid),
      ]);
      setOverview(ov);
      setCausal(cw);
      setQuestions(hy.questions);
      setEvidence(ev);
      setCharter(ch);
      setTimeline(tl);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (projectId) {
      setCausalFocusNode(null);
      setFocusSourceId(null);
      setFocusQuestionId(null);
      loadProjectData(projectId);
    }
  }, [projectId, loadProjectData]);

  const currentProject = projects.find((p) => p.project_id === projectId) || null;

  const handleJumpToCausal = (nodeId?: string) => {
    setCausalFocusNode(nodeId || null);
    setActiveTab('causal');
  };

  const handleJumpToSource = (sourceId: string) => {
    setFocusSourceId(sourceId);
    setActiveTab('evidence');
  };

  const handleJumpToQuestion = (questionId: string) => {
    setFocusQuestionId(questionId);
    setActiveTab('hypotheses');
  };

  const handleBriefUpdated = (brief: ExecutiveBrief) => {
    setOverview((prev) => (prev ? { ...prev, brief } : prev));
  };

  return (
    <div className="min-h-screen">
      <TopNav
        projects={projects}
        currentProject={currentProject}
        activeTab={activeTab}
        theme={theme}
        onSelectProject={(pid) => setProjectId(pid)}
        onSelectTab={(tab) => setActiveTab(tab)}
        onToggleTheme={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
        onOpenNewStudy={() => setNewModalOpen(true)}
      />

      {/* Mobile / Narrow-Screen Tabs */}
      <div
        className="flex items-center gap-1 overflow-x-auto border-b px-4 py-2 md:hidden"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
      >
        {[
          { key: 'overview', label: '课题总览', icon: Compass },
          { key: 'causal', label: '因果图谱', icon: GitFork },
          { key: 'hypotheses', label: '核心问题', icon: Lightbulb },
          { key: 'evidence', label: '文献脉络', icon: BookOpen },
          { key: 'evolution', label: '演化与规范', icon: Clock },
        ].map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.key;
          return (
            <button
              key={item.key}
              onClick={() => setActiveTab(item.key as ViewTab)}
              className="flex shrink-0 cursor-pointer items-center gap-1.5 rounded-xl px-3.5 py-2 text-[14.5px] font-semibold"
              style={{
                backgroundColor: active ? 'var(--tier-evidence-soft)' : 'transparent',
                color: active ? 'var(--tier-evidence)' : 'var(--text-secondary)',
              }}
            >
              <Icon className="h-4 w-4" />
              {item.label}
            </button>
          );
        })}
      </div>

      {/* Main Workspace */}
      <main>
        {loading || !projectId ? (
          <div className="flex h-[calc(100vh-80px)] flex-col items-center justify-center gap-3">
            <Loader2 className="h-8 w-8 animate-spin" style={{ color: 'var(--tier-evidence)' }} />
            <div className="text-[16px] font-medium" style={{ color: 'var(--text-secondary)' }}>
              正在加载研究课题…
            </div>
          </div>
        ) : (
          <>
            {activeTab === 'overview' && overview && (
              <OverviewView
                projectId={projectId}
                overview={overview}
                onJumpToView={(tab) => setActiveTab(tab)}
                onBriefUpdated={handleBriefUpdated}
              />
            )}

            {activeTab === 'causal' && causal && (
              <CausalView
                projectId={projectId}
                data={causal}
                focusNodeId={causalFocusNode}
                onJumpToSource={handleJumpToSource}
                onJumpToQuestion={handleJumpToQuestion}
              />
            )}

            {activeTab === 'hypotheses' && (
              <HypothesesView
                projectId={projectId}
                questions={questions}
                focusQuestionId={focusQuestionId}
                onRefresh={() => loadProjectData(projectId)}
                onJumpToCausal={handleJumpToCausal}
                onJumpToSource={handleJumpToSource}
              />
            )}

            {activeTab === 'evidence' && evidence && (
              <EvidenceView
                projectId={projectId}
                data={evidence}
                focusSourceId={focusSourceId}
                onJumpToCausal={handleJumpToCausal}
              />
            )}

            {activeTab === 'evolution' && timeline && charter && (
              <EvolutionCharterView
                projectId={projectId}
                timeline={timeline}
                charter={charter}
                onRefresh={() => {
                  loadProjectData(projectId);
                  loadProjects(projectId);
                }}
                onJumpToCausal={handleJumpToCausal}
                onJumpToSource={handleJumpToSource}
              />
            )}
          </>
        )}
      </main>

      <NewStudyModal
        open={newModalOpen}
        onClose={() => setNewModalOpen(false)}
        onCompleted={async (newPid) => {
          setNewModalOpen(false);
          await loadProjects(newPid);
          setActiveTab('overview');
        }}
      />
    </div>
  );
}

export default App;
