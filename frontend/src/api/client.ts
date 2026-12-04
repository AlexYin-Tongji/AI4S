import type {
  CausalIdentification,
  CausalWorldData,
  CharterData,
  EvidenceAtlasData,
  ExecutiveBrief,
  MilestoneDiffData,
  ProjectOverview,
  ProjectSummary,
  ResearchQuestionView,
  SearchResultData,
  SimResult,
  SourceDetailView,
  TimelineData,
} from '../types/api';

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = '请求失败，请稍后重试。';
    try {
      const body = await res.json();
      if (body?.detail) msg = String(body.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  listProjects: () => request<{ projects: ProjectSummary[] }>('/api/projects'),
  seedDemo: () => request<ProjectSummary>('/api/projects/seed-demo', { method: 'POST' }),
  startBuild: (payload: {
    topic: string;
    project_id?: string;
    mode: 'online' | 'local_only' | 'hybrid';
    local_dir?: string;
    max_rounds: number;
  }) =>
    request<{ job_id: string; project_id: string; status: string }>('/api/projects/build', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getJob: (jobId: string, projectId?: string) => {
    const qs = projectId ? `?project_id=${encodeURIComponent(projectId)}` : '';
    return request<{
      job_id: string;
      project_id: string;
      status: 'running' | 'completed' | 'failed';
      stage: number;
      stage_title: string;
      message: string;
      error?: string;
    }>(`/api/jobs/${encodeURIComponent(jobId)}${qs}`);
  },
  getOverview: (pid: string) => request<ProjectOverview>(`/api/projects/${encodeURIComponent(pid)}/overview`),
  refreshBrief: (pid: string) =>
    request<{ brief: ExecutiveBrief }>(`/api/projects/${encodeURIComponent(pid)}/brief/refresh`, {
      method: 'POST',
    }),
  getCausal: (pid: string) => request<CausalWorldData>(`/api/projects/${encodeURIComponent(pid)}/causal`),
  identifyCausal: (pid: string, treatment_id: string, outcome_id: string) =>
    request<CausalIdentification>(`/api/projects/${encodeURIComponent(pid)}/causal/identify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ treatment_id, outcome_id }),
    }),
  simulateCausal: (pid: string, inputs: Record<string, number>) =>
    request<SimResult>(`/api/projects/${encodeURIComponent(pid)}/causal/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ inputs }),
    }),
  getHypotheses: (pid: string) =>
    request<{ questions: ResearchQuestionView[] }>(`/api/projects/${encodeURIComponent(pid)}/hypotheses`),
  preregisterHypothesis: (pid: string, hid: string) =>
    request<{ ok: boolean; status_label: string }>(
      `/api/projects/${encodeURIComponent(pid)}/hypotheses/${encodeURIComponent(hid)}/preregister`,
      { method: 'POST' },
    ),
  getEvidence: (pid: string) => request<EvidenceAtlasData>(`/api/projects/${encodeURIComponent(pid)}/evidence`),
  getSourceDetail: (pid: string, sid: string) =>
    request<SourceDetailView>(`/api/projects/${encodeURIComponent(pid)}/evidence/source/${encodeURIComponent(sid)}`),
  searchEvidence: (pid: string, q: string, section?: string) => {
    const params = new URLSearchParams({ q });
    if (section && section !== 'ALL') params.set('section', section);
    return request<SearchResultData>(`/api/projects/${encodeURIComponent(pid)}/evidence/search?${params.toString()}`);
  },
  getCharter: (pid: string) => request<CharterData>(`/api/projects/${encodeURIComponent(pid)}/charter`),
  lockCharter: (pid: string) =>
    request<{ ok: boolean; version: number; status_label: string }>(
      `/api/projects/${encodeURIComponent(pid)}/charter/lock`,
      { method: 'POST' },
    ),
  getTimeline: (pid: string) => request<TimelineData>(`/api/projects/${encodeURIComponent(pid)}/timeline`),
  getMilestoneDiff: (pid: string, fromId: string, toId: string) =>
    request<MilestoneDiffData>(
      `/api/projects/${encodeURIComponent(pid)}/timeline/diff?from_id=${encodeURIComponent(fromId)}&to_id=${encodeURIComponent(toId)}`,
    ),
};
