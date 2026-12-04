import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowDownLeft,
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Compass,
  Filter,
  FlaskConical,
  LayoutGrid,
  Lightbulb,
  Maximize2,
  Minus,
  Plus,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type { CausalEdge, CausalIdentification, CausalNode, CausalWorldData, SimResult } from '../types/api';

interface CausalViewProps {
  projectId: string;
  data: CausalWorldData;
  focusNodeId?: string | null;
  onJumpToSource: (sourceId: string) => void;
  onJumpToQuestion: (questionId: string) => void;
}

type DensityMode = 'backbone' | 'all' | 'conflict';
type SideTool = 'inspect' | 'control' | 'simulate' | null;

const ACCENT_MAP: Record<string, { border: string; soft: string; text: string }> = {
  amber: { border: 'var(--tier-charter-border)', soft: 'var(--tier-charter-soft)', text: 'var(--tier-charter)' },
  blue: { border: 'var(--tier-evidence-border)', soft: 'var(--tier-evidence-soft)', text: 'var(--tier-evidence)' },
  teal: { border: 'var(--tier-causal-border)', soft: 'var(--tier-causal-soft)', text: 'var(--tier-causal)' },
  violet: { border: 'var(--tier-hypothesis-border)', soft: 'var(--tier-hypothesis-soft)', text: 'var(--tier-hypothesis)' },
};

const CARD_W = 246;
const CARD_H = 86;
const COL_GAP = 420;
const ROW_GAP = 134;

function computeInitialPositions(nodes: CausalNode[]): Record<string, { x: number; y: number }> {
  const byCol = new Map<number, CausalNode[]>();
  [0, 1, 2, 3].forEach((c) => byCol.set(c, []));
  nodes.forEach((n) => {
    const list = byCol.get(n.column) || [];
    list.push(n);
    byCol.set(n.column, list);
  });
  // Sort nodes within each column by degree descending so key hubs sit calmly near center
  const maxRows = Math.max(1, ...Array.from(byCol.values()).map((l) => l.length));
  const totalH = maxRows * ROW_GAP;

  const out: Record<string, { x: number; y: number }> = {};
  [0, 1, 2, 3].forEach((col) => {
    const list = (byCol.get(col) || []).slice().sort((a, b) => b.degree - a.degree);
    const colH = list.length * ROW_GAP;
    const startY = 120 + (totalH - colH) / 2;
    list.forEach((node, i) => {
      out[node.id] = {
        x: 110 + col * COL_GAP,
        y: startY + i * ROW_GAP,
      };
    });
  });
  return out;
}

export function CausalView({
  projectId,
  data,
  focusNodeId,
  onJumpToSource,
  onJumpToQuestion,
}: CausalViewProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);

  // Node positions (draggable!)
  const [positions, setPositions] = useState<Record<string, { x: number; y: number }>>(() =>
    computeInitialPositions(data.nodes),
  );
  // Camera transform (Canva pan & zoom)
  const [cam, setCam] = useState({ x: 40, y: 20, scale: 0.85 });
  const [isPanning, setIsPanning] = useState(false);
  const panStartRef = useRef<{ mx: number; my: number; cx: number; cy: number } | null>(null);
  const dragNodeRef = useRef<{
    id: string;
    mx: number;
    my: number;
    ox: number;
    oy: number;
    moved: boolean;
  } | null>(null);

  // Interactive selection & density
  const [density, setDensity] = useState<DensityMode>(data.is_dense ? 'backbone' : 'all');
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(focusNodeId || null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [hoveredEdgeId, setHoveredEdgeId] = useState<string | null>(null);
  const [sideTool, setSideTool] = useState<SideTool>(focusNodeId ? 'inspect' : null);
  const [searchText, setSearchText] = useState('');

  // Control Analysis (Pearl)
  const [treatmentId, setTreatmentId] = useState('');
  const [outcomeId, setOutcomeId] = useState('');
  const [identResult, setIdentResult] = useState<CausalIdentification | null>(null);
  const [identLoading, setIdentLoading] = useState(false);

  // Condition Simulator
  const [simInputs, setSimInputs] = useState<Record<string, number>>({});
  const [simResult, setSimResult] = useState<SimResult | null>(null);

  // Fit all nodes cleanly into viewport
  const fitToView = useCallback(
    (posMap: Record<string, { x: number; y: number }>) => {
      const el = stageRef.current;
      const entries = Object.values(posMap);
      if (!el || entries.length === 0) return;
      const vw = el.clientWidth;
      const vh = el.clientHeight;
      let minX = Infinity,
        maxX = -Infinity,
        minY = Infinity,
        maxY = -Infinity;
      entries.forEach((p) => {
        minX = Math.min(minX, p.x);
        maxX = Math.max(maxX, p.x + CARD_W);
        minY = Math.min(minY, p.y - 72);
        maxY = Math.max(maxY, p.y + CARD_H);
      });
      const contentW = Math.max(400, maxX - minX + 160);
      const contentH = Math.max(300, maxY - minY + 180);
      const scale = Math.max(0.32, Math.min(1.05, Math.min(vw / contentW, vh / contentH)));
      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      setCam({
        scale,
        x: vw / 2 - cx * scale,
        y: vh / 2 - cy * scale - 12,
      });
    },
    [],
  );

  const flyToNode = useCallback(
    (nodeId: string, posMap?: Record<string, { x: number; y: number }>) => {
      const el = stageRef.current;
      const p = (posMap || positions)[nodeId];
      if (!el || !p) return;
      const vw = el.clientWidth;
      const vh = el.clientHeight;
      const targetScale = Math.max(cam.scale, 0.92);
      setCam({
        scale: targetScale,
        x: vw / 2 - (p.x + CARD_W / 2) * targetScale,
        y: vh / 2 - (p.y + CARD_H / 2) * targetScale,
      });
    },
    [positions, cam.scale],
  );

  // Re-initialize layout when project/data changes
  useEffect(() => {
    const initial = computeInitialPositions(data.nodes);
    setPositions(initial);
    setDensity(data.is_dense ? 'backbone' : 'all');
    setIdentResult(null);
    setSelectedEdgeId(null);

    const interventions = data.nodes.filter((n) => n.column === 1);
    const outcomes = data.nodes.filter((n) => n.column === 3);
    setTreatmentId(interventions[0]?.id || data.nodes[0]?.id || '');
    setOutcomeId(outcomes[0]?.id || data.nodes[data.nodes.length - 1]?.id || '');

    if (data.simulation.available) {
      const defs: Record<string, number> = {};
      data.simulation.controls.forEach((c) => {
        defs[c.id] = c.default;
      });
      setSimInputs(defs);
    }

    requestAnimationFrame(() => {
      if (focusNodeId && initial[focusNodeId]) {
        setSelectedNodeId(focusNodeId);
        setSideTool('inspect');
        flyToNode(focusNodeId, initial);
      } else {
        setSelectedNodeId(null);
        setSideTool(null);
        fitToView(initial);
      }
    });
  }, [data, focusNodeId]);

  // Live SCM simulation
  useEffect(() => {
    if (sideTool !== 'simulate' || !data.simulation.available || Object.keys(simInputs).length === 0) return;
    const t = setTimeout(() => {
      api
        .simulateCausal(projectId, simInputs)
        .then(setSimResult)
        .catch(() => {});
    }, 70);
    return () => clearTimeout(t);
  }, [projectId, sideTool, simInputs, data.simulation.available]);

  // Smooth wheel zoom centered at cursor (attached non-passively so preventDefault never warns)
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.1 : 0.91;
      setCam((prev) => {
        const nextScale = Math.max(0.28, Math.min(2.0, prev.scale * factor));
        const ratio = nextScale / prev.scale;
        return {
          scale: nextScale,
          x: mx - (mx - prev.x) * ratio,
          y: my - (my - prev.y) * ratio,
        };
      });
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  const handleCanvasPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    setIsPanning(true);
    panStartRef.current = { mx: e.clientX, my: e.clientY, cx: cam.x, cy: cam.y };
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };

  const handleCanvasPointerMove = (e: React.PointerEvent) => {
    if (dragNodeRef.current) {
      const d = dragNodeRef.current;
      const dx = (e.clientX - d.mx) / cam.scale;
      const dy = (e.clientY - d.my) / cam.scale;
      if (Math.hypot(e.clientX - d.mx, e.clientY - d.my) > 4) d.moved = true;
      setPositions((prev) => ({
        ...prev,
        [d.id]: { x: d.ox + dx, y: d.oy + dy },
      }));
      return;
    }
    if (panStartRef.current) {
      const p = panStartRef.current;
      setCam((prev) => ({
        ...prev,
        x: p.cx + (e.clientX - p.mx),
        y: p.cy + (e.clientY - p.my),
      }));
    }
  };

  const handleCanvasPointerUp = (e: React.PointerEvent) => {
    if (dragNodeRef.current) {
      const d = dragNodeRef.current;
      dragNodeRef.current = null;
      if (!d.moved) {
        setSelectedNodeId(d.id);
        setSelectedEdgeId(null);
        setSideTool('inspect');
      }
      return;
    }
    if (panStartRef.current) {
      const moved = Math.hypot(e.clientX - panStartRef.current.mx, e.clientY - panStartRef.current.my);
      panStartRef.current = null;
      setIsPanning(false);
      if (moved < 5) {
        setSelectedNodeId(null);
        setSelectedEdgeId(null);
        if (sideTool === 'inspect') setSideTool(null);
      }
    }
  };

  const handleRunIdentify = async () => {
    if (!treatmentId || !outcomeId || treatmentId === outcomeId) return;
    setIdentLoading(true);
    setSelectedNodeId(null);
    setSelectedEdgeId(null);
    try {
      const res = await api.identifyCausal(projectId, treatmentId, outcomeId);
      setIdentResult(res);
    } finally {
      setIdentLoading(false);
    }
  };

  const nodeMap = useMemo(() => new Map(data.nodes.map((n) => [n.id, n])), [data.nodes]);
  const selectedNode = selectedNodeId ? nodeMap.get(selectedNodeId) || null : null;
  const selectedEdge = selectedEdgeId ? data.edges.find((e) => e.id === selectedEdgeId) || null : null;

  // Determine active neighborhood for crisp focus highlighting
  const activeNodeFocus = selectedNodeId || hoveredNodeId;
  const incidentEdgesForSelected = useMemo(() => {
    if (!selectedNodeId) return { incoming: [] as CausalEdge[], outgoing: [] as CausalEdge[] };
    return {
      incoming: data.edges.filter((e) => e.target_id === selectedNodeId),
      outgoing: data.edges.filter((e) => e.source_id === selectedNodeId),
    };
  }, [data.edges, selectedNodeId]);

  const mustControlSet = useMemo(() => new Set(identResult?.must_control.map((x) => x.id) || []), [identResult]);
  const trapSet = useMemo(() => new Set(identResult?.forbidden_traps.map((x) => x.id) || []), [identResult]);
  const pathNodeSet = useMemo(() => new Set(identResult?.path_node_ids || []), [identResult]);
  const pathEdgeSet = useMemo(() => new Set(identResult?.path_edge_ids || []), [identResult]);

  // Visible edges based on density + always show all edges touching the currently selected/hovered node!
  const visibleEdges = useMemo(() => {
    return data.edges.filter((e) => {
      if (identResult && pathEdgeSet.has(e.id)) return true;
      if (selectedEdgeId === e.id) return true;
      if (activeNodeFocus && (e.source_id === activeNodeFocus || e.target_id === activeNodeFocus)) return true;
      if (density === 'conflict') return e.has_conflict;
      if (density === 'backbone') return e.is_backbone;
      return true;
    });
  }, [data.edges, density, activeNodeFocus, selectedEdgeId, identResult, pathEdgeSet]);

  const connectedNodeIds = useMemo(() => {
    if (!activeNodeFocus) return null;
    const set = new Set<string>([activeNodeFocus]);
    data.edges.forEach((e) => {
      if (e.source_id === activeNodeFocus) set.add(e.target_id);
      if (e.target_id === activeNodeFocus) set.add(e.source_id);
    });
    return set;
  }, [data.edges, activeNodeFocus]);

  // Search suggestions
  const searchMatches = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    if (!q) return [];
    return data.nodes
      .filter((n) => n.name.toLowerCase().includes(q) || n.aliases.some((a) => a.toLowerCase().includes(q)))
      .slice(0, 6);
  }, [data.nodes, searchText]);

  // Compute SVG paths for visible edges
  const renderedEdges = useMemo(() => {
    const pairCount = new Map<string, number>();
    const pairIdx = new Map<string, number>();
    visibleEdges.forEach((e) => {
      const k = `${e.source_id}__${e.target_id}`;
      pairCount.set(k, (pairCount.get(k) || 0) + 1);
    });

    return visibleEdges
      .map((e) => {
        const sp = positions[e.source_id];
        const tp = positions[e.target_id];
        if (!sp || !tp) return null;

        const k = `${e.source_id}__${e.target_id}`;
        const total = pairCount.get(k) || 1;
        const idx = pairIdx.get(k) || 0;
        pairIdx.set(k, idx + 1);

        const forward = tp.x >= sp.x;
        const x1 = forward ? sp.x + CARD_W : sp.x;
        const y1 = sp.y + CARD_H / 2;
        const x2 = forward ? tp.x - 6 : tp.x + CARD_W + 6;
        const y2 = tp.y + CARD_H / 2;

        const dx = Math.abs(x2 - x1);
        const spread = total > 1 ? (idx - (total - 1) / 2) * 56 : 0;
        const sameCol = Math.abs(sp.x - tp.x) < 60;
        const curveCtrl = sameCol ? 110 : Math.max(70, dx * 0.42);

        const cx1 = sameCol ? x1 + curveCtrl : forward ? x1 + curveCtrl : x1 - curveCtrl;
        const cy1 = y1 + spread;
        const cx2 = sameCol ? x2 + curveCtrl : forward ? x2 - curveCtrl : x2 + curveCtrl;
        const cy2 = y2 + spread;

        const path = `M ${x1} ${y1} C ${cx1} ${cy1}, ${cx2} ${cy2}, ${x2} ${y2}`;
        const mx = 0.125 * x1 + 0.375 * cx1 + 0.375 * cx2 + 0.125 * x2;
        const my = 0.125 * y1 + 0.375 * cy1 + 0.375 * cy2 + 0.125 * y2;
        return { edge: e, path, mx, my };
      })
      .filter(Boolean) as { edge: CausalEdge; path: string; mx: number; my: number }[];
  }, [visibleEdges, positions]);

  const edgeColor = (e: CausalEdge) => {
    if (e.has_conflict) return 'var(--accent-rose)';
    if (e.relation_kind === 'MODERATES') return 'var(--tier-charter)';
    if (e.relation_kind === 'TRADE_OFF') return 'var(--tier-hypothesis)';
    if (e.effect_sign === '-') return 'var(--accent-rose)';
    return 'var(--tier-causal)';
  };

  // Column headers positioned above each column in world coordinates
  const colHeaders = useMemo(() => {
    return data.columns.map((col, idx) => {
      const colNodes = data.nodes.filter((n) => n.column === idx);
      const minY = colNodes.length ? Math.min(...colNodes.map((n) => positions[n.id]?.y ?? 120)) : 120;
      return {
        ...col,
        x: 110 + idx * COL_GAP,
        y: minY - 64,
        count: colNodes.length,
      };
    });
  }, [data.columns, data.nodes, positions]);

  const dotStep = Math.max(14, 24 * cam.scale);

  return (
    <div className="flex h-[calc(100vh-68px)] w-full overflow-hidden">
      {/* LEFT: FULL-BLEED CANVA INFINITE WHITEBOARD */}
      <div
        ref={stageRef}
        onPointerDown={handleCanvasPointerDown}
        onPointerMove={handleCanvasPointerMove}
        onPointerUp={handleCanvasPointerUp}
        className="relative flex-1 overflow-hidden select-none"
        style={{
          cursor: isPanning ? 'grabbing' : 'grab',
          backgroundColor: 'var(--bg-canvas)',
          backgroundImage: `radial-gradient(var(--border-strong) 1.15px, transparent 1.15px)`,
          backgroundSize: `${dotStep}px ${dotStep}px`,
          backgroundPosition: `${cam.x % dotStep}px ${cam.y % dotStep}px`,
        }}
      >
        {/* Top-Left Floating Search & Quick Stats Pill */}
        <div
          onPointerDown={(e) => e.stopPropagation()}
          className="glass-panel absolute left-5 top-5 z-20 flex items-center gap-3 rounded-2xl px-4 py-2.5"
        >
          <Search className="h-4 w-4 shrink-0" style={{ color: 'var(--text-muted)' }} />
          <input
            type="text"
            value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
            placeholder={`搜索 ${data.nodes.length} 个因果因素并定位…`}
            className="w-56 bg-transparent text-[15px] outline-none"
            style={{ color: 'var(--text-primary)' }}
          />
          {searchText && (
            <button onClick={() => setSearchText('')} className="cursor-pointer" style={{ color: 'var(--text-muted)' }}>
              <X className="h-4 w-4" />
            </button>
          )}

          {searchMatches.length > 0 && (
            <div className="surface-card absolute left-0 top-[54px] z-30 w-80 p-1.5">
              {searchMatches.map((n) => (
                <button
                  key={n.id}
                  onClick={() => {
                    setSelectedNodeId(n.id);
                    setSelectedEdgeId(null);
                    setSideTool('inspect');
                    setSearchText('');
                    flyToNode(n.id);
                  }}
                  className="flex w-full cursor-pointer items-center justify-between rounded-xl px-3 py-2 text-left transition-colors hover:opacity-85"
                  style={{ backgroundColor: 'transparent' }}
                >
                  <span className="truncate text-[15px] font-semibold">{n.name}</span>
                  <span className="shrink-0 text-[13px]" style={{ color: 'var(--text-muted)' }}>
                    {n.short_category}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Top-Right Compact Legend Pill */}
        <div
          onPointerDown={(e) => e.stopPropagation()}
          className="glass-panel pointer-events-none absolute right-5 top-5 z-20 hidden items-center gap-4 rounded-2xl px-4 py-2 text-[13.5px] xl:flex"
          style={{ color: 'var(--text-secondary)' }}
        >
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-5 rounded" style={{ backgroundColor: 'var(--tier-causal)' }} />
            正向影响
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-5 rounded" style={{ backgroundColor: 'var(--accent-rose)' }} />
            抑制 / 分歧
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-5 border-t-2 border-dashed" style={{ borderColor: 'var(--tier-charter)' }} />
            条件调节 / 待证
          </span>
          <span style={{ color: 'var(--text-muted)' }}>滚轮缩放 · 拖拽画布或卡片</span>
        </div>

        {/* TRANSFORMED INFINITE WORLD LAYER */}
        <div
          style={{
            transform: `translate(${cam.x}px, ${cam.y}px) scale(${cam.scale})`,
            transformOrigin: '0 0',
            position: 'absolute',
            inset: 0,
            pointerEvents: 'none',
          }}
        >
          {/* SVG Connectors Layer (overflow visible so infinite canvas never clips!) */}
          <svg
            style={{
              position: 'absolute',
              left: 0,
              top: 0,
              width: 1,
              height: 1,
              overflow: 'visible',
              pointerEvents: 'none',
            }}
          >
            <defs>
              {['teal', 'rose', 'amber', 'violet'].map((c) => {
                const fill =
                  c === 'teal'
                    ? 'var(--tier-causal)'
                    : c === 'rose'
                      ? 'var(--accent-rose)'
                      : c === 'amber'
                        ? 'var(--tier-charter)'
                        : 'var(--tier-hypothesis)';
                return (
                  <marker
                    key={c}
                    id={`canva-arrow-${c}`}
                    viewBox="0 0 10 10"
                    refX="8.5"
                    refY="5"
                    markerWidth="7"
                    markerHeight="7"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1 L 9 5 L 0 9 z" fill={fill} />
                  </marker>
                );
              })}
            </defs>

            {renderedEdges.map(({ edge, path, mx, my }) => {
              const isSelected = selectedEdgeId === edge.id;
              const isHovered = hoveredEdgeId === edge.id;
              const inIdent = identResult !== null && pathEdgeSet.has(edge.id);
              const touchesFocus =
                activeNodeFocus !== null && (edge.source_id === activeNodeFocus || edge.target_id === activeNodeFocus);
              const dimmed =
                (identResult !== null && !inIdent) ||
                (identResult === null && activeNodeFocus !== null && !touchesFocus && !isSelected) ||
                (identResult === null && activeNodeFocus === null && selectedEdgeId !== null && !isSelected);

              const stroke = edgeColor(edge);
              const mKey =
                edge.has_conflict || edge.effect_sign === '-'
                  ? 'rose'
                  : edge.relation_kind === 'MODERATES'
                    ? 'amber'
                    : edge.relation_kind === 'TRADE_OFF'
                      ? 'violet'
                      : 'teal';

              const showLabel = isSelected || isHovered || (inIdent && Boolean(edge.condition_context));

              return (
                <g
                  key={edge.id}
                  style={{
                    opacity: dimmed ? 0.09 : isSelected || isHovered || touchesFocus || inIdent ? 0.96 : 0.45,
                    transition: 'opacity 180ms ease',
                    pointerEvents: 'auto',
                    cursor: 'pointer',
                  }}
                  onPointerDown={(ev) => ev.stopPropagation()}
                  onMouseEnter={() => setHoveredEdgeId(edge.id)}
                  onMouseLeave={() => setHoveredEdgeId(null)}
                  onClick={(ev) => {
                    ev.stopPropagation();
                    setSelectedEdgeId(edge.id);
                    setSelectedNodeId(null);
                    setSideTool('inspect');
                  }}
                >
                  <path d={path} fill="none" stroke="transparent" strokeWidth={18} />
                  <path
                    d={path}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={isSelected || isHovered || inIdent ? 3.4 : touchesFocus ? 2.6 : 1.9}
                    strokeDasharray={!edge.oriented && !inIdent ? '7 5' : undefined}
                    className={inIdent || isSelected ? 'causal-flow-active' : undefined}
                    markerEnd={`url(#canva-arrow-${mKey})`}
                  />
                  {showLabel && (
                    <g transform={`translate(${mx}, ${my})`}>
                      <rect
                        x={-66}
                        y={-14}
                        width={132}
                        height={28}
                        rx={14}
                        fill="var(--bg-surface)"
                        stroke={stroke}
                        strokeWidth={1.5}
                      />
                      <text
                        x={0}
                        y={5}
                        textAnchor="middle"
                        fontSize={13}
                        fontWeight={600}
                        fill="var(--text-primary)"
                      >
                        {(edge.has_conflict ? '存在分歧' : edge.relation_label).slice(0, 8)}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
          </svg>

          {/* Column Stage Headers in World Space */}
          {colHeaders.map((col) => {
            const acc = ACCENT_MAP[col.accent] || ACCENT_MAP.teal;
            return (
              <div
                key={col.index}
                style={{
                  position: 'absolute',
                  left: col.x,
                  top: col.y,
                  width: CARD_W,
                }}
                className="flex items-center justify-between rounded-2xl border px-4 py-2"
              >
                <span className="text-[15.5px] font-bold" style={{ color: acc.text }}>
                  {col.title}
                </span>
                <span
                  className="rounded-full px-2.5 py-0.5 text-[13px] font-semibold"
                  style={{ backgroundColor: acc.soft, color: acc.text }}
                >
                  {col.count}
                </span>
              </div>
            );
          })}

          {/* Draggable Canva-style Variable Cards */}
          {data.nodes.map((node) => {
            const pos = positions[node.id];
            if (!pos) return null;
            const acc = ACCENT_MAP[node.accent] || ACCENT_MAP.teal;
            const isSelected = selectedNodeId === node.id;
            const isMustControl = mustControlSet.has(node.id);
            const isTrap = trapSet.has(node.id);
            const isInPath = pathNodeSet.has(node.id);

            const dimmed =
              (identResult !== null && !isInPath && !isMustControl && !isTrap) ||
              (identResult === null && connectedNodeIds !== null && !connectedNodeIds.has(node.id)) ||
              (identResult === null &&
                selectedEdge !== null &&
                selectedEdge.source_id !== node.id &&
                selectedEdge.target_id !== node.id);

            const simVal =
              sideTool === 'simulate' && simResult?.values?.[node.id] !== undefined
                ? simResult.values[node.id]
                : null;

            return (
              <div
                key={node.id}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  dragNodeRef.current = {
                    id: node.id,
                    mx: e.clientX,
                    my: e.clientY,
                    ox: pos.x,
                    oy: pos.y,
                    moved: false,
                  };
                }}
                onMouseEnter={() => setHoveredNodeId(node.id)}
                onMouseLeave={() => setHoveredNodeId(null)}
                style={{
                  position: 'absolute',
                  left: pos.x,
                  top: pos.y,
                  width: CARD_W,
                  minHeight: CARD_H,
                  pointerEvents: 'auto',
                  opacity: dimmed ? 0.2 : 1,
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: isTrap
                    ? 'var(--accent-rose)'
                    : isMustControl
                      ? 'var(--tier-charter)'
                      : isSelected || isInPath
                        ? acc.text
                        : 'var(--border-subtle)',
                  borderWidth: isSelected || isInPath || isMustControl || isTrap ? 2.5 : 1.5,
                  boxShadow: isSelected ? 'var(--shadow-float)' : 'var(--shadow-card)',
                  transition: 'opacity 180ms ease, box-shadow 180ms ease',
                }}
                className="cursor-pointer rounded-2xl border p-4"
              >
                {/* Top Accent Bar */}
                <div
                  className="mb-2 h-1.5 w-10 rounded-full"
                  style={{ backgroundColor: acc.text }}
                />

                <div className="line-clamp-2 text-[15.5px] font-bold leading-snug" style={{ color: 'var(--text-primary)' }}>
                  {node.name}
                </div>

                <div className="mt-1.5 flex items-center justify-between text-[13.5px]" style={{ color: 'var(--text-muted)' }}>
                  <span>{node.unit}</span>
                  {simVal !== null ? (
                    <span className="rounded-md px-2 py-0.5 text-[14.5px] font-bold" style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}>
                      {simVal}
                    </span>
                  ) : (
                    <span>{node.degree} 条关联</span>
                  )}
                </div>

                {/* Control / Trap Floating Chip */}
                {isMustControl && (
                  <span
                    className="absolute -top-3.5 right-3 rounded-full px-3 py-0.5 text-[13px] font-bold text-white shadow"
                    style={{ backgroundColor: 'var(--tier-charter)' }}
                  >
                    必须控制
                  </span>
                )}
                {isTrap && (
                  <span
                    className="absolute -top-3.5 right-3 rounded-full px-3 py-0.5 text-[13px] font-bold text-white shadow"
                    style={{ backgroundColor: 'var(--accent-rose)' }}
                  >
                    切勿误控
                  </span>
                )}
              </div>
            );
          })}
        </div>

        {/* BOTTOM FLOATING CANVA TOOLBAR (compact single-row pill) */}
        <div
          onPointerDown={(e) => e.stopPropagation()}
          className="glass-panel absolute bottom-5 left-1/2 z-20 flex max-w-[calc(100%-32px)] -translate-x-1/2 flex-nowrap items-center gap-1.5 overflow-x-auto whitespace-nowrap rounded-2xl px-3 py-2"
        >
          {/* Zoom Controls */}
          <div className="flex items-center gap-1">
            <button
              onClick={() => setCam((c) => ({ ...c, scale: Math.max(0.28, c.scale * 0.85) }))}
              title="缩小"
              className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-xl"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
            >
              <Minus className="h-4 w-4" />
            </button>
            <button
              onClick={() => fitToView(positions)}
              title="适配全图"
              className="min-w-[58px] cursor-pointer rounded-xl px-2 py-1.5 text-center text-[14px] font-semibold"
              style={{ color: 'var(--text-primary)' }}
            >
              {Math.round(cam.scale * 100)}%
            </button>
            <button
              onClick={() => setCam((c) => ({ ...c, scale: Math.min(2.0, c.scale * 1.18) }))}
              title="放大"
              className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-xl"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
            >
              <Plus className="h-4 w-4" />
            </button>
            <button
              onClick={() => fitToView(positions)}
              title="适配全图"
              className="flex h-9 cursor-pointer items-center gap-1 rounded-xl px-3 text-[14px] font-medium"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
            >
              <Maximize2 className="h-4 w-4" />
              全览
            </button>
            <button
              onClick={() => {
                const fresh = computeInitialPositions(data.nodes);
                setPositions(fresh);
                fitToView(fresh);
              }}
              title="重新整理布局"
              className="flex h-9 cursor-pointer items-center gap-1 rounded-xl px-3 text-[14px] font-medium"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
            >
              <LayoutGrid className="h-4 w-4" />
              整理
            </button>
          </div>

          <div className="h-6 w-px" style={{ backgroundColor: 'var(--border-subtle)' }} />

          {/* Density Filter (Essential for 36-node / 149-edge graphs!) */}
          <div className="flex items-center gap-1">
            <Filter className="mr-1 h-4 w-4" style={{ color: 'var(--text-muted)' }} />
            {[
              { key: 'backbone', label: '精简主干' },
              { key: 'all', label: `全部 (${data.edges.length})` },
              { key: 'conflict', label: '仅看争议' },
            ].map((opt) => {
              const active = density === opt.key;
              return (
                <button
                  key={opt.key}
                  onClick={() => setDensity(opt.key as DensityMode)}
                  className="cursor-pointer rounded-xl px-3 py-1.5 text-[14px] font-semibold transition-colors"
                  style={{
                    backgroundColor: active ? 'var(--tier-causal)' : 'var(--bg-subtle)',
                    color: active ? '#ffffff' : 'var(--text-secondary)',
                  }}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          <div className="h-6 w-px" style={{ backgroundColor: 'var(--border-subtle)' }} />

          {/* Interactive Tools */}
          <button
            onClick={() => setSideTool((cur) => (cur === 'control' ? null : 'control'))}
            className="flex h-9 cursor-pointer items-center gap-1.5 rounded-xl px-3.5 text-[14px] font-semibold"
            style={{
              backgroundColor: sideTool === 'control' ? 'var(--tier-charter)' : 'var(--tier-charter-soft)',
              color: sideTool === 'control' ? '#ffffff' : 'var(--tier-charter)',
            }}
          >
            <ShieldCheck className="h-4 w-4" />
            实验控制分析
          </button>

          {data.simulation.available && (
            <button
              onClick={() => setSideTool((cur) => (cur === 'simulate' ? null : 'simulate'))}
              className="flex h-9 cursor-pointer items-center gap-1.5 rounded-xl px-3.5 text-[14px] font-semibold"
              style={{
                backgroundColor: sideTool === 'simulate' ? 'var(--tier-hypothesis)' : 'var(--tier-hypothesis-soft)',
                color: sideTool === 'simulate' ? '#ffffff' : 'var(--tier-hypothesis)',
              }}
            >
              <Sliders className="h-4 w-4" />
              条件试算
            </button>
          )}
        </div>
      </div>

      {/* RIGHT: INTEGRATED DOCKED SIDE INSPECTOR (NOT A FLOATING POPUP!) */}
      {sideTool && (
        <aside
          className="flex w-[400px] max-w-[90vw] shrink-0 flex-col border-l"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
        >
          {/* Inspector Header */}
          <div className="flex items-center justify-between border-b px-6 py-4" style={{ borderColor: 'var(--border-subtle)' }}>
            <h2 className="text-[18px] font-bold">
              {sideTool === 'control'
                ? '实验控制分析'
                : sideTool === 'simulate'
                  ? '条件变化试算'
                  : selectedEdge
                    ? '因果关系详情'
                    : '因素详情与上下游'}
            </h2>
            <button
              onClick={() => {
                setSideTool(null);
                setIdentResult(null);
              }}
              className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-xl"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="flex-1 space-y-5 overflow-y-auto px-6 py-5">
            {/* MODE 1: VARIABLE INSPECTOR */}
            {sideTool === 'inspect' && selectedNode && (
              <>
                <div className="space-y-2">
                  <span
                    className="inline-block rounded-full px-3 py-0.5 text-[13.5px] font-semibold"
                    style={{
                      backgroundColor: (ACCENT_MAP[selectedNode.accent] || ACCENT_MAP.teal).soft,
                      color: (ACCENT_MAP[selectedNode.accent] || ACCENT_MAP.teal).text,
                    }}
                  >
                    {selectedNode.category_label} · {selectedNode.unit}
                  </span>
                  <h3 className="text-[21px] font-bold leading-snug">{selectedNode.name}</h3>
                  {selectedNode.description && (
                    <p className="text-[15.5px] leading-[1.7]" style={{ color: 'var(--text-secondary)' }}>
                      {selectedNode.description}
                    </p>
                  )}
                </div>

                {/* Upstream Causes */}
                <div className="space-y-2">
                  <div className="flex items-center gap-1.5 text-[14.5px] font-bold" style={{ color: 'var(--text-secondary)' }}>
                    <ArrowDownLeft className="h-4 w-4" style={{ color: 'var(--tier-charter)' }} />
                    受哪些上游因素影响（{incidentEdgesForSelected.incoming.length}）
                  </div>
                  {incidentEdgesForSelected.incoming.length === 0 ? (
                    <p className="text-[14.5px]" style={{ color: 'var(--text-muted)' }}>
                      无上游输入，属于源头条件或独立手段。
                    </p>
                  ) : (
                    <div className="space-y-2">
                      {incidentEdgesForSelected.incoming.slice(0, 8).map((e) => (
                        <button
                          key={e.id}
                          onClick={() => {
                            setSelectedNodeId(e.source_id);
                            flyToNode(e.source_id);
                          }}
                          className="w-full cursor-pointer rounded-xl border p-3 text-left transition-colors hover:opacity-85"
                          style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)' }}
                        >
                          <div className="flex items-center justify-between gap-2 text-[15px] font-semibold">
                            <span className="truncate">{e.source_name}</span>
                            <span className="shrink-0 text-[13px]" style={{ color: edgeColor(e) }}>
                              {e.effect_sign_label}
                            </span>
                          </div>
                          {e.summary && (
                            <p className="mt-1 line-clamp-2 text-[14px]" style={{ color: 'var(--text-secondary)' }}>
                              {e.summary}
                            </p>
                          )}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                {/* Downstream Effects */}
                <div className="space-y-2">
                  <div className="flex items-center gap-1.5 text-[14.5px] font-bold" style={{ color: 'var(--text-secondary)' }}>
                    <ArrowUpRight className="h-4 w-4" style={{ color: 'var(--tier-causal)' }} />
                    直接影响哪些下游因素（{incidentEdgesForSelected.outgoing.length}）
                  </div>
                  {incidentEdgesForSelected.outgoing.length === 0 ? (
                    <p className="text-[14.5px]" style={{ color: 'var(--text-muted)' }}>
                      无进一步下游传导，属于最终结果指标。
                    </p>
                  ) : (
                    <div className="space-y-2">
                      {incidentEdgesForSelected.outgoing.slice(0, 8).map((e) => (
                        <button
                          key={e.id}
                          onClick={() => {
                            setSelectedNodeId(e.target_id);
                            flyToNode(e.target_id);
                          }}
                          className="w-full cursor-pointer rounded-xl border p-3 text-left transition-colors hover:opacity-85"
                          style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)' }}
                        >
                          <div className="flex items-center justify-between gap-2 text-[15px] font-semibold">
                            <span className="truncate">{e.target_name}</span>
                            <span className="shrink-0 text-[13px]" style={{ color: edgeColor(e) }}>
                              {e.effect_sign_label}
                            </span>
                          </div>
                          {e.summary && (
                            <p className="mt-1 line-clamp-2 text-[14px]" style={{ color: 'var(--text-secondary)' }}>
                              {e.summary}
                            </p>
                          )}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                {/* Spatial Links to Questions & Literature */}
                {selectedNode.linked_questions.length > 0 && (
                  <div className="space-y-2 border-t pt-4" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="flex items-center gap-1.5 text-[14.5px] font-bold" style={{ color: 'var(--tier-hypothesis)' }}>
                      <Lightbulb className="h-4 w-4" /> 关联核心问题
                    </div>
                    {selectedNode.linked_questions.map((q) => (
                      <button
                        key={q.id}
                        onClick={() => onJumpToQuestion(q.id)}
                        className="w-full cursor-pointer rounded-xl px-3.5 py-2.5 text-left text-[14.5px] font-medium hover:underline"
                        style={{ backgroundColor: 'var(--tier-hypothesis-soft)', color: 'var(--tier-hypothesis)' }}
                      >
                        {q.title}
                      </button>
                    ))}
                  </div>
                )}

                {selectedNode.linked_papers.length > 0 && (
                  <div className="space-y-2 border-t pt-4" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="flex items-center gap-1.5 text-[14.5px] font-bold" style={{ color: 'var(--tier-evidence)' }}>
                      <BookOpen className="h-4 w-4" /> 出处文献
                    </div>
                    {selectedNode.linked_papers.map((p) => (
                      <button
                        key={p.id}
                        onClick={() => onJumpToSource(p.id)}
                        className="w-full cursor-pointer rounded-xl px-3.5 py-2.5 text-left text-[14.5px] font-medium hover:underline"
                        style={{ backgroundColor: 'var(--tier-evidence-soft)', color: 'var(--tier-evidence)' }}
                      >
                        {p.title}（{p.year}）
                      </button>
                    ))}
                  </div>
                )}
              </>
            )}

            {/* MODE 2: EDGE INSPECTOR */}
            {sideTool === 'inspect' && selectedEdge && (
              <>
                <div className="space-y-2.5">
                  <div className="flex flex-wrap gap-2">
                    <span
                      className="rounded-full px-3 py-0.5 text-[13.5px] font-semibold"
                      style={{ backgroundColor: 'var(--tier-causal-soft)', color: 'var(--tier-causal)' }}
                    >
                      {selectedEdge.relation_label} · {selectedEdge.effect_sign_label}
                    </span>
                    <span
                      className="rounded-full px-3 py-0.5 text-[13.5px]"
                      style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
                    >
                      {selectedEdge.direction_label}
                    </span>
                  </div>
                  <h3 className="text-[19px] font-bold leading-snug">
                    {selectedEdge.source_name} → {selectedEdge.target_name}
                  </h3>
                  {selectedEdge.condition_context && (
                    <div className="rounded-xl px-3.5 py-2 text-[14px]" style={{ backgroundColor: 'var(--tier-charter-soft)', color: 'var(--tier-charter)' }}>
                      适用场景：{selectedEdge.condition_context}
                    </div>
                  )}
                  <p className="text-[15.5px] leading-[1.72]" style={{ color: 'var(--text-primary)' }}>
                    {selectedEdge.summary}
                  </p>
                </div>

                {selectedEdge.regime_split_hint && (
                  <div
                    className="flex items-start gap-2 rounded-2xl p-4 text-[14.5px]"
                    style={{ backgroundColor: 'var(--accent-rose-soft)', color: 'var(--accent-rose)' }}
                  >
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                    <span>{selectedEdge.regime_split_hint}</span>
                  </div>
                )}

                {selectedEdge.quotes.length > 0 && (
                  <div className="space-y-2.5 border-t pt-4" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="text-[14.5px] font-bold" style={{ color: 'var(--text-secondary)' }}>
                      原文依据
                    </div>
                    {selectedEdge.quotes.map((q, idx) => (
                      <button
                        key={idx}
                        onClick={() => onJumpToSource(q.paper_id)}
                        className="w-full cursor-pointer rounded-2xl border p-4 text-left"
                        style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)' }}
                      >
                        <p className="text-[15px] italic leading-relaxed">“{q.quote}”</p>
                        <div className="mt-2 text-[13.5px] font-semibold" style={{ color: 'var(--tier-evidence)' }}>
                          查看文献：{q.paper_title} {q.year ? `(${q.year})` : ''}
                        </div>
                      </button>
                    ))}
                  </div>
                )}

                {selectedEdge.supporting_papers.length > 0 && selectedEdge.quotes.length === 0 && (
                  <div className="space-y-2 border-t pt-4" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="text-[14.5px] font-bold" style={{ color: 'var(--text-secondary)' }}>
                      支撑文献
                    </div>
                    {selectedEdge.supporting_papers.map((p) => (
                      <button
                        key={p.id}
                        onClick={() => onJumpToSource(p.id)}
                        className="w-full cursor-pointer rounded-xl px-3.5 py-2.5 text-left text-[14.5px] font-medium hover:underline"
                        style={{ backgroundColor: 'var(--tier-evidence-soft)', color: 'var(--tier-evidence)' }}
                      >
                        {p.title}（{p.year}）
                      </button>
                    ))}
                  </div>
                )}
              </>
            )}

            {/* MODE 3: EXPERIMENT CONTROL HELPER */}
            {sideTool === 'control' && (
              <div className="space-y-4">
                <p className="text-[15px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                  选择你想调整的<strong>原因因素</strong>和关心的<strong>结果指标</strong>，系统会在左侧画布上标出必须控制的干扰项。
                </p>
                <div className="space-y-3">
                  <div>
                    <label className="mb-1.5 block text-[14px] font-semibold">干预因素（原因）</label>
                    <select
                      value={treatmentId}
                      onChange={(e) => setTreatmentId(e.target.value)}
                      className="w-full cursor-pointer rounded-xl border px-3.5 py-2.5 text-[15px]"
                      style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-subtle)', color: 'var(--text-primary)' }}
                    >
                      {data.nodes.map((n) => (
                        <option key={n.id} value={n.id}>
                          {n.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1.5 block text-[14px] font-semibold">关注指标（结果）</label>
                    <select
                      value={outcomeId}
                      onChange={(e) => setOutcomeId(e.target.value)}
                      className="w-full cursor-pointer rounded-xl border px-3.5 py-2.5 text-[15px]"
                      style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-subtle)', color: 'var(--text-primary)' }}
                    >
                      {data.nodes.map((n) => (
                        <option key={n.id} value={n.id}>
                          {n.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <button
                    onClick={handleRunIdentify}
                    disabled={identLoading || treatmentId === outcomeId}
                    className="w-full cursor-pointer rounded-xl py-2.5 text-[15px] font-semibold text-white disabled:opacity-50"
                    style={{ backgroundColor: 'var(--tier-causal)' }}
                  >
                    {identLoading ? '分析中…' : '在图谱上标出控制项'}
                  </button>
                </div>

                {identResult && (
                  <div
                    className="space-y-3 rounded-2xl border p-4"
                    style={{
                      backgroundColor: identResult.identifiable ? 'var(--tier-causal-soft)' : 'var(--accent-rose-soft)',
                      borderColor: identResult.identifiable ? 'var(--tier-causal-border)' : 'var(--accent-rose-border)',
                    }}
                  >
                    <div className="flex items-center gap-2 text-[15px] font-bold" style={{ color: identResult.identifiable ? 'var(--tier-causal)' : 'var(--accent-rose)' }}>
                      {identResult.identifiable ? <ShieldCheck className="h-5 w-5" /> : <ShieldAlert className="h-5 w-5" />}
                      {identResult.method_label}
                    </div>
                    <p className="text-[15px] leading-relaxed">{identResult.guidance}</p>
                    {identResult.must_control.length > 0 && (
                      <div className="flex flex-wrap gap-2">
                        {identResult.must_control.map((m) => (
                          <button
                            key={m.id}
                            onClick={() => flyToNode(m.id)}
                            className="cursor-pointer rounded-lg px-2.5 py-1 text-[13.5px] font-semibold text-white"
                            style={{ backgroundColor: 'var(--tier-charter)' }}
                          >
                            必控：{m.name}
                          </button>
                        ))}
                      </div>
                    )}
                    {identResult.forbidden_traps.length > 0 && (
                      <div className="flex flex-wrap gap-2">
                        {identResult.forbidden_traps.map((f) => (
                          <button
                            key={f.id}
                            onClick={() => flyToNode(f.id)}
                            className="cursor-pointer rounded-lg px-2.5 py-1 text-[13.5px] font-semibold text-white"
                            style={{ backgroundColor: 'var(--accent-rose)' }}
                          >
                            切勿误控：{f.name}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {data.priority_tests.length > 0 && (
                  <div className="space-y-2.5 border-t pt-4" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="flex items-center gap-1.5 text-[14.5px] font-bold" style={{ color: 'var(--tier-charter)' }}>
                      <Compass className="h-4 w-4" /> 最值得优先验证的因素
                    </div>
                    {data.priority_tests.slice(0, 3).map((pt) => (
                      <button
                        key={pt.node_id}
                        onClick={() => {
                          setSelectedNodeId(pt.node_id);
                          setSideTool('inspect');
                          flyToNode(pt.node_id);
                        }}
                        className="w-full cursor-pointer rounded-xl border p-3 text-left"
                        style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)' }}
                      >
                        <div className="text-[15px] font-bold">{pt.node_name}</div>
                        <p className="mt-1 text-[14px]" style={{ color: 'var(--text-secondary)' }}>
                          {pt.reason}
                        </p>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* MODE 4: INTERACTIVE CONDITION SIMULATOR */}
            {sideTool === 'simulate' && data.simulation.available && (
              <div className="space-y-4">
                <p className="text-[15px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                  拖动滑块改变条件，左侧画布上的中间过程和结果数值会实时变化。
                </p>
                <div className="space-y-3">
                  {data.simulation.controls.map((ctrl) => {
                    const val = simInputs[ctrl.id] ?? ctrl.default;
                    return (
                      <div key={ctrl.id} className="rounded-xl p-3.5" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                        <div className="mb-1.5 flex items-center justify-between text-[14.5px]">
                          <span className="font-semibold">{ctrl.name}</span>
                          <span className="font-bold" style={{ color: 'var(--tier-evidence)' }}>
                            {ctrl.unit === '比例' ? `${Math.round(val * 100)}%` : val.toFixed(2)}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={ctrl.min}
                          max={ctrl.max}
                          step={ctrl.step}
                          value={val}
                          onChange={(e) => setSimInputs((p) => ({ ...p, [ctrl.id]: Number(e.target.value) }))}
                          className="w-full accent-indigo-600"
                        />
                      </div>
                    );
                  })}
                </div>
                {simResult && (
                  <div className="space-y-2 border-t pt-4" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="flex items-center gap-1.5 text-[14.5px] font-bold" style={{ color: 'var(--tier-causal)' }}>
                      <FlaskConical className="h-4 w-4" /> 预测响应结果
                    </div>
                    <div className="grid grid-cols-2 gap-2.5">
                      {simResult.outputs.map((out) => (
                        <div key={out.id} className="rounded-xl p-3" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                          <div className="text-[13.5px]" style={{ color: 'var(--text-muted)' }}>
                            {out.name}
                          </div>
                          <div className="mt-1 text-[20px] font-bold" style={{ color: 'var(--tier-causal)' }}>
                            {out.value}{' '}
                            <span className="text-[13px] font-normal" style={{ color: 'var(--text-muted)' }}>
                              {out.unit}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </aside>
      )}
    </div>
  );
}
