import type { LayerKey } from '../types/api';

const LAYER_STYLES: Record<LayerKey, { bg: string; color: string; border: string; label: string }> = {
  charter: {
    bg: 'var(--tier-charter-soft)',
    color: 'var(--tier-charter)',
    border: 'var(--tier-charter-border)',
    label: '研究规范',
  },
  hypothesis: {
    bg: 'var(--tier-hypothesis-soft)',
    color: 'var(--tier-hypothesis)',
    border: 'var(--tier-hypothesis-border)',
    label: '问题与假设',
  },
  causal: {
    bg: 'var(--tier-causal-soft)',
    color: 'var(--tier-causal)',
    border: 'var(--tier-causal-border)',
    label: '因果图谱',
  },
  evidence: {
    bg: 'var(--tier-evidence-soft)',
    color: 'var(--tier-evidence)',
    border: 'var(--tier-evidence-border)',
    label: '文献与证据',
  },
};

export function getLayerStyle(layer: LayerKey) {
  return LAYER_STYLES[layer] || LAYER_STYLES.evidence;
}

export function LayerBadge({ layer, text }: { layer: LayerKey; text?: string }) {
  const s = getLayerStyle(layer);
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[14px] font-medium leading-none"
      style={{
        backgroundColor: s.bg,
        color: s.color,
        border: `1px solid ${s.border}`,
      }}
    >
      <span className="h-2 w-2 rounded-full" style={{ backgroundColor: s.color }} />
      {text || s.label}
    </span>
  );
}
