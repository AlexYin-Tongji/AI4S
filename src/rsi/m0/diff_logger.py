"""M0-5 Meta-Signal Logging: computes Delta_M0 and M0_Alignment_F1 for M6 meta-evolution."""

from __future__ import annotations

from typing import Any, Dict, List, Set

from rsi.evolve.trace_store import M0AlignmentDiff, MetaTraceStore, VariableMergeRecord
from rsi.kb.models import VariableNode
from rsi.m0.schemas import HumanRevisionPatch


def compute_alignment_diff(
    project_id: str,
    initial_nodes: List[VariableNode],
    final_nodes: List[VariableNode],
    initial_slot_defaults: Dict[str, str],
    final_slot_selections: Dict[str, str],
    applied_patches: List[HumanRevisionPatch],
    revision_rounds: int,
    uploaded_dataset_ids: List[str],
) -> M0AlignmentDiff:
    """Compute exact Delta_M0 and M0_Alignment_F1 (Section 1.4)."""
    init_ids: Set[str] = {n.node_id for n in initial_nodes if n.active}
    final_ids: Set[str] = {n.node_id for n in final_nodes if n.active}

    merges: List[VariableMergeRecord] = []
    merged_source_ids: Set[str] = set()
    merged_target_ids: Set[str] = set()
    e_dir_fix: List[Dict[str, str]] = []
    s_ban: List[str] = []

    for patch in applied_patches:
        for m in patch.merge_instructions:
            merges.append(
                VariableMergeRecord(merged_from=list(m.source_node_ids), merged_into=m.new_node_id)
            )
            merged_source_ids.update(m.source_node_ids)
            merged_target_ids.add(m.new_node_id)
        for fix in patch.edge_direction_fixes:
            e_dir_fix.append({"edge_id": fix.edge_id, "pag_endpoint": fix.pag_endpoint.value})
        s_ban.extend(patch.ban_source_ids)

    v_add = sorted((final_ids - init_ids) - merged_target_ids)
    v_del = sorted((init_ids - final_ids) - merged_source_ids)

    c_scope: Dict[str, Dict[str, Any]] = {}
    for slot_id, final_val in final_slot_selections.items():
        init_val = initial_slot_defaults.get(slot_id)
        if init_val != final_val:
            c_scope[slot_id] = {"draft": init_val, "human": final_val}

    # Exact F1 = 2 |V_M0 ∩ V_human| / (|V_M0| + |V_human|)
    # Note: nodes preserved directly (intersection) reflect first-shot structural alignment
    intersection = len(init_ids & final_ids)
    denom = len(init_ids) + len(final_ids)
    f1 = (2.0 * intersection / denom) if denom > 0 else 1.0

    return M0AlignmentDiff(
        project_id=project_id,
        revision_rounds=revision_rounds,
        v_add=v_add,
        v_del=v_del,
        v_merge=merges,
        c_scope=c_scope,
        e_dir_fix=e_dir_fix,
        s_ban=sorted(set(s_ban)),
        s_upload=list(uploaded_dataset_ids),
        alignment_f1=round(f1, 4),
        initial_var_count=len(init_ids),
        final_var_count=len(final_ids),
    )


class AlignmentDiffLogger:
    """Computes and persists M0_Alignment_Diff signals to MetaTraceStore."""

    def __init__(self, trace_store: MetaTraceStore) -> None:
        self.trace_store = trace_store

    def record(
        self,
        project_id: str,
        initial_nodes: List[VariableNode],
        final_nodes: List[VariableNode],
        initial_slot_defaults: Dict[str, str],
        final_slot_selections: Dict[str, str],
        applied_patches: List[HumanRevisionPatch],
        revision_rounds: int,
        uploaded_dataset_ids: List[str],
    ) -> M0AlignmentDiff:
        diff = compute_alignment_diff(
            project_id=project_id,
            initial_nodes=initial_nodes,
            final_nodes=final_nodes,
            initial_slot_defaults=initial_slot_defaults,
            final_slot_selections=final_slot_selections,
            applied_patches=applied_patches,
            revision_rounds=revision_rounds,
            uploaded_dataset_ids=uploaded_dataset_ids,
        )
        return self.trace_store.save_m0_diff(diff)
