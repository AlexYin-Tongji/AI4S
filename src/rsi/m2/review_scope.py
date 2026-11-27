"""Carry scientific objections and the exact reviewed candidates between M2 revisions."""

from __future__ import annotations

from dataclasses import dataclass

from rsi.anchor.ledger import canonical_hash
from rsi.m2.schemas import AdversarialCritiqueReport, CritiqueFinding, FindingDraft, HypothesisSetDraft


def issue_id(hid: str, finding: FindingDraft) -> str:
    return "I-" + canonical_hash([hid, finding.category, finding.message]).split(":")[1][:12]


@dataclass
class ReviewedDraft:
    draft: HypothesisSetDraft
    report: AdversarialCritiqueReport
    stalled: int = 0

    @property
    def blockers(self) -> dict[str, CritiqueFinding]:
        return {
            f.issue_id or issue_id(self.report.alias_map[f.candidate_alias], f): f
            for f in self.report.findings
            if f.severity == "HIGH" and f.candidate_alias in self.report.alias_map
        }

    def supports_followup(self, current: HypothesisSetDraft) -> bool:
        prior_ids = {h.hid for h in self.draft.competing_hypotheses}
        return bool(self.blockers) and (
            self.report.verdict == "MAJOR_REVISION_REQUIRED"
            and set(self.report.alias_map.values()) == prior_ids
            and len(self.report.alias_map) == len(prior_ids)
            and all(f.candidate_alias in self.report.alias_map for f in self.report.findings if f.severity == "HIGH")
            and {h.hid for h in current.competing_hypotheses} == prior_ids
        )

    @property
    def targeted_hids(self) -> set[str]:
        return {self.report.alias_map[f.candidate_alias] for f in self.blockers.values()}

    @property
    def needs_group_revision(self) -> bool:
        return any(f.scope == "shared_contract" and f.contract_change in {"input_columns", "response_mode", "candidate_roles"}
                   for f in self.blockers.values())

    @property
    def can_reweight(self) -> bool:
        return any(f.contract_change == "prior_allocation" or f.category == "STRAWMAN_H0" for f in self.blockers.values())

    def changed_hids(self, current: HypothesisSetDraft) -> set[str]:
        previous = {h.hid: h for h in self.draft.competing_hypotheses}
        return {h.hid for h in current.competing_hypotheses if previous.get(h.hid) != h}

    def changed_fields(self, current: HypothesisSetDraft) -> dict[str, set[str]]:
        previous = {h.hid: h.model_dump() for h in self.draft.competing_hypotheses}
        return {h.hid: {field for field, value in h.model_dump().items() if previous[h.hid][field] != value}
                for h in current.competing_hypotheses}

    def shared_change(self, current: HypothesisSetDraft) -> bool:
        if self.draft.probe is None or current.probe is None:
            return self.draft.probe != current.probe
        return bool(self.changed_rows(current))

    def changed_rows(self, current: HypothesisSetDraft) -> set[int]:
        old, new = self.draft.probe, current.probe
        if not new:
            return set()
        if not old or (old.columns, old.response_mode, old.binary_outcome_labels) != (
            new.columns, new.response_mode, new.binary_outcome_labels
        ):
            return set(range(1, len(new.rows) + 1))
        # Include removed rows when resuming older drafts that predate the append/update patch format.
        return {i + 1 for i in range(max(len(old.rows), len(new.rows)))
                if i >= len(new.rows) or i >= len(old.rows) or
                (old.rows[i], old.row_labels[i]) != (new.rows[i], new.row_labels[i])}

    def repair_instructions(self) -> str:
        instructions = [
            f"[{key}] {self.report.alias_map[f.candidate_alias]}：{f.message} 验收条件：{f.suggestion}"
            for key, f in self.blockers.items()
        ]
        instructions += [f"{check.issue_id} 本轮实核：{check.evidence}"
                         for check in self.report.checks if check.status == "OPEN"]
        if self.stalled >= 2:
            instructions.append("此前修补没有关闭核心问题。请改用更简单、能直接执行的证伪预测或配对条件；"
                                "必要时替换该候选的机理表达，保留原研究问题与其他已通过的候选。")
        return "\n".join(instructions)
