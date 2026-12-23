"""
Auto-resume checkpoint manager.
Menyimpan stage yang sedang berjalan agar bisa
dilanjutkan setelah crash.
"""
import json
import os
from dataclasses import dataclass, asdict, field
from typing import Optional, List
from datetime import datetime


@dataclass
class PipelineState:
    stage: str                    # "sft" | "eval_sft" | "rlvr" | "eval_rlvr" | "done"
    sft_step: int = 0
    rlvr_step: int = 0
    last_eval_checkpoint: Optional[str] = None
    evaluated_checkpoints: List[str] = field(default_factory=list)
    started_at: str = ""
    updated_at: str = ""

    def __post_init__(self):
        if self.evaluated_checkpoints is None:
            self.evaluated_checkpoints = []
        if not self.started_at:
            self.started_at = datetime.now().isoformat()


class CheckpointManager:
    def __init__(self, state_path: str):
        self.state_path = state_path
        os.makedirs(os.path.dirname(state_path), exist_ok=True)

    def load(self) -> PipelineState:
        if os.path.exists(self.state_path):
            with open(self.state_path) as f:
                data = json.load(f)
            return PipelineState(**data)
        return PipelineState(stage="sft", started_at=datetime.now().isoformat())

    def save(self, state: PipelineState):
        state.updated_at = datetime.now().isoformat()
        with open(self.state_path, "w") as f:
            json.dump(asdict(state), f, indent=2)

    def mark_stage_done(self, state: PipelineState, stage: str):
        state.stage = stage
        self.save(state)
