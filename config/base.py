from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict


class InferenceBaseConfig(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        protected_namespaces=(),
    )

    def save(self, path: str | Path) -> None:
        from omegaconf import OmegaConf

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(self.model_dump(mode="json")), path)
