"""Typed request schemas (responses are documented in docs/api.md)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DepthRange(BaseModel):
    min: float = 0
    max: float = 1000


class RunParameters(BaseModel):
    numberOfScenes: int = Field(20, ge=1, le=59)
    alternative: Literal["two-sided", "greater", "less"] = "two-sided"
    seed: int = 2026
    numPermutations: int = Field(10_000, ge=1, le=200_000)
    responseMeasure: Literal["mean", "best"] = "mean"
    sceneIdList: list[int] | None = None
    includeNullDistribution: bool = True


class ExperimentConfiguration(BaseModel):
    neuronCount: Literal[1, 2]
    selectedNeuronIds: list[str]
    featureCount: Literal[1, 2]
    selectedFeatures: list[str]
    recordingDataset: str = "allen_brain_observatory_visual_coding_natural_scenes"
    recordingSessionIds: list[list[int]] = Field(
        default_factory=list, description="filled in by the server on validate/run")
    analysisType: str | None = None
    depthRanges: list[DepthRange] | None = None
    parameters: RunParameters = Field(default_factory=RunParameters)

    def as_dict(self) -> dict:
        d = self.model_dump()
        if d.get("depthRanges") is None:
            d["depthRanges"] = []
        return d


class QuestionsRequest(BaseModel):
    configuration: ExperimentConfiguration
    engine: Literal["grounded", "claude"] = "grounded"


class HypothesisRequest(BaseModel):
    configuration: ExperimentConfiguration
    question: str | None = None
    direction: Literal["two-sided", "greater", "less"] = "two-sided"
    engine: Literal["grounded", "claude"] = "grounded"


class InterpretRequest(BaseModel):
    experimentId: str
    hypothesis: dict | None = None
    alpha: float = Field(0.05, gt=0, lt=1)
    engine: Literal["grounded", "claude"] = "grounded"


class InvestigationSave(BaseModel):
    title: str = "Untitled investigation"
    state: dict
