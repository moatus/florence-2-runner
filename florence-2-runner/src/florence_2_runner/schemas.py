"""Request and response schemas for the Florence-2 runner."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field


class ImageReference(BaseModel):
    type: Literal["url", "base64", "data_url", "path"] = "url"
    value: str


class VisionAnalyzeRequest(BaseModel):
    input: Optional[Dict[str, Any]] = None
    image: Optional[Union[str, ImageReference, List[Union[str, ImageReference]]]] = None
    images: Optional[List[Union[str, ImageReference]]] = None
    prompt: Optional[str] = None
    task: Optional[str] = None
    text: Optional[str] = None
    classes: Any = None
    region: Any = None
    parameters: Optional[Dict[str, Any]] = None
    frame_metadata: Any = None
    model: Optional[str] = None
    model_id: Optional[str] = None
    max_new_tokens: Optional[int] = None
    include_raw_response: bool = False


class LMMInferenceRequest(BaseModel):
    image: Union[str, ImageReference, List[Union[str, ImageReference]]]
    prompt: Optional[str] = None
    model_id: Optional[str] = None
    model: Optional[str] = None
    max_new_tokens: Optional[int] = None
    enable_thinking: Optional[bool] = None


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, Any]]
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = None
    stream: bool = False
    user: Optional[str] = None


class FlorenceAnalysisRequest(BaseModel):
    image: Union[str, ImageReference]
    prompt: str = Field(default="<CAPTION>")
    model: str
    max_new_tokens: int
    include_raw_response: bool = False
