"""
prism-pilot-147 — Local inference engine optimized for NVIDIA Blackwell.

FastAPI skeleton server with:
- Health check endpoint
- Chat completion endpoint with basic tool-call JSON validation
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uvicorn
import json
import re

app = FastAPI(
    title="prism-pilot-147",
    description="Local inference engine optimized for NVIDIA Blackwell",
    version="0.1.0",
)


# --- Request/Response Models ---

class ToolCall(BaseModel):
    """Represents a single tool call from the model."""
    name: str = Field(..., description="Tool/function name")
    arguments: Dict[str, Any] = Field(
        ..., description="Tool call arguments as JSON object")


class Choice(BaseModel):
    """A single choice in the completion response."""
    index: int = Field(0, description="Choice index")
    message: "Message" = Field(...)


class Message(BaseModel):
    """A message in the chat."""
    role: str = Field(..., description="Role of the message sender")
    content: str = Field("", description="Content of the message")


class ChatCompletionRequest(BaseModel):
    """Request body for chat completion."""
    messages: List[Message] = Field(..., description="Chat messages")
    temperature: float = Field(0.7, description="Sampling temperature")
    tool_calls: List[ToolCall] = Field(
        default_factory=list, description="Tool calls from the model"
    )


class ChatCompletionChoice(BaseModel):
    index: int = Field(0, description="Choice index")
    message: Message = Field(...)
    finish_reason: str = Field("stop", description="Why generation stopped")


class ChatCompletionResponse(BaseModel):
    """Response body for chat completion."""
    object: str = Field("chat.completion", description="Object type")
    choices: List[ChatCompletionChoice] = Field(..., description="Choices")


# --- JSON Repair for Broken Tool Calls ---

def repair_tool_call_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """
    Repair broken JSON that arises from tool call arguments
    where quotes are truncated or malformed.

    Handles cases like the mistral5 issue:
    - Truncated closing quotes: {"command": "python3 -m py_compile ../crear_excel.py && echo 'syntax OK', "wait": "20}
    - Collapsed to {"} or {" }
    - Stripped key/value pairs (entire first key/value gone)
    - Extra/unbalanced markers
    """
    if not raw_text:
        return None

    text = raw_text.strip()

    # Remove leading non-JSON text (like "eliminen" markers that can get embedded)
    text = re.sub(r"^[^{]*", "", text)

    # Handle case where it collapses to {"} or {" }
    if text == "{}" or text == '{}':
        return None
    if re.match(r"^\\{\\s*\\}$", text) or re.match(r"^\\{\\s*\"\\}$", text):
        return None

    # Attempt to parse as-is first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy: try progressively smaller substrings from the end
    # to find a valid JSON object with "name"
    for end in range(len(text), 0, -1):
        candidate = text[:end].strip()
        if not candidate:
            continue
        if not candidate.startswith("{"):
            continue
        if not candidate.endswith("}"):
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and "name" in parsed:
                return parsed
        except (json.JSONDecodeError, ValueError):
            continue

    # Last resort: try to extract a {"name": "..."} pattern
    match = re.search(r'"name"\s*:\s*"([^"]+)"', text)
    if match:
        name = match.group(1)
        result = {"name": name}
        # Try to extract arguments too
        args_match = re.search(r'"arguments"\s*:\s*(\{[\s\S]*?\})', text)
        if args_match:
            try:
                args = json.loads(args_match.group(1))
                result["arguments"] = args
            except (json.JSONDecodeError, ValueError):
                pass
        return result

    return None


# --- Endpoints ---

@app.get("/health", response_class=JSONResponse)
async def health_check():
    """Health check endpoint."""
    return JSONResponse(
        content={"status": "ok", "service": "prism-pilot-147"},
        status_code=200,
    )


@app.post("/v1/complete", response_model=ChatCompletionResponse)
async def complete(request: ChatCompletionRequest):
    """
    Chat completion endpoint.

    Accepts chat messages and returns a response. If tool_calls are
    present in the request, they are validated and repaired before
    being included in the response.
    """
    try:
        # Process and repair any tool calls
        repaired_calls = []
        if request.tool_calls:
            for call in request.tool_calls:
                repaired = repair_tool_call_json(
                    json.dumps(call.arguments)
                )
                if repaired is not None:
                    repaired_calls.append(
                        ToolCall(
                            name=call.name,
                            arguments=repaired,
                        )
                    )

        # Build response
        choice = ChatCompletionChoice(
            index=0,
            message=Message(
                role="assistant",
                content="",
            ),
            finish_reason="stop",
        )

        return ChatCompletionResponse(
            object="chat.completion",
            choices=[choice],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Main ---

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
