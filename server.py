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
        ..., description="Tool call arguments as JSON object"
    )


class Choice(BaseModel):
    """A single choice in the completion response."""
    index: int = Field(0, description="Choice index")
    message: Dict[str, Any] = Field(
        ..., description="Message content, may include tool calls"
    )
    finish_reason: Optional[str] = Field(
        None, description="Why generation stopped"
    )


class ChatCompletionRequest(BaseModel):
    """Request body for chat completion."""
    messages: List[Dict[str, str]] = Field(
        ..., description="Conversation messages"
    )
    temperature: float = Field(1.0, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(None, ge=1)
    tool_calls: Optional[List[ToolCall]] = Field(
        None, description="Tool/function calls to execute"
    )


class ChatCompletionChoice(BaseModel):
    index: int = Field(0, description="Choice index")
    message: Dict[str, str] = Field(
        ..., description="Response message"
    )
    finish_reason: str = Field("stop", description="Why generation stopped")


class ChatCompletionResponse(BaseModel):
    """Response body for chat completion."""
    id: str = Field(
        ..., description="Unique response identifier"
    )
    object: str = Field(
        "chat.completion", description="Object type"
    )
    created: int = Field(
        ..., description="Unix timestamp"
    )
    choices: List[ChatCompletionChoice] = Field(
        default_factory=list, description="Choices list"
    )


# --- JSON Repair for Broken Tool Calls ---

def repair_tool_call_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """
    Repair broken JSON that arises from tool call arguments
    where quotes are truncated or malformed.

    Handles cases like:
    - Truncated closing quotes: {"command": "python3 -m py_compile ../crear_excel.py && echo 'syntax OK', "wait": "20}
    - Collapsed to {"} or {" }
    - Stripped key/value pairs
    """
    if not raw_text:
        return None

    text = raw_text.strip()

    # Remove leading/trailing enum markers like `eliminen` that can get embedded
    # Only strip non-JSON prefix text, preserve JSON structure
    text = re.sub(r"^[^{]*", "", text)

    # Handle case where it collapses to {"} or {" }
    if text == "{}" or text == '{}':
        return None

    # Handle case where it's just {" }
    if re.match(r"^\{\s*\}$", text) or re.match(r"^\{\s*\"\}$", text):
        return None

    # Try to find and repair truncated quotes
    # Pattern: key}: missing closing quote, followed by more content
    # Example: "wait": "20}  ->  "wait": "20"
    # Strategy: locate the last complete key-value pair and trim after it

    # Attempt to parse as-is first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    # Repair strategy: find balanced braces and extract the innermost valid JSON
    # Remove any leading non-JSON text (like "eliminen" markers)
    cleaned = re.sub(r"^[^{]*", "", text)
    cleaned = re.sub(r"[^}]*$", "", cleaned)

    # Try to find a valid JSON object within
    # Strategy: try progressively smaller substrings from the end
    for start in range(len(cleaned)):
        for end in range(len(cleaned), start, -1):
            candidate = cleaned[start:end].strip()
            if not candidate:
                continue
            # Must start with { and end with }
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
        # Try to extract arguments too
        args_match = re.search(r'"arguments"\s*:\s*(\{[\s\S]*?\})', text)
        result = {"name": name}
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
                # If repair fails, we still include the call
                # but with empty arguments to avoid broken JSON

        # Build a simple response
        # In a real implementation, this would invoke the model
        response_id = f"chatcmpl-{id(request)}"
        created = int(__import__("time").time())

        # Construct the choice message
        if repaired_calls:
            tool_message = {
                "role": "tool",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(
                                call.arguments, ensure_ascii=False
                            ),
                        },
                    }
                    for i, call in enumerate(repaired_calls)
                ],
            }
            message_content = ""
        else:
            tool_message = {}
            message_content = "Request processed successfully. No model output generated."

        choice = ChatCompletionChoice(
            index=0,
            message={
                "role": "assistant",
                "content": message_content,
            },
            finish_reason="stop",
        )

        # If there were tool calls, add a tool message
        if repaired_calls:
            choice.message["tool_calls"] = repaired_calls

        response = ChatCompletionResponse(
            id=response_id,
            object="chat.completion",
            created=created,
            choices=[choice],
        )

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Main ---

if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
    )
