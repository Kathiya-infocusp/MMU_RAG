import json
import asyncio
from typing import Dict, AsyncGenerator

async def format_sse(data: Dict) -> str:
    """Format data as Server-Sent Event"""
    json_data = json.dumps(data)
    return f"data: {json_data}\n\n"

async def stream_generator(pipeline, query: str) -> AsyncGenerator[str, None]:
    """Async generator for SSE streaming"""
    try:
        for response_chunk in pipeline.query_stream(query):
            sse_message = await format_sse(response_chunk)
            yield sse_message
            # Small delay to prevent overwhelming the client
            await asyncio.sleep(0.01)
    except Exception as e:
        # Send error message
        error_data = {
            "intermediate_steps": "",
            "final_report": f"Error: {str(e)}",
            "is_intermediate": False,
            "complete": True,
            "citations": []
        }
        yield await format_sse(error_data)