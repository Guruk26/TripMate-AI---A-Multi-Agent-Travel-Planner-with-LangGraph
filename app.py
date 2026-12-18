from pathlib import Path
import traceback
import uvicorn

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from backend import run_travel_agent

# Resolve the directory containing this file so static/template paths work regardless of cwd
BASE_DIR = Path(__file__).resolve().parent

# Initialize the FastAPI application with metadata used by OpenAPI docs (/docs)
app = FastAPI(
    title="TripMate AI",
    description="LangGraph Multi-Agent Travel Planner with FastAPI Frontend",
    version="1.0.0"
)

# Serve CSS, JS, and images from ./static under the /static URL prefix
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)

# Configure Jinja2 HTML template rendering from ./templates
templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)


class TravelRequest(BaseModel):
    """Request payload schema for the travel planner API."""
    message: str
    thread_id: str | None = None  # Optional session ID for persistent LangGraph memory


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the main web UI page."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.post("/api/travel")
async def travel_planner(request_data: TravelRequest):
    """Run the multi-agent travel workflow and return structured results."""
    try:
        # Reject blank or whitespace-only prompts before invoking the graph
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty."
                }
            )

        # Execute the LangGraph pipeline (note: synchronous call inside async route)
        result = run_travel_agent(
            user_input=user_message,
            thread_id=request_data.thread_id
        )

        # Return agent outputs and session metadata to the frontend
        return JSONResponse(
            content={
                "success": True,
                "thread_id": result["thread_id"],
                "answer": result["answer"],
                "flight_results": result["flight_results"],
                "hotel_results": result["hotel_results"],
                "itinerary": result["itinerary"],
                "llm_calls": result["llm_calls"],
            }
        )

    except Exception as e:
        # Log full stack trace to server console for debugging, then return JSON error
        print("ERROR:", e)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )


@app.get("/health")
async def health_check():
    """Lightweight liveness endpoint for monitoring and deployment checks."""
    return {
        "status": "ok",
        "message": "AI Travel Planner API is running"
    }


@app.get("/favicon.ico")
async def favicon():
    """Return an empty JSON response to suppress browser favicon 404 noise."""
    return JSONResponse(content={})


if __name__ == "__main__":
    # Start local dev server with auto-reload (expects this file to be named app.py)
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )