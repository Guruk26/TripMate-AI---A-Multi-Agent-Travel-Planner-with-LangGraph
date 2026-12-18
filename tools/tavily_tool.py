"""
Web Search Tool using Tavily API
Used by the Hotel Agent in LangGraph to fetch real-time web results.
"""

# Import the official Tavily Python SDK to interact with the Tavily Search API
from tavily import TavilyClient
import os
from dotenv import load_dotenv

# Load environment variables from the .env file so TAVILY_API_KEY is accessible
load_dotenv()

# Initialize the Tavily client using the API key stored in your environment variables
client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)


def tavily_search(query: str) -> str:
    """
    Searches the web for the given query using Tavily and formats the top 5 results
    into a clean, readable string for the LLM to process.
    """
    # Execute the web search and limit the response to the top 5 most relevant pages
    response = client.search(
        query=query,
        max_results=5
    )

    # Initialize an empty list to hold the formatted search result strings
    results = []

    # Loop through the returned 'results' list, starting the numbering at 1
    for i, r in enumerate(response["results"], 1):
        # Safely extract the webpage title, URL, and text snippet (with fallback defaults)
        title   = r.get("title", "Unknown")
        url     = r.get("url", "")
        snippet = r.get("content", "").strip()
        
        # Truncate long snippets to 300 characters so the LLM prompt stays concise and fast.
        # `.rsplit(" ", 1)[0]` ensures we don't cut a word awkwardly in half.
        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "..."

        # Format each result as a numbered markdown block
        results.append(f"{i}. **{title}**\n   {url}\n   {snippet}")

    # Combine all formatted results into a single string separated by blank lines
    return "\n\n".join(results)
