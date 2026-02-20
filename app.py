import os
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_tavily import TavilySearch, TavilyExtract, TavilyCrawl


app = FastAPI(title="Agent4s Tools API", version="1.0.0")


class SearchPayload(BaseModel):
    query: str
    max_results: int = 5
    topic: str = "general"
    search_depth: str = "advanced"
    include_raw_content: bool = False
    include_answer: bool = True
    include_domains: List[str] | None = None
    time_range: str | None = None


class ExtractPayload(BaseModel):
    urls: List[str]
    extract_depth: str = "advanced"


class CrawlPayload(BaseModel):
    url: str
    max_depth: int = 1
    max_breadth: int = 20
    extract_depth: str = "basic"
    select_paths: List[str] | None = None
    exclude_paths: List[str] | None = None


@app.get("/health")
def health_check():
    if not os.getenv("TAVILY_API_KEY"):
        raise HTTPException(status_code=500, detail="Missing TAVILY_API_KEY")
    return {"status": "ok"}


@app.post("/search")
def web_search(payload: SearchPayload):
    tool = TavilySearch(
        max_results=payload.max_results,
        topic=payload.topic,
        search_depth=payload.search_depth,
        include_raw_content=payload.include_raw_content,
        include_answer=payload.include_answer,
        include_domains=payload.include_domains,
        time_range=payload.time_range,
    )
    return tool.invoke({"query": payload.query})


@app.post("/extract")
def web_extract(payload: ExtractPayload):
    tool = TavilyExtract(extract_depth=payload.extract_depth)
    return tool.invoke({"urls": payload.urls})


@app.post("/crawl")
def web_crawl(payload: CrawlPayload):
    tool = TavilyCrawl()
    return tool.invoke(
        {
            "url": payload.url,
            "max_depth": payload.max_depth,
            "max_breadth": payload.max_breadth,
            "extract_depth": payload.extract_depth,
            "select_paths": payload.select_paths,
            "exclude_paths": payload.exclude_paths,
        }
    )
