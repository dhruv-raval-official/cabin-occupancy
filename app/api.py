"""FastAPI status API and live HTML dashboard for cabin-occupancy."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.state import CabinSnapshot, CabinStatus, StateStore


class CabinResponse(BaseModel):
    """Public JSON representation of a cabin's occupancy state."""

    id: str
    name: str
    status: CabinStatus
    people_count: int
    last_checked: datetime | None
    last_changed: datetime | None
    error: str | None = None

    @classmethod
    def from_snapshot(cls, snapshot: CabinSnapshot) -> CabinResponse:
        return cls(
            id=snapshot.id,
            name=snapshot.name,
            status=snapshot.status,
            people_count=snapshot.people_count,
            last_checked=snapshot.last_checked,
            last_changed=snapshot.last_changed,
            error=snapshot.error,
        )


class HealthResponse(BaseModel):
    """Service health summary."""

    status: str
    cabins_total: int
    cabins_occupied: int
    cabins_free: int
    cabins_unknown: int


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Cabin Occupancy Dashboard</title>
  <style>
    :root {
      --bg: #0f172a;
      --surface: #1e293b;
      --text: #f8fafc;
      --muted: #94a3b8;
      --free-bg: rgba(22, 163, 74, 0.16);
      --free-border: #22c55e;
      --free-badge: #16a34a;
      --occ-bg: rgba(220, 38, 38, 0.16);
      --occ-border: #ef4444;
      --occ-badge: #dc2626;
      --unk-bg: rgba(100, 116, 139, 0.18);
      --unk-border: #64748b;
      --unk-badge: #475569;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      padding: 1.25rem;
    }

    .container {
      max-width: 1080px;
      margin: 0 auto;
    }

    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      margin-bottom: 1.5rem;
      padding-bottom: 1rem;
      border-bottom: 1px solid #334155;
    }

    h1 {
      font-size: 1.5rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .meta {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      font-size: 0.875rem;
      color: var(--muted);
    }

    .privacy-pill {
      font-size: 0.75rem;
      color: #86efac;
      background: rgba(22, 163, 74, 0.15);
      border: 1px solid rgba(34, 197, 94, 0.4);
      padding: 0.25rem 0.6rem;
      border-radius: 999px;
    }

    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
      gap: 1rem;
    }

    .card {
      border-radius: 0.875rem;
      padding: 1.25rem;
      border: 2px solid var(--unk-border);
      background: var(--unk-bg);
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      transition: transform 0.15s ease;
    }

    .card.free {
      border-color: var(--free-border);
      background: var(--free-bg);
    }

    .card.occupied {
      border-color: var(--occ-border);
      background: var(--occ-bg);
    }

    .card.unknown {
      border-color: var(--unk-border);
      background: var(--unk-bg);
    }

    .card-top {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 0.5rem;
    }

    .cabin-name {
      font-size: 1.125rem;
      font-weight: 600;
      line-height: 1.3;
    }

    .badge {
      font-size: 0.75rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      padding: 0.25rem 0.6rem;
      border-radius: 999px;
      color: #fff;
      flex-shrink: 0;
    }

    .free .badge { background: var(--free-badge); }
    .occupied .badge { background: var(--occ-badge); }
    .unknown .badge { background: var(--unk-badge); }

    .count {
      font-size: 2rem;
      font-weight: 700;
      line-height: 1.1;
    }

    .count-label {
      font-size: 0.875rem;
      font-weight: 400;
      color: var(--muted);
      margin-left: 0.25rem;
    }

    .footer-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.85rem;
      color: var(--muted);
      margin-top: auto;
      padding-top: 0.25rem;
    }

    .error-msg {
      font-size: 0.8rem;
      color: #fca5a5;
      background: rgba(15, 23, 42, 0.55);
      padding: 0.45rem 0.6rem;
      border-radius: 0.4rem;
      word-break: break-word;
    }

    .empty-state {
      color: var(--muted);
      padding: 2rem;
      text-align: center;
      background: var(--surface);
      border-radius: 0.75rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Cabin Occupancy</h1>
      </div>
      <div class="meta">
        <span class="privacy-pill">Privacy-first: No video stored</span>
        <span id="last-sync">Updating...</span>
      </div>
    </header>

    <main id="cabins-grid" class="grid">
      <div class="empty-state">Loading cabin statuses...</div>
    </main>
  </div>

  <script>
    function formatHHMM(isoString) {
      if (!isoString) return "--:--";
      const d = new Date(isoString);
      if (Number.isNaN(d.getTime())) return "--:--";
      return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
    }

    function escapeHtml(value) {
      const div = document.createElement("div");
      div.textContent = String(value ?? "");
      return div.innerHTML;
    }

    function renderCabins(cabins) {
      const grid = document.getElementById("cabins-grid");
      if (!cabins || cabins.length === 0) {
        grid.innerHTML = '<div class="empty-state">No cabins configured.</div>';
        return;
      }

      grid.innerHTML = cabins.map((cabin) => {
        const status = ["free", "occupied", "unknown"].includes(cabin.status)
          ? cabin.status
          : "unknown";
        const count = Number(cabin.people_count ?? 0);
        const unit = count === 1 ? "person" : "people";
        const since = formatHHMM(cabin.last_changed);
        const checked = formatHHMM(cabin.last_checked);
        const errorHtml = cabin.error
          ? `<div class="error-msg">${escapeHtml(cabin.error)}</div>`
          : "";

        return `
          <article class="card ${status}">
            <div class="card-top">
              <h2 class="cabin-name">${escapeHtml(cabin.name)}</h2>
              <span class="badge">${escapeHtml(status)}</span>
            </div>
            <div class="count">
              ${count}<span class="count-label">${unit}</span>
            </div>
            ${errorHtml}
            <div class="footer-row">
              <span>since ${since}</span>
              <span>checked ${checked}</span>
            </div>
          </article>
        `;
      }).join("");
    }

    async function refreshDashboard() {
      try {
        const resp = await fetch("/api/cabins", { cache: "no-store" });
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        const cabins = await resp.json();
        renderCabins(cabins);
        const now = new Date();
        const timeStr = now.toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
          hour12: false,
        });
        document.getElementById("last-sync").textContent = "Refreshed " + timeStr;
      } catch (err) {
        document.getElementById("last-sync").textContent = "Sync failed";
      }
    }

    refreshDashboard();
    setInterval(refreshDashboard, 5000);
  </script>
</body>
</html>
"""


def create_app(state_store: StateStore, lifespan: Any = None) -> FastAPI:
    """Build the FastAPI application wired to an in-memory StateStore."""
    app = FastAPI(
        title="cabin-occupancy",
        version="0.1.0",
        description="Privacy-first local meeting cabin occupancy API and dashboard",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML)

    @app.get("/api/cabins", response_model=list[CabinResponse])
    def list_cabins() -> list[CabinResponse]:
        return [CabinResponse.from_snapshot(s) for s in state_store.list_cabins()]

    @app.get("/api/cabins/{cabin_id}", response_model=CabinResponse)
    def get_cabin(cabin_id: str) -> CabinResponse:
        snapshot = state_store.get_cabin(cabin_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail=f"Cabin '{cabin_id}' not found")
        return CabinResponse.from_snapshot(snapshot)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        cabins = state_store.list_cabins()
        return HealthResponse(
            status="ok",
            cabins_total=len(cabins),
            cabins_occupied=sum(1 for c in cabins if c.status == "occupied"),
            cabins_free=sum(1 for c in cabins if c.status == "free"),
            cabins_unknown=sum(1 for c in cabins if c.status == "unknown"),
        )

    return app
