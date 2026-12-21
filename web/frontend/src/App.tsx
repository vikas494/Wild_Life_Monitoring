import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Compass,
  Database,
  FileSearch,
  FlaskConical,
  Leaf,
  ShieldCheck,
  UploadCloud,
} from "lucide-react";
import { api } from "./api";
import type { HealthResponse } from "./types";
import { AnalyzePage } from "./pages/AnalyzePage";
import { OverviewPage } from "./pages/OverviewPage";
import { ExplorerPage } from "./pages/ExplorerPage";
import { ClustersPage } from "./pages/ClustersPage";
import { HitlStoresPage } from "./pages/HitlStoresPage";
import { AuditPage } from "./pages/AuditPage";
import { GhostPopulationLabPage } from "./pages/GhostPopulationLabPage";

type ViewId = "analyze" | "overview" | "explorer" | "clusters" | "hitl" | "audit" | "ghost";

const NAV_ITEMS: { id: ViewId; label: string; icon: React.ReactNode; badge?: string }[] = [
  { id: "analyze", label: "Analyze / Field Upload", icon: <UploadCloud className="w-4 h-4" /> },
  { id: "overview", label: "Overview & Trends", icon: <BarChart3 className="w-4 h-4" /> },
  { id: "explorer", label: "Observations Explorer", icon: <FileSearch className="w-4 h-4" /> },
  { id: "clusters", label: "Unknown Clusters", icon: <FlaskConical className="w-4 h-4" /> },
  { id: "hitl", label: "HITL Stores", icon: <Database className="w-4 h-4" /> },
  { id: "audit", label: "Model & Data Audit", icon: <ShieldCheck className="w-4 h-4" /> },
  { id: "ghost", label: "Ghost Population Lab", icon: <Compass className="w-4 h-4" />, badge: "OFFLINE" },
];

export function App() {
  const [view, setView] = useState<ViewId>("analyze");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [knownSpecies, setKnownSpecies] = useState<string[]>([
    "esc_cat",
    "esc_chirping_birds",
    "esc_frog",
    "esc_insects",
    "esc_rooster",
  ]);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
    api
      .modelInfo()
      .then((m) => {
        const sp = Object.values(m?.model_config?.id2species || {}) as string[];
        if (sp.length > 0) setKnownSpecies(sp);
      })
      .catch(() => {});
  }, []);

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-[#070d0c] text-slate-100">
      {/* Persistent Sidebar */}
      <aside className="w-full md:w-64 bg-[#0a1412] border-b md:border-b-0 md:border-r border-slate-800/80 flex flex-col justify-between shrink-0">
        <div>
          <div className="p-5 border-b border-slate-800/80 flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-lg bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center">
              <Leaf className="w-5 h-5 text-emerald-400" />
            </div>
            <div>
              <h1 className="text-sm font-bold text-white leading-tight">Beyond the Canopy</h1>
              <p className="text-[11px] text-emerald-400/90">Ooty Hacks 2026 • Mission 02</p>
            </div>
          </div>

          <nav className="p-3 space-y-1">
            {NAV_ITEMS.map((item) => {
              const active = view === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setView(item.id)}
                  className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-xs font-medium transition ${
                    active
                      ? "bg-emerald-600/20 text-emerald-300 border border-emerald-500/30"
                      : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/40"
                  }`}
                >
                  {item.icon}
                  <span className="flex-1 text-left">{item.label}</span>
                  {item.badge && (
                    <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 font-bold">
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        {/* System Health Footer */}
        <div className="p-4 border-t border-slate-800/80 text-[11px] space-y-1.5">
          <div className="flex items-center justify-between text-slate-400">
            <span className="flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-emerald-400" /> Backend
            </span>
            <span className={health?.status === "ok" ? "text-emerald-400" : "text-amber-400"}>
              {health ? `${health.status} (${health.device})` : "offline"}
            </span>
          </div>
          <div className="flex items-center justify-between text-slate-400">
            <span>Database</span>
            <span className={health?.db_connected ? "text-emerald-400" : "text-rose-400"}>
              {health?.db_backend || "—"}
            </span>
          </div>
          <div className="flex items-center justify-between text-slate-400">
            <span>Adaption Key</span>
            <span className={health?.adaption_configured ? "text-emerald-400" : "text-slate-400"}>
              {health?.adaption_configured ? "configured" : "fallback mode"}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 p-5 md:p-8 max-w-7xl w-full mx-auto overflow-y-auto">
        {view === "analyze" && <AnalyzePage knownSpecies={knownSpecies} />}
        {view === "overview" && <OverviewPage />}
        {view === "explorer" && <ExplorerPage knownSpecies={knownSpecies} />}
        {view === "clusters" && <ClustersPage />}
        {view === "hitl" && <HitlStoresPage />}
        {view === "audit" && <AuditPage />}
        {view === "ghost" && <GhostPopulationLabPage />}
      </main>
    </div>
  );
}

export default App;
