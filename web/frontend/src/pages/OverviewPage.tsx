import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { RefreshCw } from "lucide-react";
import { api } from "../api";

export const OverviewPage: React.FC = () => {
  const [trends, setTrends] = useState<any>(null);
  const [modelInfo, setModelInfo] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      const [t, m] = await Promise.all([api.trends(), api.modelInfo()]);
      setTrends(t);
      setModelInfo(m);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (loading && !trends) {
    return <div className="text-sm text-slate-400">Loading biodiversity trends...</div>;
  }

  const kpis = trends?.kpis || {};
  const metrics = modelInfo?.model_config?.metrics || {};

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-bold text-white">Overview & Biodiversity Trends</h2>
          <p className="text-sm text-slate-400">
            Real-time aggregations from PostgreSQL/Neon observations paired with bundle evaluation metrics.
          </p>
        </div>
        <button
          onClick={load}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0e1a17] border border-slate-700 text-xs text-slate-200 hover:border-emerald-500/50"
        >
          <RefreshCw className="w-3.5 h-3.5" /> Refresh
        </button>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        {[
          { label: "Total Observations", value: kpis.total_observations ?? 0, color: "text-white" },
          { label: "Known Detections", value: kpis.known_detections ?? 0, color: "text-emerald-400" },
          { label: "Unknown / Flagged", value: kpis.unknown_flagged ?? 0, color: "text-amber-400" },
          { label: "Noise Rejected", value: kpis.noise_rejected ?? 0, color: "text-rose-400" },
          { label: "Research Queue", value: kpis.research_queue_size ?? 0, color: "text-purple-400" },
        ].map((card) => (
          <div key={card.label} className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
            <div className="text-xs text-slate-400">{card.label}</div>
            <div className={`text-2xl font-bold mt-1 ${card.color}`}>{card.value}</div>
          </div>
        ))}
      </div>

      {/* Model Audit Snapshot */}
      <div className="bg-[#0e1a17] border border-emerald-900/40 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4 text-xs">
        <span className="font-semibold text-emerald-300">Bundle Audit Metrics (model_config.json):</span>
        <div className="flex flex-wrap gap-6 text-slate-300">
          <span>Val Macro-F1: <strong className="text-white">{metrics.val_macro_f1 ?? "—"}</strong></span>
          <span>Unknown AUROC: <strong className="text-white">{metrics.unknown_auroc ?? "—"}</strong></span>
          <span>HDBSCAN Unknown Clusters: <strong className="text-white">{metrics.hdbscan_unknown_clusters ?? "—"}</strong></span>
        </div>
      </div>

      {kpis.total_observations === 0 ? (
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-10 text-center text-sm text-slate-400">
          No observations recorded yet. Go to <strong>Analyze / Field Upload</strong> to submit audio or camera-trap samples.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-200 mb-3">Category Distribution</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={trends.category_breakdown}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} allowDecimals={false} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                  <Bar dataKey="value" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-200 mb-3">Confidence vs. Mahalanobis Novelty</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis type="number" dataKey="mahalanobis_distance" name="Mahalanobis" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <YAxis type="number" dataKey="confidence" name="Confidence" domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <Tooltip cursor={{ strokeDasharray: "3 3" }} contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                  <Scatter data={trends.confidence_vs_novelty} fill="#38bdf8" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-200 mb-3">Observations by Season</h3>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={trends.by_season}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} allowDecimals={false} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                  <Bar dataKey="value" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-200 mb-3">Observations by Time of Day</h3>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={trends.by_time_of_day}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} allowDecimals={false} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                  <Bar dataKey="value" fill="#a855f7" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
