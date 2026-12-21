import React, { useEffect, useState } from "react";
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Loader2, PlusCircle, Sparkles } from "lucide-react";
import { api } from "../api";
import { RegisterSpeciesModal } from "../components/RegisterSpeciesModal";

const PALETTE = ["#10b981", "#38bdf8", "#f59e0b", "#a855f7", "#ec4899", "#eab308"];

export const ClustersPage: React.FC = () => {
  const [data, setData] = useState<{ clusters: any[]; points: any[] }>({ clusters: [], points: [] });
  const [busy, setBusy] = useState(false);
  const [methodMsg, setMethodMsg] = useState<string | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const [selectedPoint, setSelectedPoint] = useState<any>(null);
  const [registerTarget, setRegisterTarget] = useState<{ clusterId: number; sampleCount: number } | null>(null);

  const load = async () => {
    const res = await api.clusters();
    setData(res);
  };

  useEffect(() => {
    load();
  }, []);

  const handleRecompute = async () => {
    setBusy(true);
    try {
      const res = await api.recomputeClusters();
      setMethodMsg(
        `Recomputed ${res.clusters_count} cluster(s) across ${res.points_count} sample(s) using ${res.method.toUpperCase()}.`
      );
      await load();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-white">Unknown Biological Clusters</h2>
          <p className="text-sm text-slate-400">
            HDBSCAN + UMAP (PCA fallback when n &lt; 10) over RESEARCH Store embeddings, separating novel biological clusters from artefacts.
          </p>
        </div>
        <button
          disabled={busy}
          onClick={handleRecompute}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-purple-600 hover:bg-purple-500 text-xs font-semibold text-white disabled:opacity-50"
        >
          {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
          Recompute Clusters
        </button>
      </div>

      {methodMsg && (
        <div className="text-xs text-purple-300 bg-purple-500/10 border border-purple-500/30 rounded-lg px-3 py-2">
          {methodMsg}
        </div>
      )}

      {toastMsg && (
        <div className="text-xs text-emerald-200 bg-emerald-500/15 border border-emerald-500/40 rounded-lg px-3.5 py-2.5 font-medium">
          {toastMsg}
        </div>
      )}

      {data.points.length === 0 ? (
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-10 text-center text-sm text-slate-400">
          No clustered points yet. Send unresolvable observations to the <strong>RESEARCH Store</strong> via HITL review, then click <strong>Recompute Clusters</strong>.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          <div className="lg:col-span-2 bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-200 mb-3">2D Embedding Projection</h3>
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis type="number" dataKey="cluster_x" name="Dim 1" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <YAxis type="number" dataKey="cluster_y" name="Dim 2" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <Tooltip
                    cursor={{ strokeDasharray: "3 3" }}
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }}
                  />
                  <Scatter
                    data={data.points}
                    onClick={(pt: any) => setSelectedPoint(pt?.payload || pt)}
                    className="cursor-pointer"
                  >
                    {data.points.map((pt, idx) => (
                      <Cell
                        key={idx}
                        fill={
                          pt.is_likely_artefact
                            ? "#f43f5e"
                            : pt.cluster_id === -1
                            ? "#64748b"
                            : PALETTE[Math.abs(pt.cluster_id) % PALETTE.length]
                        }
                      />
                    ))}
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
            </div>
            <div className="mt-2 flex flex-wrap gap-4 text-[11px] text-slate-400">
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" /> Biological Cluster
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-rose-500" /> Likely Artefact / Noise
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-slate-500" /> Unclustered Outlier (-1)
              </span>
            </div>
          </div>

          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-200 mb-3">Selected Sample</h3>
            {selectedPoint ? (
              <div className="space-y-2 text-xs">
                <div className="font-semibold text-white text-sm">{selectedPoint.title}</div>
                <div className="text-slate-400">Category: <span className="text-slate-200">{selectedPoint.category}</span></div>
                <div className="text-slate-400">Cluster ID: <span className="text-slate-200">{selectedPoint.cluster_id}</span></div>
                <div className="text-slate-400">Novelty (Maha): <span className="text-amber-300 font-mono">{selectedPoint.novelty_score}</span></div>
                <div className="text-slate-400">Priority: <span className="text-purple-300 font-mono">{selectedPoint.investigation_priority}</span></div>
                <div className="text-slate-400">
                  Artefact Flag:{" "}
                  <span className={selectedPoint.is_likely_artefact ? "text-rose-400" : "text-emerald-400"}>
                    {selectedPoint.is_likely_artefact ? "Likely Artefact" : "Biological Candidate"}
                  </span>
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-500 py-10 text-center">
                Click any point on the scatter plot to inspect its details.
              </div>
            )}
          </div>
        </div>
      )}

      {data.clusters.length > 0 && (
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl overflow-hidden">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#08100e] text-slate-400 uppercase border-b border-slate-800">
              <tr>
                <th className="px-4 py-3">Cluster</th>
                <th className="px-4 py-3">Samples</th>
                <th className="px-4 py-3">Avg Novelty</th>
                <th className="px-4 py-3">Avg Priority</th>
                <th className="px-4 py-3">Modality</th>
                <th className="px-4 py-3">Type</th>
                <th className="px-4 py-3">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.clusters.map((c) => (
                <tr key={c.cluster_id}>
                  <td className="px-4 py-3 font-medium text-white">{c.label}</td>
                  <td className="px-4 py-3">{c.sample_count}</td>
                  <td className="px-4 py-3 font-mono">{c.avg_novelty}</td>
                  <td className="px-4 py-3 font-mono">{c.avg_priority}</td>
                  <td className="px-4 py-3 capitalize">{c.dominant_modality}</td>
                  <td className="px-4 py-3">
                    {c.is_artefact_cluster ? (
                      <span className="text-rose-400">Artefact Cluster</span>
                    ) : (
                      <span className="text-emerald-400">Biological Cluster</span>
                    )}
                  </td>
                  <td className="px-4 py-3">
                    <button
                      onClick={() =>
                        setRegisterTarget({ clusterId: c.cluster_id, sampleCount: c.sample_count })
                      }
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-emerald-600/20 hover:bg-emerald-600/35 text-emerald-300 border border-emerald-500/30 text-[11px] font-semibold"
                    >
                      <PlusCircle className="w-3 h-3" />
                      Register as New Species
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {registerTarget && (
        <RegisterSpeciesModal
          clusterId={registerTarget.clusterId}
          sampleCount={registerTarget.sampleCount}
          onClose={() => setRegisterTarget(null)}
          onSuccess={async (res) => {
            setRegisterTarget(null);
            setToastMsg(
              `Model updated: now recognizes "${res.species_key}" — Total classes: ${res.num_classes}`
            );
            await load();
          }}
        />
      )}
    </div>
  );
};
