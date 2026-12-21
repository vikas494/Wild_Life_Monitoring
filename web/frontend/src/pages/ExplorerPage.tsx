import React, { useEffect, useState } from "react";
import { Search, X } from "lucide-react";
import { api } from "../api";
import type { ObservationBundle } from "../types";
import { CategoryBadge } from "../components/CategoryBadge";
import { ResultPanel } from "../components/ResultPanel";

export const ExplorerPage: React.FC<{ knownSpecies?: string[] }> = ({ knownSpecies }) => {
  const [items, setItems] = useState<ObservationBundle[]>([]);
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("");
  const [noiseOnly, setNoiseOnly] = useState(false);
  const [selected, setSelected] = useState<ObservationBundle | null>(null);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      const res = await api.observations({
        search: search || undefined,
        category: category || undefined,
        is_noise: noiseOnly ? true : undefined,
      });
      setItems(res.items);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [category, noiseOnly]);

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-xl font-bold text-white">Observations Explorer</h2>
        <p className="text-sm text-slate-400">
          Search, filter, and inspect every multimodal observation with full XAI and HITL controls.
        </p>
      </div>

      {/* Filter Bar */}
      <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && load()}
            placeholder="Search by title..."
            className="w-full bg-[#08100e] border border-slate-700 rounded-lg pl-9 pr-3 py-2 text-xs text-white"
          />
        </div>
        <select
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          className="bg-[#08100e] border border-slate-700 rounded-lg px-3 py-2 text-xs text-white"
        >
          <option value="">All Categories</option>
          <option value="KNOWN_SPECIES">KNOWN_SPECIES</option>
          <option value="UNKNOWN_SPECIES">UNKNOWN_SPECIES</option>
          <option value="AMBIGUOUS_CONFLICT">AMBIGUOUS_CONFLICT</option>
          <option value="UNFAMILIAR_OBSERVATION">UNFAMILIAR_OBSERVATION</option>
        </select>
        <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={noiseOnly}
            onChange={(e) => setNoiseOnly(e.target.checked)}
            className="rounded border-slate-600"
          />
          Noise Flagged Only
        </label>
        <button
          onClick={load}
          className="px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
        >
          Search
        </button>
      </div>

      {/* Table */}
      <div className="bg-[#0e1a17] border border-slate-800 rounded-xl overflow-hidden">
        {loading ? (
          <div className="p-8 text-center text-sm text-slate-400">Loading observations...</div>
        ) : items.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-400">
            No observations match the current filter.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#08100e] text-slate-400 uppercase border-b border-slate-800">
                <tr>
                  <th className="px-4 py-3">Title</th>
                  <th className="px-4 py-3">Category</th>
                  <th className="px-4 py-3">Top Species</th>
                  <th className="px-4 py-3">Conf</th>
                  <th className="px-4 py-3">Maha Dist</th>
                  <th className="px-4 py-3">Priority</th>
                  <th className="px-4 py-3">HITL</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {items.map((b) => (
                  <tr
                    key={b.observation.id}
                    onClick={() => setSelected(b)}
                    className="hover:bg-[#132420] cursor-pointer transition"
                  >
                    <td className="px-4 py-3 font-medium text-white">{b.observation.title}</td>
                    <td className="px-4 py-3">
                      <CategoryBadge category={b.prediction.category} isNoise={b.prediction.is_noise} />
                    </td>
                    <td className="px-4 py-3 text-emerald-300">
                      <em className="italic">
                        {b.prediction.top_predictions[0]?.scientific_name ||
                          b.prediction.top_predictions[0]?.species ||
                          "—"}
                      </em>
                      {b.prediction.top_predictions[0]?.common_name && (
                        <span className="text-slate-400 ml-1">
                          ({b.prediction.top_predictions[0].common_name})
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-3">{(b.prediction.confidence * 100).toFixed(1)}%</td>
                    <td className="px-4 py-3 font-mono">{b.prediction.mahalanobis_distance.toFixed(2)}</td>
                    <td className="px-4 py-3 font-semibold text-amber-300">
                      {b.prediction.investigation_priority.toFixed(2)}
                    </td>
                    <td className="px-4 py-3 text-slate-400">
                      {b.hitl ? `${b.hitl.store} (${b.hitl.verdict})` : "Pending"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Detail Modal */}
      {selected && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-start justify-center p-4 overflow-y-auto">
          <div className="bg-[#070d0c] border border-slate-700 rounded-2xl max-w-5xl w-full p-6 my-8 space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h3 className="text-base font-bold text-white">Observation Detail</h3>
              <button
                onClick={() => setSelected(null)}
                className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <ResultPanel
              bundle={selected}
              knownSpecies={knownSpecies}
              onHitlUpdated={async () => {
                await load();
                const fresh = await api.observationDetail(selected.observation.id);
                setSelected(fresh);
              }}
            />
          </div>
        </div>
      )}
    </div>
  );
};
