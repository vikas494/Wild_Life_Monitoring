import React, { useEffect, useState } from "react";
import { Download, PlusCircle, Upload } from "lucide-react";
import { api } from "../api";
import { RegisterSpeciesModal } from "../components/RegisterSpeciesModal";

export const HitlStoresPage: React.FC = () => {
  const [tab, setTab] = useState<"data" | "research">("data");
  const [dataItems, setDataItems] = useState<any[]>([]);
  const [researchItems, setResearchItems] = useState<any[]>([]);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [showRegisterModal, setShowRegisterModal] = useState(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const load = async () => {
    const [d, r] = await Promise.all([api.dataStore(), api.researchStore()]);
    setDataItems(d.items);
    setResearchItems(r.items);
  };

  useEffect(() => {
    load();
  }, []);

  const handleUploadAdaption = async () => {
    setUploadMsg(null);
    const res = await api.uploadAdaption();
    if (res.uploaded) {
      setUploadMsg("Successfully uploaded JSONL dataset to Adaption Labs.");
      await load();
    } else {
      setUploadMsg(res.reason || "Upload skipped.");
    }
  };

  const handleResearchStatus = async (id: string, status: string) => {
    await api.updateResearchStatus(id, status);
    await load();
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-white">HITL Stores (Data vs. Research)</h2>
          <p className="text-sm text-slate-400">
            Separate verified retraining examples (DATA Store) from unresolvable novel/ambiguous signals (RESEARCH Store).
          </p>
        </div>

        <div className="flex gap-1 bg-[#0e1a17] p-1 rounded-lg border border-slate-800 text-xs">
          <button
            onClick={() => setTab("data")}
            className={`px-3 py-1.5 rounded-md font-semibold ${
              tab === "data" ? "bg-emerald-600 text-white" : "text-slate-400"
            }`}
          >
            DATA Store ({dataItems.length})
          </button>
          <button
            onClick={() => setTab("research")}
            className={`px-3 py-1.5 rounded-md font-semibold ${
              tab === "research" ? "bg-purple-600 text-white" : "text-slate-400"
            }`}
          >
            RESEARCH Store ({researchItems.length})
          </button>
        </div>
      </div>

      {tab === "data" ? (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <a
              href={api.exportJsonlUrl()}
              download="adaption_hitl_dataset.jsonl"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#0e1a17] border border-slate-700 hover:border-emerald-500/60 text-xs font-semibold text-slate-200"
            >
              <Download className="w-4 h-4 text-emerald-400" />
              Download Adaption JSONL
            </a>
            <button
              onClick={handleUploadAdaption}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
            >
              <Upload className="w-4 h-4" />
              Upload to Adaption
            </button>
          </div>

          {uploadMsg && (
            <div className="text-xs text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded-lg px-3 py-2">
              {uploadMsg}
            </div>
          )}

          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl overflow-hidden">
            {dataItems.length === 0 ? (
              <div className="p-8 text-center text-sm text-slate-400">
                DATA Store is empty. Mark predictions as <strong>Correct</strong> or <strong>Fix Label</strong> to populate it.
              </div>
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="bg-[#08100e] text-slate-400 uppercase border-b border-slate-800">
                  <tr>
                    <th className="px-4 py-3">Observation</th>
                    <th className="px-4 py-3">Verdict</th>
                    <th className="px-4 py-3">Original Category</th>
                    <th className="px-4 py-3">Final Species Label</th>
                    <th className="px-4 py-3">Notes</th>
                    <th className="px-4 py-3">Exported</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {dataItems.map((d) => (
                    <tr key={d.id}>
                      <td className="px-4 py-3 font-medium text-white">{d.title}</td>
                      <td className="px-4 py-3 uppercase text-emerald-400 font-semibold">{d.human_verdict}</td>
                      <td className="px-4 py-3 text-slate-300">{d.original_category}</td>
                      <td className="px-4 py-3 font-mono text-emerald-300">{d.final_species_label}</td>
                      <td className="px-4 py-3 text-slate-400">{d.reviewer_notes || "—"}</td>
                      <td className="px-4 py-3">{d.exported_to_adaption ? "Yes" : "No"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="text-xs text-slate-400">
              Select 1 or more research observations to teach the model a newly discovered species.
            </div>
            <button
              disabled={selectedIds.length === 0}
              onClick={() => setShowRegisterModal(true)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white disabled:opacity-40"
            >
              <PlusCircle className="w-4 h-4" />
              Register as New Species ({selectedIds.length} selected)
            </button>
          </div>

          {toastMsg && (
            <div className="text-xs text-emerald-200 bg-emerald-500/15 border border-emerald-500/40 rounded-lg px-3.5 py-2.5 font-medium">
              {toastMsg}
            </div>
          )}

          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl overflow-hidden">
            {researchItems.length === 0 ? (
              <div className="p-8 text-center text-sm text-slate-400">
                RESEARCH Store is empty. Unidentifiable observations sent via <strong>Not Possible → Send to Research</strong> appear here.
              </div>
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="bg-[#08100e] text-slate-400 uppercase border-b border-slate-800">
                  <tr>
                    <th className="px-4 py-3 w-8">Sel</th>
                    <th className="px-4 py-3">Observation</th>
                    <th className="px-4 py-3">Category</th>
                    <th className="px-4 py-3">Priority</th>
                    <th className="px-4 py-3">Novelty (Maha)</th>
                    <th className="px-4 py-3">Cluster</th>
                    <th className="px-4 py-3">Artefact</th>
                    <th className="px-4 py-3">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {researchItems.map((r) => {
                    const checked = selectedIds.includes(r.id);
                    return (
                      <tr key={r.id}>
                        <td className="px-4 py-3">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() =>
                              setSelectedIds((prev) =>
                                checked ? prev.filter((x) => x !== r.id) : [...prev, r.id]
                              )
                            }
                            className="rounded border-slate-600"
                          />
                        </td>
                        <td className="px-4 py-3 font-medium text-white">{r.title}</td>
                        <td className="px-4 py-3 text-slate-300">{r.category}</td>
                        <td className="px-4 py-3 font-mono text-amber-300">{r.investigation_priority.toFixed(2)}</td>
                        <td className="px-4 py-3 font-mono">{r.novelty_score.toFixed(2)}</td>
                        <td className="px-4 py-3 font-mono">{r.cluster_id ?? "Unclustered"}</td>
                        <td className="px-4 py-3">
                          {r.is_likely_artefact ? (
                            <span className="text-rose-400">Yes</span>
                          ) : (
                            <span className="text-emerald-400">No</span>
                          )}
                        </td>
                        <td className="px-4 py-3">
                          <select
                            value={r.status}
                            onChange={(e) => handleResearchStatus(r.id, e.target.value)}
                            className="bg-[#08100e] border border-slate-700 rounded px-2 py-1 text-xs text-white"
                          >
                            <option value="queued">queued</option>
                            <option value="investigating">investigating</option>
                            <option value="resolved">resolved</option>
                          </select>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}

      {showRegisterModal && (
        <RegisterSpeciesModal
          researchIds={selectedIds}
          sampleCount={selectedIds.length}
          onClose={() => setShowRegisterModal(false)}
          onSuccess={async (res) => {
            setShowRegisterModal(false);
            setSelectedIds([]);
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
