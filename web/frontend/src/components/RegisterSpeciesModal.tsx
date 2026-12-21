import React, { useState } from "react";
import { Loader2, Sparkles, X } from "lucide-react";
import { api } from "../api";

interface Props {
  clusterId?: number;
  researchIds?: string[];
  sampleCount: number;
  onClose: () => void;
  onSuccess: (res: any) => void;
}

export const RegisterSpeciesModal: React.FC<Props> = ({
  clusterId,
  researchIds,
  sampleCount,
  onClose,
  onSuccess,
}) => {
  const [speciesName, setSpeciesName] = useState("");
  const [scientificName, setScientificName] = useState("");
  const [commonName, setCommonName] = useState("");
  const [family, setFamily] = useState("");
  const [genus, setGenus] = useState("");
  const [taxonomicRank, setTaxonomicRank] = useState<"SPECIES" | "SUBSPECIES">("SPECIES");
  const [notes, setNotes] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const keySource = speciesName.trim() || scientificName.trim();
    if (!keySource) {
      setError("Species Key or Scientific Name is required.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const res = await api.registerSpecies({
        species_name: keySource,
        scientific_name: scientificName.trim() || keySource,
        common_name: commonName.trim() || undefined,
        family: family.trim() || undefined,
        genus: genus.trim() || undefined,
        taxonomic_rank: taxonomicRank,
        cluster_id: clusterId,
        research_ids: researchIds,
        notes: notes.trim() || undefined,
      });
      onSuccess(res);
    } catch (err: any) {
      setError(err?.message || "Failed to register species.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4 overflow-y-auto">
      <div className="bg-[#0a1412] border border-emerald-500/40 rounded-2xl max-w-lg w-full p-6 space-y-4 my-6">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-emerald-400" />
            Register New Species / Subspecies (Teach Model)
          </h3>
          <button
            onClick={onClose}
            className="p-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <p className="text-xs text-slate-400">
          Using <strong className="text-emerald-300">{sampleCount}</strong> observation embedding(s)
          {clusterId !== undefined ? ` from Cluster #${clusterId}` : ""} to expand model heads,
          prototypes, and <code className="text-emerald-300">taxonomy_map</code>.
        </p>

        <form onSubmit={handleSubmit} className="space-y-3">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-300 mb-1">
                Scientific Name (Binomial / Trinomial) *
              </label>
              <input
                type="text"
                value={scientificName}
                onChange={(e) => setScientificName(e.target.value)}
                placeholder="e.g. Panthera tigris tigris"
                className="w-full bg-[#070d0c] border border-slate-700 rounded-lg px-3 py-2 text-xs text-white italic"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-300 mb-1">
                Common Name
              </label>
              <input
                type="text"
                value={commonName}
                onChange={(e) => setCommonName(e.target.value)}
                placeholder="e.g. Bengal Tiger"
                className="w-full bg-[#070d0c] border border-slate-700 rounded-lg px-3 py-2 text-xs text-white"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div>
              <label className="block text-xs text-slate-300 mb-1">Taxonomic Rank</label>
              <select
                value={taxonomicRank}
                onChange={(e) => setTaxonomicRank(e.target.value as "SPECIES" | "SUBSPECIES")}
                className="w-full bg-[#070d0c] border border-slate-700 rounded-lg px-2.5 py-2 text-xs text-white"
              >
                <option value="SPECIES">SPECIES</option>
                <option value="SUBSPECIES">SUBSPECIES</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-300 mb-1">Family</label>
              <input
                type="text"
                value={family}
                onChange={(e) => setFamily(e.target.value)}
                placeholder="e.g. Felidae"
                className="w-full bg-[#070d0c] border border-slate-700 rounded-lg px-3 py-2 text-xs text-white"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-300 mb-1">Genus</label>
              <input
                type="text"
                value={genus}
                onChange={(e) => setGenus(e.target.value)}
                placeholder="e.g. Panthera"
                className="w-full bg-[#070d0c] border border-slate-700 rounded-lg px-3 py-2 text-xs text-white"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs text-slate-300 mb-1">
              Unique Key (optional, auto-derived from Scientific Name)
            </label>
            <input
              type="text"
              value={speciesName}
              onChange={(e) => setSpeciesName(e.target.value)}
              placeholder="e.g. panthera_tigris_tigris"
              className="w-full bg-[#070d0c] border border-slate-700 rounded-lg px-3 py-2 text-xs text-white font-mono"
            />
          </div>

          <div>
            <label className="block text-xs text-slate-300 mb-1">Field Notes (optional)</label>
            <textarea
              rows={2}
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Habitat, vocalization, or camera-trap confirmation notes..."
              className="w-full bg-[#070d0c] border border-slate-700 rounded-lg px-3 py-2 text-xs text-white"
            />
          </div>

          {error && (
            <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2">
              {error}
            </div>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="px-3.5 py-2 rounded-lg bg-slate-800 text-xs text-slate-300 hover:bg-slate-700"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={busy}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white disabled:opacity-50"
            >
              {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              Register &amp; Update Model
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
