import React, { useEffect, useState } from "react";
import { ShieldCheck, Info, Sparkles } from "lucide-react";
import { api } from "../api";

export const AuditPage: React.FC = () => {
  const [info, setInfo] = useState<any>(null);
  const [registered, setRegistered] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setError(null);
    Promise.all([api.modelInfo(), api.registeredSpecies().catch(() => ({ items: [] }))])
      .then(([m, r]) => {
        setInfo(m);
        setRegistered(r.items || []);
      })
      .catch((err: any) => setError(err?.message || "Failed to load model info from backend."));
  };

  useEffect(() => {
    load();
  }, []);

  if (error) {
    return (
      <div className="bg-rose-500/10 border border-rose-500/30 rounded-xl p-5 text-sm text-rose-200 space-y-3">
        <div>
          <strong>Could not load Model &amp; Data Audit:</strong> {error}
        </div>
        <button
          onClick={load}
          className="px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-xs font-semibold text-white"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!info) {
    return <div className="text-sm text-slate-400">Loading model &amp; data hygiene audit...</div>;
  }

  const cfg = info.model_config || {};
  const dqr = info.data_quality_report || {};
  const metrics = cfg.metrics || {};

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-white">Model & Data Hygiene Audit</h2>
        <p className="text-sm text-slate-400">
          Verified metrics and preprocessing counts directly from <code className="text-emerald-300">model_config.json</code> and{" "}
          <code className="text-emerald-300">data_quality_report.json</code>.
        </p>
      </div>

      {/* Modality Coverage Note */}
      <div className="bg-sky-500/10 border border-sky-500/30 rounded-xl p-4 flex items-start gap-3 text-xs text-sky-200">
        <Info className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
        <div>
          <strong className="block text-sky-100 mb-0.5">Actual Training Modality Coverage</strong>
          {info.training_modality_note}
        </div>
      </div>

      {/* Metrics */}
      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
          <div className="text-xs text-slate-400">Val Macro-F1</div>
          <div className="text-2xl font-bold text-emerald-400 mt-1">{metrics.val_macro_f1 ?? "—"}</div>
        </div>
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
          <div className="text-xs text-slate-400">Image Val F1</div>
          <div className="text-2xl font-bold text-sky-400 mt-1">{metrics.image_val_macro_f1 ?? "—"}</div>
        </div>
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
          <div className="text-xs text-slate-400">Audio Val F1</div>
          <div className="text-2xl font-bold text-teal-400 mt-1">{metrics.audio_val_macro_f1 ?? "—"}</div>
        </div>
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
          <div className="text-xs text-slate-400">Noise Reject Acc</div>
          <div className="text-2xl font-bold text-cyan-400 mt-1">{metrics.noise_rejection_acc ?? "—"}</div>
        </div>
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
          <div className="text-xs text-slate-400">Unknown AUROC</div>
          <div className="text-2xl font-bold text-amber-400 mt-1">{metrics.unknown_auroc ?? "—"}</div>
        </div>
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
          <div className="text-xs text-slate-400">HDBSCAN Clusters</div>
          <div className="text-2xl font-bold text-purple-400 mt-1">{metrics.hdbscan_unknown_clusters ?? "—"}</div>
        </div>
      </div>

      {/* Scientist-Discovered Species */}
      <div className="bg-[#0e1a17] border border-emerald-900/50 rounded-xl p-5 space-y-3">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-emerald-400" />
          Scientist-Discovered Species ({registered.length + (cfg.scientist_registered_species?.length || 0) > 0 ? Math.max(registered.length, cfg.scientist_registered_species?.length || 0) : 0})
        </h3>
        {registered.length === 0 && (!cfg.scientist_registered_species || cfg.scientist_registered_species.length === 0) ? (
          <p className="text-xs text-slate-400">
            No scientist-discovered species registered yet. Use <strong>Register as New Species</strong> in Unknown Clusters or RESEARCH Store to teach the model live.
          </p>
        ) : (
          <div className="flex flex-wrap gap-2">
            {(registered.length > 0 ? registered : cfg.scientist_registered_species || []).map((rs: any, i: number) => (
              <span
                key={rs.species_key || i}
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-xs font-mono text-emerald-200"
              >
                {rs.species_key}
                {rs.scientific_name && <span className="text-slate-400 font-sans italic">({rs.scientific_name})</span>}
                <span className="text-[10px] text-emerald-400">• {rs.sample_count} samples</span>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Architecture & Classes */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5 space-y-3">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            Model Architecture & Classes ({cfg.num_classes} known)
          </h3>
          <div className="text-xs text-slate-300 space-y-1.5">
            <div>Audio Backbone: <code className="text-emerald-300">{cfg.audio_backbone}</code> ({cfg.audio_dim}-d)</div>
            <div>Image Backbone: <code className="text-sky-300">{cfg.image_backbone}</code> ({cfg.img_dim}-d)</div>
            <div>Context Vector: <code className="text-amber-300">{cfg.ctx_dim}-d</code> | Hidden: {cfg.hidden_dim}-d</div>
          </div>
          <div className="pt-2">
            <div className="text-xs text-slate-400 mb-1.5">Trained Known Classes:</div>
            <div className="flex flex-wrap gap-2">
              {Object.values(cfg.id2species || {}).map((sp: any) => (
                <span key={sp} className="px-2.5 py-1 rounded bg-emerald-500/15 border border-emerald-500/30 text-xs font-mono text-emerald-300">
                  {sp}
                </span>
              ))}
            </div>
          </div>
          <div className="pt-2">
            <div className="text-xs text-slate-400 mb-1.5">Unknown Holdout Species (OOD Evaluation):</div>
            <div className="flex flex-wrap gap-2">
              {(cfg.unknown_holdout_species || []).map((sp: string) => (
                <span key={sp} className="px-2.5 py-1 rounded bg-amber-500/15 border border-amber-500/30 text-xs font-mono text-amber-300">
                  {sp}
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* Data Hygiene Report */}
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-3">Data Hygiene Report</h3>
          <div className="grid grid-cols-2 gap-2.5 text-xs">
            {Object.entries(dqr).map(([k, v]) => (
              <div key={k} className="bg-[#08100e] border border-slate-800 rounded-lg px-3 py-2 flex justify-between">
                <span className="text-slate-400">{k}</span>
                <span className="font-mono font-semibold text-white">{String(v)}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
