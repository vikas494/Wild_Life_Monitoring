import React, { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  ExternalLink,
  FlaskConical,
  Globe,
  HelpCircle,
  Volume2,
  Image as ImageIcon,
  Wrench,
} from "lucide-react";
import { api, mediaUrl } from "../api";
import type { ObservationBundle } from "../types";
import { CategoryBadge } from "./CategoryBadge";

interface Props {
  bundle: ObservationBundle;
  knownSpecies?: string[];
  onHitlUpdated?: () => void;
}

const formatInlineMarkdown = (text: string): React.ReactNode[] => {
  const parts = text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={idx} className="font-semibold text-white">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("*") && part.endsWith("*")) {
      return (
        <em key={idx} className="italic text-emerald-200">
          {part.slice(1, -1)}
        </em>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
};

const AdaptionReportView: React.FC<{ report: string }> = ({ report }) => {
  const blocks = report
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean);

  return (
    <div className="space-y-2.5 bg-[#08100e] border border-slate-800 rounded-lg p-3.5 max-h-72 overflow-y-auto">
      {blocks.map((block, i) => {
        const lines = block.split("\n");
        const first = lines[0];
        const rest = lines.slice(1).join(" ").trim();
        const isSection = /^\([abc]\)|^\*\*[123abc]\./i.test(first);

        if (isSection && rest) {
          return (
            <div key={i} className="bg-[#0c1714] border border-slate-800/80 rounded-lg p-3 space-y-1">
              <div className="text-xs font-semibold text-emerald-300">
                {formatInlineMarkdown(first)}
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">
                {formatInlineMarkdown(rest)}
              </p>
            </div>
          );
        }

        return (
          <p key={i} className="text-xs text-slate-300 leading-relaxed">
            {formatInlineMarkdown(block)}
          </p>
        );
      })}
    </div>
  );
};

export const ResultPanel: React.FC<Props> = ({
  bundle,
  knownSpecies = ["esc_cat", "esc_chirping_birds", "esc_frog", "esc_insects", "esc_rooster"],
  onHitlUpdated,
}) => {
  const { observation: obs, prediction: pred, hitl, adaption_chat_url, adaption_meta } = bundle;

  const [specMode, setSpecMode] = useState<"denoised" | "raw">("denoised");
  const [imgMode, setImgMode] = useState<"saliency" | "enhanced" | "original">("saliency");
  const [showFixInput, setShowFixInput] = useState(false);
  const [fixedSpecies, setFixedSpecies] = useState(pred.top_predictions[0]?.species || knownSpecies[0]);
  const [customSpecies, setCustomSpecies] = useState("");
  const [notes, setNotes] = useState("");
  const [hitlBusy, setHitlBusy] = useState(false);
  const [hitlMsg, setHitlMsg] = useState<string | null>(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  const specUrl =
    specMode === "denoised"
      ? mediaUrl(obs.denoised_spectrogram_url)
      : mediaUrl(obs.raw_spectrogram_url);

  const imgDisplayUrl =
    imgMode === "saliency"
      ? mediaUrl(obs.saliency_image_url) || mediaUrl(obs.enhanced_image_url) || mediaUrl(obs.image_url)
      : imgMode === "enhanced"
      ? mediaUrl(obs.enhanced_image_url) || mediaUrl(obs.image_url)
      : mediaUrl(obs.image_url);

  const xai = pred.xai_payload;
  const ood = xai?.ood_metrics;
  const gbif = pred.ecological_plausibility;

  const handleHitl = async (verdict: "correct" | "fixed" | "not_possible") => {
    setHitlBusy(true);
    setHitlMsg(null);
    try {
      const label = customSpecies.trim() || fixedSpecies;
      const res = await api.submitHitl({
        observation_id: obs.id,
        prediction_id: pred.id,
        verdict,
        corrected_species: verdict === "fixed" ? label : undefined,
        notes: notes.trim() || undefined,
      });
      setHitlMsg(
        verdict === "not_possible"
          ? "Queued in RESEARCH Store for HDBSCAN clustering."
          : `Saved to DATA Store (${res.final_species_label}).`
      );
      setShowFixInput(false);
      onHitlUpdated?.();
    } catch (e: any) {
      setHitlMsg(`Error: ${e.message}`);
    } finally {
      setHitlBusy(false);
    }
  };

  const handleCopyAndOpenAdaption = async () => {
    const promptText =
      adaption_meta?.prompt_payload ||
      `Observation: ${obs.title}\nCategory: ${pred.category}\nTop: ${pred.top_predictions
        .map((p) => `${p.species} (${(p.probability * 100).toFixed(1)}%)`)
        .join(", ")}\nMahalanobis: ${pred.mahalanobis_distance}\nEnergy: ${pred.energy_score}\nGBIF: ${gbif?.message}`;
    try {
      await navigator.clipboard.writeText(promptText);
      setCopiedPrompt(true);
      setTimeout(() => setCopiedPrompt(false), 3000);
    } catch {
      // ignore clipboard errors
    }
    window.open(adaption_meta?.chat_url || adaption_chat_url || "https://adaptationlabs.ai/app/chat", "_blank");
  };

  return (
    <div className="space-y-5">
      {/* Header Summary */}
      <div className="bg-[#0e1a17] border border-emerald-900/50 rounded-xl p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="text-xs uppercase tracking-wider text-slate-400 mb-1">
              Observation Result {obs.is_duplicate && "• Duplicate Media Flagged"}
            </div>
            <h3 className="text-lg font-semibold text-white mb-2">{obs.title}</h3>
            <CategoryBadge category={pred.category} isNoise={pred.is_noise} />
          </div>
          <div className="grid grid-cols-3 gap-3 text-right">
            <div className="bg-[#08100e] px-3 py-2 rounded-lg border border-slate-800">
              <div className="text-[11px] text-slate-400">Confidence</div>
              <div className="text-base font-bold text-emerald-400">
                {(pred.confidence * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-[#08100e] px-3 py-2 rounded-lg border border-slate-800">
              <div className="text-[11px] text-slate-400">Bio-Signal</div>
              <div className="text-base font-bold text-sky-400">
                {(pred.bio_signal_prob * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-[#08100e] px-3 py-2 rounded-lg border border-slate-800">
              <div className="text-[11px] text-slate-400">Priority</div>
              <div className="text-base font-bold text-amber-400">
                {pred.investigation_priority.toFixed(2)}
              </div>
            </div>
          </div>
        </div>

        {pred.cross_modal_conflict && (
          <div className="mt-4 flex items-center gap-2.5 bg-orange-500/10 border border-orange-500/30 text-orange-200 px-3.5 py-2.5 rounded-lg text-sm">
            <AlertTriangle className="w-4 h-4 text-orange-400 shrink-0" />
            <span>
              <strong>Cross-Modal Conflict Detected:</strong> Audio and Image modality heads disagree on the top candidate. Human verification recommended.
            </span>
          </div>
        )}
      </div>

      {/* Top Predictions & Multi-Window Timeline */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
          <h4 className="text-sm font-semibold text-slate-200 mb-3">Top-K Candidate Predictions</h4>
          <div className="space-y-3.5">
            {pred.top_predictions.map((tp) => {
              const sci = tp.scientific_name || tp.species;
              const lineageStr = tp.lineage ? tp.lineage.replace(/\s*>\s*/g, " › ") : "";
              return (
                <div key={`${tp.class_id}-${tp.species}`} className="space-y-1">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="italic font-semibold text-white">{sci}</span>
                      {tp.common_name && (
                        <span className="text-slate-300">({tp.common_name})</span>
                      )}
                      {tp.taxonomic_rank && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-mono uppercase">
                          {tp.taxonomic_rank}
                        </span>
                      )}
                    </div>
                    <span className="text-slate-300 font-mono">{(tp.probability * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-2 bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-emerald-500 rounded-full"
                      style={{ width: `${Math.min(100, tp.probability * 100)}%` }}
                    />
                  </div>
                  {lineageStr && (
                    <div className="text-[11px] text-slate-400 truncate" title={lineageStr}>
                      {lineageStr}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
          <h4 className="text-sm font-semibold text-slate-200 mb-3">
            Multi-Window Audio Detections ({pred.window_detections?.length || 0} segment(s))
          </h4>
          {pred.window_detections && pred.window_detections.length > 0 ? (
            <div className="space-y-2 max-h-44 overflow-y-auto pr-1">
              {pred.window_detections.map((w) => (
                <div
                  key={w.window_index}
                  className="flex items-center justify-between text-xs bg-[#08100e] border border-slate-800/80 rounded-lg px-3 py-2"
                >
                  <span className="font-mono text-slate-400">
                    {w.start_sec.toFixed(1)}s–{w.end_sec.toFixed(1)}s
                  </span>
                  <span className="text-emerald-300">
                    <em className="italic">{w.scientific_name || w.top_species}</em>
                    {w.common_name ? <span className="text-slate-400"> ({w.common_name})</span> : null}
                  </span>
                  <span className="text-slate-300">{(w.confidence * 100).toFixed(0)}%</span>
                  <span className="text-[11px] text-slate-400">{w.category}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-xs text-slate-500 py-6 text-center">
              No audio windows (image-only observation).
            </div>
          )}
        </div>
      </div>

      {/* Media Visuals: Spectrogram & Camera-Trap */}
      {(obs.has_audio || obs.has_image) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {obs.has_audio && (
            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
              <div className="flex items-center justify-between mb-3">
                <h4 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
                  <Volume2 className="w-4 h-4 text-emerald-400" />
                  Mel-Spectrogram
                </h4>
                <div className="flex gap-1 bg-[#08100e] p-1 rounded-lg border border-slate-800 text-xs">
                  <button
                    onClick={() => setSpecMode("denoised")}
                    className={`px-2.5 py-1 rounded ${
                      specMode === "denoised" ? "bg-emerald-600 text-white" : "text-slate-400"
                    }`}
                  >
                    Denoised
                  </button>
                  <button
                    onClick={() => setSpecMode("raw")}
                    className={`px-2.5 py-1 rounded ${
                      specMode === "raw" ? "bg-emerald-600 text-white" : "text-slate-400"
                    }`}
                  >
                    Raw
                  </button>
                </div>
              </div>
              {specUrl && (
                <img
                  src={specUrl}
                  alt="Mel-Spectrogram"
                  className="w-full rounded-lg border border-slate-800 bg-slate-950"
                />
              )}
              {obs.audio_url && (
                <audio controls src={mediaUrl(obs.audio_url) || undefined} className="w-full mt-3 h-9" />
              )}
              {xai?.audio_xai && (
                <div className="mt-2 text-xs text-slate-400 flex flex-wrap gap-3">
                  <span>Peak Freq: <strong className="text-slate-200">{xai.audio_xai.peak_frequency_hz} Hz</strong></span>
                  <span>Active Window: <strong className="text-slate-200">{xai.audio_xai.active_time_window_sec[0]}s–{xai.audio_xai.active_time_window_sec[1]}s</strong></span>
                  <span>Quality: <strong className="text-slate-200">{obs.audio_quality_score ?? "—"}</strong></span>
                </div>
              )}
            </div>
          )}

          {obs.has_image && (
            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
              <div className="flex items-center justify-between mb-3">
                <h4 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
                  <ImageIcon className="w-4 h-4 text-sky-400" />
                  Camera-Trap Visual
                </h4>
                <div className="flex gap-1 bg-[#08100e] p-1 rounded-lg border border-slate-800 text-xs">
                  <button
                    onClick={() => setImgMode("saliency")}
                    className={`px-2 py-1 rounded ${
                      imgMode === "saliency" ? "bg-sky-600 text-white" : "text-slate-400"
                    }`}
                  >
                    Occlusion Saliency
                  </button>
                  <button
                    onClick={() => setImgMode("enhanced")}
                    className={`px-2 py-1 rounded ${
                      imgMode === "enhanced" ? "bg-sky-600 text-white" : "text-slate-400"
                    }`}
                  >
                    CLAHE
                  </button>
                  <button
                    onClick={() => setImgMode("original")}
                    className={`px-2 py-1 rounded ${
                      imgMode === "original" ? "bg-sky-600 text-white" : "text-slate-400"
                    }`}
                  >
                    Original
                  </button>
                </div>
              </div>
              {imgDisplayUrl && (
                <img
                  src={imgDisplayUrl}
                  alt="Camera trap"
                  className="w-full max-h-64 object-contain rounded-lg border border-slate-800 bg-slate-950"
                />
              )}
              {xai?.image_xai && (
                <div className="mt-2 text-xs text-slate-400 flex flex-wrap gap-3">
                  <span>Method: <strong className="text-slate-200">{xai.image_xai.method}</strong></span>
                  <span>Max Drop: <strong className="text-slate-200">{xai.image_xai.max_probability_drop}</strong></span>
                  <span>Quality: <strong className="text-slate-200">{obs.image_quality_score ?? "—"}</strong></span>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Explainability Panel + GBIF */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5 space-y-4">
          <h4 className="text-sm font-semibold text-slate-200">
            Explainability & Open-Set Gate Attribution
          </h4>

          <div className="space-y-2.5">
            {(["audio", "image", "context"] as const).map((mod) => {
              const val = pred.modality_weights?.[mod] ?? 0;
              return (
                <div key={mod}>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="capitalize text-slate-300">{mod} Gate Weight</span>
                    <span className="font-mono text-slate-300">{(val * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-2 bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full ${
                        mod === "audio" ? "bg-emerald-500" : mod === "image" ? "bg-sky-500" : "bg-amber-500"
                      }`}
                      style={{ width: `${Math.min(100, val * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {ood && (
            <div className="grid grid-cols-2 gap-2.5 text-xs pt-2 border-t border-slate-800">
              <div className="bg-[#08100e] p-2.5 rounded-lg border border-slate-800">
                <div className="text-slate-400">Mahalanobis Dist</div>
                <div className="font-mono text-sm text-white">
                  {ood.mahalanobis_distance.toFixed(2)}{" "}
                  <span className="text-slate-500 text-xs">/ {ood.maha_threshold.toFixed(2)}</span>
                </div>
              </div>
              <div className="bg-[#08100e] p-2.5 rounded-lg border border-slate-800">
                <div className="text-slate-400">Energy Score</div>
                <div className="font-mono text-sm text-white">
                  {ood.energy_score.toFixed(2)}{" "}
                  <span className="text-slate-500 text-xs">/ {ood.energy_threshold.toFixed(2)}</span>
                </div>
              </div>
              <div className="bg-[#08100e] p-2.5 rounded-lg border border-slate-800">
                <div className="text-slate-400">Normalized Entropy</div>
                <div className="font-mono text-sm text-white">{ood.entropy.toFixed(3)}</div>
              </div>
              <div className="bg-[#08100e] p-2.5 rounded-lg border border-slate-800">
                <div className="text-slate-400">Context Prior Delta</div>
                <div className="font-mono text-sm text-white">
                  {xai?.context_prior_effect?.confidence_delta >= 0 ? "+" : ""}
                  {(xai?.context_prior_effect?.confidence_delta ?? 0).toFixed(3)}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* GBIF & Adaption Labs Report */}
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h4 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
              <Globe className="w-4 h-4 text-emerald-400" />
              GBIF Ecological Plausibility
            </h4>
            <span
              className={`text-xs px-2 py-0.5 rounded font-medium ${
                gbif?.status === "plausible"
                  ? "bg-emerald-500/20 text-emerald-300"
                  : gbif?.status === "unusual_range"
                  ? "bg-amber-500/20 text-amber-300"
                  : "bg-slate-700 text-slate-300"
              }`}
            >
              {gbif?.status || "skipped"}
            </span>
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">{gbif?.message}</p>

          <div className="pt-3 border-t border-slate-800">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
              <div className="flex items-center gap-2">
                <h4 className="text-sm font-semibold text-slate-200">Adaption Labs Ecological Report</h4>
                <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-mono">
                  {adaption_meta?.source === "deterministic_fallback"
                    ? "Fallback"
                    : `${adaption_meta?.model || "qwen3.5-397b"} • Adaption API`}
                </span>
              </div>
              <button
                onClick={handleCopyAndOpenAdaption}
                className="inline-flex items-center gap-1.5 text-xs px-2.5 py-1.5 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/30 text-emerald-300 border border-emerald-500/30 transition"
              >
                {copiedPrompt ? <CheckCircle2 className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedPrompt ? "Copied! Opening Chat..." : "Copy Prompt & Open Adaption Chat"}
                <ExternalLink className="w-3 h-3" />
              </button>
            </div>
            {pred.adaption_report ? (
              <AdaptionReportView report={pred.adaption_report} />
            ) : (
              <div className="text-xs text-slate-500 bg-[#08100e] border border-slate-800 rounded-lg p-3">
                No report generated.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* HITL Review Bar */}
      <div className="bg-[#0e1a17] border border-emerald-900/50 rounded-xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <h4 className="text-sm font-semibold text-white">Human-in-the-Loop (HITL) Review</h4>
            <p className="text-xs text-slate-400">
              Verified/fixed labels feed the DATA Store for retraining; unidentifiable signals route to RESEARCH Store.
            </p>
          </div>
          {hitl && (
            <span className="text-xs px-2.5 py-1 rounded-md bg-slate-800 text-emerald-300 border border-slate-700">
              Current Status: {hitl.store} ({hitl.verdict}
              {hitl.final_species_label ? ` → ${hitl.final_species_label}` : ""})
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            disabled={hitlBusy}
            onClick={() => handleHitl("correct")}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-50"
          >
            <CheckCircle2 className="w-4 h-4" />
            Correct
          </button>

          <button
            disabled={hitlBusy}
            onClick={() => setShowFixInput((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-sky-600 hover:bg-sky-500 text-white disabled:opacity-50"
          >
            <Wrench className="w-4 h-4" />
            Fix Label
          </button>

          <button
            disabled={hitlBusy}
            onClick={() => handleHitl("not_possible")}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-purple-600 hover:bg-purple-500 text-white disabled:opacity-50"
          >
            <FlaskConical className="w-4 h-4" />
            Not Possible → Send to Research
          </button>
        </div>

        {showFixInput && (
          <div className="mt-3 p-3 bg-[#08100e] border border-slate-800 rounded-lg grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Known Species</label>
              <select
                value={fixedSpecies}
                onChange={(e) => setFixedSpecies(e.target.value)}
                className="w-full bg-[#0e1a17] border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-white"
              >
                {knownSpecies.map((sp) => (
                  <option key={sp} value={sp}>
                    {sp}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Or Custom Species Label</label>
              <input
                type="text"
                value={customSpecies}
                onChange={(e) => setCustomSpecies(e.target.value)}
                placeholder="e.g. nilgiri_tahr"
                className="w-full bg-[#0e1a17] border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-white"
              />
            </div>
            <button
              disabled={hitlBusy}
              onClick={() => handleHitl("fixed")}
              className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-sky-600 hover:bg-sky-500 text-white"
            >
              Confirm Fixed Label
            </button>
          </div>
        )}

        <div className="mt-3">
          <input
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Optional reviewer notes..."
            className="w-full bg-[#08100e] border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200 placeholder-slate-500"
          />
        </div>

        {hitlMsg && (
          <div className="mt-2 text-xs text-emerald-300 flex items-center gap-1.5">
            <HelpCircle className="w-3.5 h-3.5" />
            {hitlMsg}
          </div>
        )}
      </div>
    </div>
  );
};
