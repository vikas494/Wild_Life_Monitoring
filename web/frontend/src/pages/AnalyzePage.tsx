import React, { useRef, useState } from "react";
import { Loader2, UploadCloud, Volume2, Image as ImageIcon, MapPin, X } from "lucide-react";
import { api } from "../api";
import type { ObservationBundle } from "../types";
import { ResultPanel } from "../components/ResultPanel";

const SEASONS = ["unknown", "summer", "monsoon", "winter", "spring", "autumn"];
const TIMES = ["unknown", "morning", "afternoon", "evening", "night"];

const AUDIO_EXTS = [".wav", ".ogg", ".mp3", ".flac", ".m4a"];
const IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"];

export const AnalyzePage: React.FC<{ knownSpecies?: string[] }> = ({ knownSpecies }) => {
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [title, setTitle] = useState("");
  const [country, setCountry] = useState("");
  const [lat, setLat] = useState("");
  const [lon, setLon] = useState("");
  const [season, setSeason] = useState("unknown");
  const [timeOfDay, setTimeOfDay] = useState("unknown");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ObservationBundle | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const assignFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setError(null);
    Array.from(fileList).forEach((file) => {
      const lower = file.name.toLowerCase();
      const isAudio =
        file.type.startsWith("audio/") || AUDIO_EXTS.some((ext) => lower.endsWith(ext));
      const isImage =
        file.type.startsWith("image/") || IMAGE_EXTS.some((ext) => lower.endsWith(ext));

      if (isAudio) {
        setAudioFile(file);
      } else if (isImage) {
        setImageFile(file);
      } else {
        setError(`Unsupported file type: ${file.name}. Use audio (.wav/.ogg/.mp3) or image (.jpg/.png).`);
      }
    });
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    assignFiles(e.dataTransfer.files);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!audioFile && !imageFile) {
      setError("Please upload at least an audio file or a camera-trap image.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const fd = new FormData();
      if (audioFile) fd.append("audio", audioFile);
      if (imageFile) fd.append("image", imageFile);
      if (title.trim()) fd.append("title", title.trim());
      if (country.trim()) fd.append("country", country.trim());
      if (lat.trim()) fd.append("lat", lat.trim());
      if (lon.trim()) fd.append("lon", lon.trim());
      fd.append("season", season);
      fd.append("time_of_day", timeOfDay);

      const res = await api.analyze(fd);
      setResult(res);
    } catch (err: any) {
      setError(err.message || "Analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-white">Field Observation Upload & Inference</h2>
        <p className="text-sm text-slate-400">
          Drag and drop audio, camera-trap imagery, or both into the unified dropzone below. All context fields are optional.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5 space-y-5"
      >
        {/* Unified Drag-and-Drop Zone */}
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`flex flex-col items-center justify-center border-2 border-dashed rounded-xl p-7 cursor-pointer transition ${
            isDragging
              ? "border-emerald-400 bg-emerald-500/10"
              : "border-slate-700 hover:border-emerald-500/60 bg-[#08100e]"
          }`}
        >
          <UploadCloud className={`w-8 h-8 mb-2 ${isDragging ? "text-emerald-300" : "text-emerald-400"}`} />
          <span className="text-sm font-medium text-slate-200 text-center">
            Drag &amp; drop Audio (.wav, .ogg, .mp3) and/or Camera-Trap Image (.jpg, .png) here, or click to browse
          </span>
          <span className="text-xs text-slate-500 mt-1 text-center">
            You can drop both files together or one at a time • Band-pass 100–7500 Hz + CLAHE + BioCLIP/AST
          </span>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".wav,.ogg,.mp3,.flac,.m4a,.jpg,.jpeg,.png,.webp,audio/*,image/*"
            className="hidden"
            onChange={(e) => {
              assignFiles(e.target.files);
              e.target.value = "";
            }}
          />

          {(audioFile || imageFile) && (
            <div
              className="mt-4 flex flex-wrap items-center justify-center gap-2.5"
              onClick={(e) => e.stopPropagation()}
            >
              {audioFile && (
                <span className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-xs text-emerald-200">
                  <Volume2 className="w-3.5 h-3.5 text-emerald-400" />
                  <span className="font-mono">{audioFile.name}</span>
                  <button
                    type="button"
                    onClick={() => setAudioFile(null)}
                    className="p-0.5 rounded hover:bg-emerald-500/30 text-emerald-300"
                    title="Remove audio"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </span>
              )}
              {imageFile && (
                <span className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-sky-500/15 border border-sky-500/40 text-xs text-sky-200">
                  <ImageIcon className="w-3.5 h-3.5 text-sky-400" />
                  <span className="font-mono">{imageFile.name}</span>
                  <button
                    type="button"
                    onClick={() => setImageFile(null)}
                    className="p-0.5 rounded hover:bg-sky-500/30 text-sky-300"
                    title="Remove image"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </span>
              )}
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
          <div className="lg:col-span-2">
            <label className="block text-xs text-slate-400 mb-1">Observation Title (optional)</label>
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g. Nilgiri Ridge Night Transect"
              className="w-full bg-[#08100e] border border-slate-700 rounded-lg px-3 py-2 text-xs text-white"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1 flex items-center gap-1">
              <MapPin className="w-3 h-3" /> Country
            </label>
            <input
              type="text"
              value={country}
              onChange={(e) => setCountry(e.target.value)}
              placeholder="India"
              className="w-full bg-[#08100e] border border-slate-700 rounded-lg px-3 py-2 text-xs text-white"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Lat / Lon</label>
            <div className="flex gap-1.5">
              <input
                type="number"
                step="any"
                value={lat}
                onChange={(e) => setLat(e.target.value)}
                placeholder="11.41"
                className="w-1/2 bg-[#08100e] border border-slate-700 rounded-lg px-2 py-2 text-xs text-white"
              />
              <input
                type="number"
                step="any"
                value={lon}
                onChange={(e) => setLon(e.target.value)}
                placeholder="76.69"
                className="w-1/2 bg-[#08100e] border border-slate-700 rounded-lg px-2 py-2 text-xs text-white"
              />
            </div>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Season</label>
            <select
              value={season}
              onChange={(e) => setSeason(e.target.value)}
              className="w-full bg-[#08100e] border border-slate-700 rounded-lg px-2.5 py-2 text-xs text-white"
            >
              {SEASONS.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Time of Day</label>
            <select
              value={timeOfDay}
              onChange={(e) => setTimeOfDay(e.target.value)}
              className="w-full bg-[#08100e] border border-slate-700 rounded-lg px-2.5 py-2 text-xs text-white"
            >
              {TIMES.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex items-center justify-between pt-2">
          <div className="text-xs text-slate-500">
            {audioFile || imageFile ? "Ready for multimodal open-set inference." : "Drop or select at least one file."}
          </div>
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-sm font-semibold text-white disabled:opacity-50 transition"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <UploadCloud className="w-4 h-4" />}
            {loading ? "Running Preprocessing, OOD Gate & XAI..." : "Analyze Observation"}
          </button>
        </div>

        {error && (
          <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2">
            {error}
          </div>
        )}
      </form>

      {result && <ResultPanel bundle={result} knownSpecies={knownSpecies} />}
    </div>
  );
};
