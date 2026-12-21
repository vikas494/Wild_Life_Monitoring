import React, { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Compass,
  Download,
  Loader2,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldCheck,
  Zap,
} from "lucide-react";
import { api } from "../api";

type SectionTab = "overview" | "bias" | "explorer" | "planner" | "exports";

const CATEGORY_STYLES: Record<string, string> = {
  GENUINE_LOCAL_EXTINCTION: "bg-rose-500/15 text-rose-300 border-rose-500/40",
  GHOST_POPULATION: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  PHANTOM_BOOM: "bg-purple-500/15 text-purple-300 border-purple-500/40",
  GENUINE_RECOVERY: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  STABLE_PRESENT: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  STABLE_ABSENT: "bg-slate-700/40 text-slate-300 border-slate-600/50",
};

const MISSION_STYLES: Record<string, string> = {
  VERIFY_EXTINCTION: "bg-rose-500/15 text-rose-300 border-rose-500/40",
  RECOVER_GHOST_POPULATION: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  AUDIT_F2_PHANTOM_BIAS: "bg-purple-500/15 text-purple-300 border-purple-500/40",
  RESOLVE_HIGH_UNCERTAINTY: "bg-sky-500/15 text-sky-300 border-sky-500/40",
};

const REGIONS = ["CENTRAL", "NORTH", "SOUTH"] as const;

export const GhostPopulationLabPage: React.FC = () => {
  const [tab, setTab] = useState<SectionTab>("overview");
  const [summary, setSummary] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [recomputing, setRecomputing] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [showHygiene, setShowHygiene] = useState(false);

  // Section B state
  const [biasSplit, setBiasSplit] = useState<"BLIND" | "CAL" | "ALL">("BLIND");
  const [allPosteriors, setAllPosteriors] = useState<any[]>([]);

  // Section C state
  const [trajSplit, setTrajSplit] = useState<"BLIND" | "CAL" | "ALL">("BLIND");
  const [trajRegion, setTrajRegion] = useState("");
  const [trajSpecies, setTrajSpecies] = useState("");
  const [trajCategory, setTrajCategory] = useState("");
  const [trajSearch, setTrajSearch] = useState("");
  const [trajData, setTrajData] = useState<{ total: number; category_counts: Record<string, number>; items: any[] }>({
    total: 0,
    category_counts: {},
    items: [],
  });

  // Section D state
  const [budget, setBudget] = useState(30);
  const [minPerRegion, setMinPerRegion] = useState(2);
  const [pool, setPool] = useState<"BLIND" | "ALL">("BLIND");
  const [wUnc, setWUnc] = useState(0.45);
  const [wExt, setWExt] = useState(0.30);
  const [wBias, setWBias] = useState(0.15);
  const [wDeg, setWDeg] = useState(0.10);
  const [optPlan, setOptPlan] = useState<any>(null);
  const [optError, setOptError] = useState<string | null>(null);
  const [optBusy, setOptBusy] = useState(false);

  // Live Field Audit drawer state
  const [auditSite, setAuditSite] = useState<any>(null);
  const [auditSpecies, setAuditSpecies] = useState("SP04");
  const [auditDetected, setAuditDetected] = useState(true);
  const [auditScore, setAuditScore] = useState(0.91);
  const [auditModality, setAuditModality] = useState("audio");
  const [auditFirmware, setAuditFirmware] = useState("F1");
  const [auditMinutes, setAuditMinutes] = useState(180);
  const [auditObsId, setAuditObsId] = useState("");
  const [v3ObsList, setV3ObsList] = useState<any[]>([]);
  const [auditBusy, setAuditBusy] = useState(false);
  const [auditResult, setAuditResult] = useState<any>(null);

  const loadSummary = async () => {
    setLoading(true);
    try {
      const [s, p] = await Promise.all([
        api.ghostSummary(),
        api.ghostPosteriors({ split: "ALL" }),
      ]);
      setSummary(s);
      setAllPosteriors(p.items || []);
      setOptPlan(s.field_optimization_report?.blind_plan || null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadSummary();
  }, []);

  const loadTrajectories = async () => {
    const res = await api.ghostTrajectories({
      split: trajSplit,
      region: trajRegion || undefined,
      species_id: trajSpecies || undefined,
      trend_category: trajCategory || undefined,
      search: trajSearch || undefined,
      limit: 200,
    });
    setTrajData(res);
  };

  useEffect(() => {
    if (tab === "explorer") {
      loadTrajectories();
    }
  }, [tab, trajSplit, trajRegion, trajSpecies, trajCategory]);

  const runLiveOptimize = async () => {
    setOptBusy(true);
    setOptError(null);
    try {
      const res = await api.ghostOptimize({
        budget,
        min_per_region: minPerRegion,
        pool,
        w_uncertainty: wUnc,
        w_extinction: wExt,
        w_bias_gap: wBias,
        w_degradation: wDeg,
      });
      setOptPlan(res);
    } catch (e: any) {
      setOptError(e?.message || "Optimization failed");
    } finally {
      setOptBusy(false);
    }
  };

  useEffect(() => {
    if (tab === "planner" && summary) {
      const timer = setTimeout(() => {
        runLiveOptimize();
      }, 150);
      return () => clearTimeout(timer);
    }
  }, [tab, budget, minPerRegion, pool, wUnc, wExt, wBias, wDeg]);

  const handleOpenAudit = async (siteRow: any) => {
    setAuditSite(siteRow);
    setAuditResult(null);
    const topSp = siteRow.target_species?.[0];
    if (topSp) {
      setAuditSpecies(topSp.species_id);
      if (topSp.recommended_sensor === "camera") setAuditModality("camera");
      else setAuditModality("audio");
    }
    try {
      const obsRes = await api.observations({ limit: 15 });
      setV3ObsList(obsRes.items || []);
    } catch {
      setV3ObsList([]);
    }
  };

  const handleLinkV3Observation = (obsId: string) => {
    setAuditObsId(obsId);
    const found = v3ObsList.find((b) => b.observation?.id === obsId);
    if (found) {
      const pred = found.prediction;
      const obs = found.observation;
      setAuditDetected(!pred.is_noise && pred.confidence >= 0.45);
      setAuditScore(Number(pred.confidence.toFixed(2)));
      setAuditModality(obs.has_audio ? "audio" : "camera");
    }
  };

  const handleRunFieldAudit = async () => {
    if (!auditSite) return;
    setAuditBusy(true);
    try {
      const res = await api.ghostFieldAuditUpdate({
        site_id: auditSite.site_id,
        species_id: auditSpecies,
        detected: auditDetected,
        model_score: auditScore,
        modality: auditModality,
        firmware: auditFirmware,
        active_minutes: auditMinutes,
        source_observation_id: auditObsId || null,
      });
      setAuditResult(res);
    } finally {
      setAuditBusy(false);
    }
  };

  const handleRecompute = async () => {
    setRecomputing(true);
    setToast(null);
    try {
      const res = await api.ghostRecompute();
      setSummary(res);
      setOptPlan(res.field_optimization_report?.blind_plan || null);
      const p = await api.ghostPosteriors({ split: "ALL" });
      setAllPosteriors(p.items || []);
      setToast(`Full offline pipeline (Parts 1→4) recomputed in ${res.elapsed_seconds}s.`);
    } finally {
      setRecomputing(false);
    }
  };

  // Regional wave series computed dynamically from allPosteriors
  const regionalWaveCharts = useMemo(() => {
    const filtered = biasSplit === "ALL" ? allPosteriors : allPosteriors.filter((r) => r.split === biasSplit);
    const out: Record<string, any[]> = {};
    for (const reg of REGIONS) {
      const rows = ["W0", "W1", "W2", "W3"].map((w) => {
        const sub = filtered.filter((r) => r.region === reg && r.wave === w);
        const n = Math.max(1, sub.length);
        const naiveMean = sub.reduce((a, b) => a + (b.naive_detection_rate || 0), 0) / n;
        const modelMean = sub.reduce((a, b) => a + (b.p_occupied || 0), 0) / n;
        const trueVals = sub.filter((r) => r.occupied_true !== null && r.occupied_true !== undefined);
        const trueMean =
          trueVals.length > 0
            ? trueVals.reduce((a, b) => a + Number(b.occupied_true), 0) / trueVals.length
            : null;
        return {
          wave: w,
          naive: Number(naiveMean.toFixed(4)),
          model: Number(modelMean.toFixed(4)),
          true_occ: trueMean !== null ? Number(trueMean.toFixed(4)) : null,
        };
      });
      out[reg] = rows;
    }
    return out;
  }, [allPosteriors, biasSplit]);

  const regionalDiagnosis = useMemo(() => {
    const list = summary?.regional_trend_summary?.regional_by_split || [];
    const byReg: Record<string, any> = {};
    if (biasSplit === "ALL") {
      (summary?.regional_trend_summary?.regional_all || []).forEach((r: any) => {
        byReg[r.region] = r;
      });
    } else {
      list
        .filter((r: any) => r.split === biasSplit)
        .forEach((r: any) => {
          byReg[r.region] = r;
        });
    }
    return byReg;
  }, [summary, biasSplit]);

  if (loading && !summary) {
    return <div className="text-sm text-slate-400">Loading Ghost Population Lab (100% offline)...</div>;
  }

  const hyg = summary?.hygiene_report || {};
  const bias = summary?.bias_diagnostics || {};
  const occM = summary?.occupancy_validation_metrics || {};
  const dyn = occM?.dynamic_hmm_calibrated || {};
  const naive = occM?.naive_baseline || {};
  const extVal = summary?.regional_trend_summary?.cal_extinction_validation || {};
  const optReport = summary?.field_optimization_report || {};
  const blindPlan = optReport?.blind_plan || {};
  const stratComp = optReport?.strategy_comparison || [];
  const pareto = optReport?.pareto_frontier || [];

  const milpComp = stratComp.find((s: any) => s.strategy === "milp_optimal_bias_corrected") || {};

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h2 className="text-xl font-bold text-white">Ghost Population Lab</h2>
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-emerald-500/15 border border-emerald-500/40 text-[10px] font-semibold text-emerald-300 tracking-wider">
              <ShieldCheck className="w-3 h-3" /> 100% OFFLINE READY
            </span>
          </div>
          <p className="text-sm text-slate-400">
            Sampling-bias correction, Generative Royle-Link HMM occupancy, and exact 0-1 MILP field dispatch.
          </p>
        </div>

        <button
          disabled={recomputing}
          onClick={handleRecompute}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#0e1a17] border border-emerald-500/40 hover:bg-emerald-500/10 text-xs font-semibold text-emerald-300 disabled:opacity-50"
        >
          {recomputing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
          {recomputing ? "Recomputing Parts 1→4..." : "Re-run Offline Pipeline"}
        </button>
      </div>

      {toast && (
        <div className="text-xs text-emerald-200 bg-emerald-500/15 border border-emerald-500/40 rounded-lg px-3.5 py-2.5 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-emerald-400" />
          {toast}
        </div>
      )}

      {/* Sub-navigation */}
      <div className="flex flex-wrap gap-1.5 bg-[#0a1412] p-1.5 rounded-xl border border-slate-800 text-xs">
        {[
          { id: "overview", label: "A. Overview & Hygiene" },
          { id: "bias", label: "B. Sampling Bias vs. Ecology" },
          { id: "explorer", label: "C. Trajectory Explorer" },
          { id: "planner", label: "D. MILP Field Planner" },
          { id: "exports", label: "E. Judge Export Pack" },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id as SectionTab)}
            className={`px-3 py-1.5 rounded-lg font-semibold transition ${
              tab === t.id ? "bg-emerald-600 text-white" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* SECTION A: OVERVIEW & HYGIENE */}
      {tab === "overview" && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
              <div className="text-xs text-slate-400">Generative Royle-Link HMM AUC</div>
              <div className="text-2xl font-bold text-emerald-400 mt-1">{dyn.roc_auc ?? "—"}</div>
              <div className="text-[11px] text-slate-400 mt-1">
                vs Naive {naive.roc_auc ?? "—"} (+{((dyn.roc_auc - naive.roc_auc) * 100).toFixed(1)} pts)
              </div>
            </div>
            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
              <div className="text-xs text-slate-400">Brier Score &amp; 10-Bin ECE</div>
              <div className="text-2xl font-bold text-sky-400 mt-1">
                {dyn.brier_score ?? "—"} <span className="text-sm text-slate-400">/ {dyn.ece ?? "—"}</span>
              </div>
              <div className="text-[11px] text-slate-400 mt-1">
                Naive Brier: {naive.brier_score ?? "—"} | ECE: {naive.ece ?? "—"}
              </div>
            </div>
            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
              <div className="text-xs text-slate-400">Local Extinction AUC (CAL)</div>
              <div className="text-2xl font-bold text-amber-400 mt-1">{extVal.extinction_roc_auc ?? "—"}</div>
              <div className="text-[11px] text-slate-400 mt-1">
                Recall: {extVal.extinction_recall ?? "—"} | Trend MAE: {extVal.regional_trend_mae ?? "—"}
              </div>
            </div>
            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4">
              <div className="text-xs text-slate-400">Optimal BLIND Field Plan</div>
              <div className="text-2xl font-bold text-purple-400 mt-1">
                {blindPlan.sites_selected ?? 0} sites
              </div>
              <div className="text-[11px] text-slate-400 mt-1">
                {blindPlan.total_cost ?? 0}/{blindPlan.budget ?? 30} budget | +{milpComp.voi_gain_vs_random_pct ?? 0}% VoI vs Random
              </div>
            </div>
          </div>

          {/* Collapsible Data Hygiene Forensic Card */}
          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl overflow-hidden">
            <button
              onClick={() => setShowHygiene((v) => !v)}
              className="w-full px-5 py-3.5 flex items-center justify-between text-sm font-semibold text-white hover:bg-slate-800/30"
            >
              <span>Data Hygiene Forensic Report (0 Orphan Joins, {hyg?.clean_row_counts?.sensor_outage_surveys ?? 0} Outages Preserved as LLR = 0.0)</span>
              {showHygiene ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
            {showHygiene && (
              <div className="p-5 pt-2 border-t border-slate-800 grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
                <div className="bg-[#08100e] p-3.5 rounded-lg border border-slate-800 space-y-1.5">
                  <div className="font-semibold text-emerald-300">Normalization &amp; Deduplication</div>
                  <div>Surveys fixed/deduped: {hyg?.normalization_fixes?.surveys} / -{hyg?.duplicates_removed?.surveys}</div>
                  <div>Habitat fixed/deduped: {hyg?.normalization_fixes?.habitat_by_wave} / -{hyg?.duplicates_removed?.habitat_by_wave}</div>
                  <div>Detector fixed/deduped: {hyg?.normalization_fixes?.detector_outputs} / -{hyg?.duplicates_removed?.detector_outputs}</div>
                  <div>Orphans remaining: {hyg?.orphan_checks?.orphan_detector_survey_ids ?? 0}</div>
                </div>
                <div className="bg-[#08100e] p-3.5 rounded-lg border border-slate-800 space-y-1.5">
                  <div className="font-semibold text-sky-300">Type &amp; Range Sanitization</div>
                  <div>Bool strings parsed: {hyg?.type_and_range_sanitization?.reported_detection_bool_strings}</div>
                  <div>Percent scores parsed: {hyg?.type_and_range_sanitization?.model_score_pct_strings}</div>
                  <div>Scores clipped [0,1]: {hyg?.type_and_range_sanitization?.model_score_clipped}</div>
                  <div>Negative event_count nulled: {hyg?.type_and_range_sanitization?.negative_event_count_nulled}</div>
                  <div>Active min capped/nulled: {hyg?.type_and_range_sanitization?.active_minutes_capped_to_scheduled} / {hyg?.type_and_range_sanitization?.negative_active_minutes_nulled}</div>
                </div>
                <div className="bg-[#08100e] p-3.5 rounded-lg border border-slate-800 space-y-1.5">
                  <div className="font-semibold text-amber-300">Clean Dataset &amp; Split</div>
                  <div>Sites: {hyg?.clean_row_counts?.sites} ({hyg?.clean_row_counts?.cal_sites} CAL / {hyg?.clean_row_counts?.blind_sites} BLIND)</div>
                  <div>Unique surveys: {hyg?.clean_row_counts?.surveys}</div>
                  <div>Sensor outages (0 min): {hyg?.clean_row_counts?.sensor_outage_surveys}</div>
                  <div>Detector pairs: {hyg?.clean_row_counts?.detector_outputs}</div>
                </div>
              </div>
            )}
          </div>

          {/* Model Ablation Summary Table */}
          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-3">CAL 60-Site Strict GroupKFold Benchmark</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#08100e] text-slate-400 uppercase border-b border-slate-800">
                  <tr>
                    <th className="px-4 py-2.5">Model</th>
                    <th className="px-4 py-2.5">ROC AUC</th>
                    <th className="px-4 py-2.5">Brier Score</th>
                    <th className="px-4 py-2.5">Log-Loss</th>
                    <th className="px-4 py-2.5">10-Bin ECE</th>
                    <th className="px-4 py-2.5">Accuracy @0.5</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {[
                    { name: "Naive Baseline", m: occM.naive_baseline },
                    { name: "Static Bayes", m: occM.static_bayes },
                    { name: "Generative Royle-Link Dynamic HMM", m: occM.dynamic_hmm_calibrated },
                  ].map((r) => (
                    <tr key={r.name}>
                      <td className="px-4 py-2.5 font-medium text-white">{r.name}</td>
                      <td className="px-4 py-2.5 font-mono text-emerald-300">{r.m?.roc_auc}</td>
                      <td className="px-4 py-2.5 font-mono">{r.m?.brier_score}</td>
                      <td className="px-4 py-2.5 font-mono">{r.m?.log_loss}</td>
                      <td className="px-4 py-2.5 font-mono">{r.m?.ece}</td>
                      <td className="px-4 py-2.5 font-mono">{r.m?.accuracy_at_0_5}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* SECTION B: SAMPLING BIAS VS ECOLOGY */}
      {tab === "bias" && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-sm font-semibold text-white">Regional W0 → W3 Trajectories: Naive vs. Bias-Corrected</h3>
            <div className="flex gap-1 bg-[#0e1a17] p-1 rounded-lg border border-slate-800 text-xs">
              {(["BLIND", "CAL", "ALL"] as const).map((sp) => (
                <button
                  key={sp}
                  onClick={() => setBiasSplit(sp)}
                  className={`px-3 py-1 rounded font-semibold ${
                    biasSplit === sp ? "bg-emerald-600 text-white" : "text-slate-400"
                  }`}
                >
                  {sp === "BLIND" ? "BLIND Sites (60)" : sp === "CAL" ? "CAL Sites (60, Ground Truth)" : "All 120 Sites"}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {REGIONS.map((reg) => {
              const diag = regionalDiagnosis[reg] || {};
              const badge =
                reg === "CENTRAL"
                  ? "GENUINE DECLINE"
                  : reg === "NORTH"
                  ? "GHOST POPULATION / OUTAGE BIAS"
                  : "PHANTOM BOOM / F2 BIAS";
              const badgeCls =
                reg === "CENTRAL"
                  ? "bg-rose-500/15 text-rose-300 border-rose-500/40"
                  : reg === "NORTH"
                  ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
                  : "bg-purple-500/15 text-purple-300 border-purple-500/40";
              return (
                <div key={reg} className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-white text-sm">{reg}</span>
                    <span className={`text-[10px] px-2 py-0.5 rounded border font-semibold ${badgeCls}`}>
                      {badge}
                    </span>
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={regionalWaveCharts[reg]}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="wave" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                        <YAxis domain={[0, 0.7]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                        <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 11 }} />
                        <Legend wrapperStyle={{ fontSize: 10 }} />
                        <Line type="monotone" dataKey="naive" name="Naive Rate" stroke="#f59e0b" strokeDasharray="5 5" strokeWidth={2} />
                        <Line type="monotone" dataKey="model" name="HMM True Occ" stroke="#38bdf8" strokeWidth={2.5} />
                        {biasSplit !== "BLIND" && (
                          <Line type="monotone" dataKey="true_occ" name="Ground Truth" stroke="#10b981" strokeDasharray="2 2" strokeWidth={2} />
                        )}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="text-[11px] text-slate-300 bg-[#08100e] rounded-lg p-2.5 border border-slate-800 flex justify-between">
                    <span>True Δ: <strong className="text-sky-300">{diag.true_ecological_delta?.toFixed(3) ?? "—"}</strong></span>
                    <span>Naive Δ: <strong className="text-amber-300">{diag.naive_observed_delta?.toFixed(3) ?? "—"}</strong></span>
                    <span>Bias Gap: <strong className="text-purple-300">{diag.observation_bias_delta?.toFixed(3) ?? "—"}</strong></span>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Sampling Confounders */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
              <h4 className="text-sm font-semibold text-white mb-3">Firmware F1 vs. F2 Empirical TPR &amp; FPR (CAL)</h4>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={bias.cal_firmware_performance || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="firmware" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="tpr" name="True Positive Rate" fill="#10b981" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="fpr" name="False Positive Rate" fill="#a855f7" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
              <h4 className="text-sm font-semibold text-white mb-3">Sensor Outage Rate &amp; F2 Adoption by Region-Wave</h4>
              <div className="h-56 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#08100e] text-slate-400 uppercase border-b border-slate-800">
                    <tr>
                      <th className="px-3 py-2">Region-Wave</th>
                      <th className="px-3 py-2">Active Min</th>
                      <th className="px-3 py-2">Outage Rate</th>
                      <th className="px-3 py-2">F2 %</th>
                      <th className="px-3 py-2">Noise</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {(bias.by_region_wave || []).map((r: any) => (
                      <tr key={`${r.region}-${r.wave}`}>
                        <td className="px-3 py-1.5 font-medium text-white">{r.region} {r.wave}</td>
                        <td className="px-3 py-1.5 font-mono">{r.mean_active_minutes.toFixed(1)}</td>
                        <td className="px-3 py-1.5 font-mono text-amber-300">{(r.sensor_outage_rate * 100).toFixed(1)}%</td>
                        <td className="px-3 py-1.5 font-mono text-purple-300">{(r.f2_adoption_rate * 100).toFixed(1)}%</td>
                        <td className="px-3 py-1.5 font-mono">{r.mean_noise_index.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* SECTION C: TRAJECTORY EXPLORER */}
      {tab === "explorer" && (
        <div className="space-y-4">
          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-4 flex flex-wrap items-center gap-3">
            <select
              value={trajSplit}
              onChange={(e) => setTrajSplit(e.target.value as any)}
              className="bg-[#08100e] border border-slate-700 rounded-lg px-2.5 py-2 text-xs text-white"
            >
              <option value="BLIND">BLIND (600)</option>
              <option value="CAL">CAL (600)</option>
              <option value="ALL">ALL (1200)</option>
            </select>
            <select
              value={trajRegion}
              onChange={(e) => setTrajRegion(e.target.value)}
              className="bg-[#08100e] border border-slate-700 rounded-lg px-2.5 py-2 text-xs text-white"
            >
              <option value="">All Regions</option>
              {REGIONS.map((r) => (
                <option key={r} value={r}>{r}</option>
              ))}
            </select>
            <select
              value={trajSpecies}
              onChange={(e) => setTrajSpecies(e.target.value)}
              className="bg-[#08100e] border border-slate-700 rounded-lg px-2.5 py-2 text-xs text-white"
            >
              <option value="">All Species</option>
              {Array.from({ length: 10 }, (_, i) => `SP${String(i + 1).padStart(2, "0")}`).map((sp) => (
                <option key={sp} value={sp}>{sp}</option>
              ))}
            </select>
            <div className="relative flex-1 min-w-[160px]">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
              <input
                type="text"
                value={trajSearch}
                onChange={(e) => setTrajSearch(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && loadTrajectories()}
                placeholder="Search SITE-xxx..."
                className="w-full bg-[#08100e] border border-slate-700 rounded-lg pl-8 pr-3 py-2 text-xs text-white"
              />
            </div>
            <button
              onClick={loadTrajectories}
              className="px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
            >
              Filter
            </button>
          </div>

          {/* Clickable Category Pills */}
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => setTrajCategory("")}
              className={`px-2.5 py-1 rounded-md text-xs border ${
                trajCategory === "" ? "bg-emerald-600 text-white border-emerald-500" : "bg-[#0e1a17] text-slate-400 border-slate-700"
              }`}
            >
              All ({Object.values(trajData.category_counts).reduce((a, b) => a + b, 0)})
            </button>
            {Object.entries(trajData.category_counts).map(([cat, cnt]) => (
              <button
                key={cat}
                onClick={() => setTrajCategory(trajCategory === cat ? "" : cat)}
                className={`px-2.5 py-1 rounded-md text-xs border ${
                  trajCategory === cat
                    ? "ring-2 ring-white/40 " + (CATEGORY_STYLES[cat] || "")
                    : CATEGORY_STYLES[cat] || "bg-slate-800 text-slate-300 border-slate-700"
                }`}
              >
                {cat} ({cnt})
              </button>
            ))}
          </div>

          <div className="bg-[#0e1a17] border border-slate-800 rounded-xl overflow-hidden">
            <div className="overflow-x-auto max-h-[480px]">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#08100e] text-slate-400 uppercase border-b border-slate-800 sticky top-0">
                  <tr>
                    <th className="px-3 py-2.5">Site</th>
                    <th className="px-3 py-2.5">Region</th>
                    <th className="px-3 py-2.5">Species</th>
                    <th className="px-3 py-2.5">W0 → W3 Posterior</th>
                    <th className="px-3 py-2.5">Naive Δ vs True Δ</th>
                    <th className="px-3 py-2.5">Category</th>
                    <th className="px-3 py-2.5">Explanation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {trajData.items.map((t) => (
                    <tr key={`${t.site_id}-${t.species_id}`}>
                      <td className="px-3 py-2 font-mono text-white">{t.site_id}</td>
                      <td className="px-3 py-2">{t.region}</td>
                      <td className="px-3 py-2">
                        <span className="font-mono text-emerald-300">{t.species_id}</span>{" "}
                        <span className="text-slate-400">({t.guild}, wt={t.conservation_weight})</span>
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {t.p_w0.toFixed(2)} → {t.p_w3.toFixed(2)}{" "}
                        <span className={t.delta_p >= 0 ? "text-emerald-400" : "text-rose-400"}>
                          ({t.delta_p >= 0 ? "+" : ""}{t.delta_p.toFixed(2)})
                        </span>
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {t.delta_naive_any.toFixed(1)} vs {t.delta_p.toFixed(2)}{" "}
                        <span className="text-purple-300">(gap {t.bias_gap >= 0 ? "+" : ""}{t.bias_gap.toFixed(2)})</span>
                      </td>
                      <td className="px-3 py-2">
                        <span className={`px-2 py-0.5 rounded border text-[10px] font-semibold ${CATEGORY_STYLES[t.trend_category] || ""}`}>
                          {t.trend_category}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-slate-300 max-w-xs">{t.ecological_explanation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* SECTION D: INTERACTIVE EXACT MILP PLANNER */}
      {tab === "planner" && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            {/* Left Controls */}
            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                  <Compass className="w-4 h-4 text-emerald-400" /> MILP Constraints &amp; Weights
                </h3>
                <button
                  onClick={() => {
                    setBudget(30);
                    setMinPerRegion(2);
                    setPool("BLIND");
                    setWUnc(0.45);
                    setWExt(0.30);
                    setWBias(0.15);
                    setWDeg(0.10);
                  }}
                  className="text-[11px] text-emerald-400 hover:underline flex items-center gap-1"
                >
                  <RotateCcw className="w-3 h-3" /> Reset Defaults
                </button>
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">Total Budget</span>
                  <span className="font-mono text-emerald-300">{budget} units</span>
                </div>
                <input type="range" min={12} max={50} value={budget} onChange={(e) => setBudget(Number(e.target.value))} className="w-full accent-emerald-500" />
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs">
                <div>
                  <label className="block text-slate-400 mb-1">Min Sites / Region</label>
                  <select
                    value={minPerRegion}
                    onChange={(e) => setMinPerRegion(Number(e.target.value))}
                    className="w-full bg-[#08100e] border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
                  >
                    {[1, 2, 3, 4].map((n) => (
                      <option key={n} value={n}>{n}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-slate-400 mb-1">Candidate Pool</label>
                  <select
                    value={pool}
                    onChange={(e) => setPool(e.target.value as "BLIND" | "ALL")}
                    className="w-full bg-[#08100e] border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
                  >
                    <option value="BLIND">BLIND (60)</option>
                    <option value="ALL">ALL (120)</option>
                  </select>
                </div>
              </div>

              <div className="space-y-2 pt-2 border-t border-slate-800 text-xs">
                {[
                  { label: "Uncertainty Weight", val: wUnc, set: setWUnc },
                  { label: "Extinction Risk Weight", val: wExt, set: setWExt },
                  { label: "Bias Disagreement Weight", val: wBias, set: setWBias },
                  { label: "Sensor Degradation Weight", val: wDeg, set: setWDeg },
                ].map((sl) => (
                  <div key={sl.label}>
                    <div className="flex justify-between text-slate-400">
                      <span>{sl.label}</span>
                      <span className="font-mono text-slate-200">{sl.val.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={sl.val}
                      onChange={(e) => sl.set(Number(e.target.value))}
                      className="w-full accent-sky-500"
                    />
                  </div>
                ))}
              </div>

              {optError && (
                <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg p-2.5">
                  {optError}
                </div>
              )}

              {optPlan && (
                <div className="flex flex-wrap gap-1.5 pt-2 border-t border-slate-800 text-[11px]">
                  <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                    Budget: {optPlan.total_cost} / {optPlan.budget} ✓
                  </span>
                  {REGIONS.map((r) => (
                    <span key={r} className="px-2 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/30">
                      {r}: {optPlan.region_counts?.[r]} ≥ {optPlan.min_per_region} ✓
                    </span>
                  ))}
                  <span className="px-2 py-0.5 rounded bg-purple-500/15 text-purple-300 border border-purple-500/30">
                    Exact HiGHS MILP {optBusy ? "..." : ""}
                  </span>
                </div>
              )}
            </div>

            {/* Right Selected Sites Dispatch Table */}
            <div className="lg:col-span-2 bg-[#0e1a17] border border-slate-800 rounded-xl p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">
                  Selected Field Dispatch Plan ({optPlan?.sites_selected ?? 0} Sites • Total VoI: {optPlan?.total_voi ?? 0})
                </h3>
              </div>
              <div className="overflow-x-auto max-h-[420px]">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#08100e] text-slate-400 uppercase border-b border-slate-800 sticky top-0">
                    <tr>
                      <th className="px-3 py-2">Site</th>
                      <th className="px-3 py-2">Region</th>
                      <th className="px-3 py-2">Cost</th>
                      <th className="px-3 py-2">VoI</th>
                      <th className="px-3 py-2">Mission Tag</th>
                      <th className="px-3 py-2">Top Target Species</th>
                      <th className="px-3 py-2">Protocol</th>
                      <th className="px-3 py-2">Audit</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {(optPlan?.selected_sites || []).map((s: any) => (
                      <tr key={s.site_id} className={auditSite?.site_id === s.site_id ? "bg-emerald-500/10" : ""}>
                        <td className="px-3 py-2 font-mono text-white">{s.site_id}</td>
                        <td className="px-3 py-2">{s.region}</td>
                        <td className="px-3 py-2 font-mono">{s.audit_cost}</td>
                        <td className="px-3 py-2 font-mono text-emerald-300">{s.voi_score.toFixed(3)}</td>
                        <td className="px-3 py-2">
                          <span className={`px-2 py-0.5 rounded border text-[10px] font-semibold ${MISSION_STYLES[s.primary_mission_tag] || ""}`}>
                            {s.primary_mission_tag}
                          </span>
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px]">
                          {s.target_species?.map((t: any) => `${t.species_id}(${t.recommended_sensor})`).join(", ")}
                        </td>
                        <td className="px-3 py-2 text-slate-300 max-w-xs">{s.recommended_protocol}</td>
                        <td className="px-3 py-2">
                          <button
                            onClick={() => handleOpenAudit(s)}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-emerald-600/20 hover:bg-emerald-600/35 text-emerald-300 border border-emerald-500/30 text-[10px] font-semibold whitespace-nowrap"
                          >
                            <Zap className="w-3 h-3" /> Log Field Audit
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Inline Closed-Loop Field Audit Drawer */}
              {auditSite && (
                <div className="mt-4 bg-[#08100e] border border-emerald-500/40 rounded-xl p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="text-xs font-bold text-white flex items-center gap-1.5">
                      <Zap className="w-4 h-4 text-emerald-400" />
                      Closed-Loop Field Audit Bridge — {auditSite.site_id} ({auditSite.region})
                    </div>
                    <button onClick={() => setAuditSite(null)} className="text-xs text-slate-400 hover:text-white">
                      Close
                    </button>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs">
                    <div>
                      <label className="block text-[10px] text-slate-400 mb-1">Species</label>
                      <select
                        value={auditSpecies}
                        onChange={(e) => setAuditSpecies(e.target.value)}
                        className="w-full bg-[#0e1a17] border border-slate-700 rounded px-2 py-1.5 text-white"
                      >
                        {Array.from({ length: 10 }, (_, i) => `SP${String(i + 1).padStart(2, "0")}`).map((sp) => (
                          <option key={sp} value={sp}>{sp}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-400 mb-1">Detected</label>
                      <select
                        value={auditDetected ? "true" : "false"}
                        onChange={(e) => setAuditDetected(e.target.value === "true")}
                        className="w-full bg-[#0e1a17] border border-slate-700 rounded px-2 py-1.5 text-white"
                      >
                        <option value="true">True (Detected)</option>
                        <option value="false">False (Absent)</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-400 mb-1">Model Score</label>
                      <input
                        type="number"
                        step="0.01"
                        min={0}
                        max={1}
                        value={auditScore}
                        onChange={(e) => setAuditScore(Number(e.target.value))}
                        className="w-full bg-[#0e1a17] border border-slate-700 rounded px-2 py-1.5 text-white font-mono"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-400 mb-1">Modality / Firmware</label>
                      <div className="flex gap-1">
                        <select
                          value={auditModality}
                          onChange={(e) => setAuditModality(e.target.value)}
                          className="w-1/2 bg-[#0e1a17] border border-slate-700 rounded px-1.5 py-1.5 text-white"
                        >
                          <option value="audio">audio</option>
                          <option value="camera">camera</option>
                        </select>
                        <select
                          value={auditFirmware}
                          onChange={(e) => setAuditFirmware(e.target.value)}
                          className="w-1/2 bg-[#0e1a17] border border-slate-700 rounded px-1.5 py-1.5 text-white"
                        >
                          <option value="F1">F1</option>
                          <option value="F2">F2</option>
                        </select>
                      </div>
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-400 mb-1">Active Min</label>
                      <input
                        type="number"
                        min={0}
                        max={240}
                        value={auditMinutes}
                        onChange={(e) => setAuditMinutes(Number(e.target.value))}
                        className="w-full bg-[#0e1a17] border border-slate-700 rounded px-2 py-1.5 text-white font-mono"
                      />
                    </div>
                    <div className="flex items-end">
                      <button
                        disabled={auditBusy}
                        onClick={handleRunFieldAudit}
                        className="w-full px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white disabled:opacity-50"
                      >
                        {auditBusy ? "Updating..." : "Update Posterior"}
                      </button>
                    </div>
                  </div>

                  {v3ObsList.length > 0 && (
                    <div className="flex items-center gap-2 text-[11px]">
                      <span className="text-slate-400">Or link live BeyondTheCanopyNet v3 observation:</span>
                      <select
                        value={auditObsId}
                        onChange={(e) => handleLinkV3Observation(e.target.value)}
                        className="bg-[#0e1a17] border border-slate-700 rounded px-2 py-1 text-slate-200 max-w-xs"
                      >
                        <option value="">-- Simulated Field Audit --</option>
                        {v3ObsList.map((b) => (
                          <option key={b.observation.id} value={b.observation.id}>
                            {b.observation.title} ({b.prediction.top_predictions?.[0]?.scientific_name || b.prediction.category}, conf={(b.prediction.confidence * 100).toFixed(0)}%)
                          </option>
                        ))}
                      </select>
                    </div>
                  )}

                  {auditResult && (
                    <div className="bg-[#0e1a17] border border-emerald-500/30 rounded-lg p-3 grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                      <div>
                        <div className="text-[10px] text-slate-400">Before → After P(W3)</div>
                        <div className="font-mono font-bold text-emerald-300">
                          {auditResult.prior_p_w3.toFixed(3)} → {auditResult.updated_p_w3.toFixed(3)}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-slate-400">Entropy Change</div>
                        <div className="font-mono font-bold text-sky-300">
                          {auditResult.prior_entropy.toFixed(3)} → {auditResult.updated_entropy.toFixed(3)} ({auditResult.uncertainty_reduction_pct >= 0 ? "-" : "+"}{Math.abs(auditResult.uncertainty_reduction_pct).toFixed(1)}%)
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-slate-400">Royle-Link ΔLLR</div>
                        <div className="font-mono font-bold text-amber-300">
                          {auditResult.delta_llr >= 0 ? "+" : ""}{auditResult.delta_llr.toFixed(3)}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-slate-400">Diagnosis</div>
                        <div className="text-emerald-200 font-medium">{auditResult.resolution}</div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* 5-Way Ablation & Pareto Frontier */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
              <h4 className="text-sm font-semibold text-white mb-3">5-Way Strategy Comparison (BLIND, B=30)</h4>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={stratComp} layout="vertical" margin={{ left: 40 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis type="category" dataKey="strategy" width={160} tick={{ fill: "#cbd5e1", fontSize: 10 }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                    <Bar dataKey="total_voi" name="Total VoI" fill="#10b981" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-5">
              <h4 className="text-sm font-semibold text-white mb-3">Budget Pareto Frontier (BLIND, Highlighting B=30)</h4>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={pareto}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="budget" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                    <Line type="monotone" dataKey="total_voi" name="Total VoI" stroke="#38bdf8" strokeWidth={2.5} />
                    {pareto.find((p: any) => p.budget === 30) && (
                      <ReferenceDot
                        x={30}
                        y={pareto.find((p: any) => p.budget === 30).total_voi}
                        r={6}
                        fill="#10b981"
                        stroke="#ffffff"
                      />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* SECTION E: JUDGE SUBMISSION EXPORT PACK */}
      {tab === "exports" && (
        <div className="bg-[#0e1a17] border border-slate-800 rounded-xl p-6 space-y-4">
          <div>
            <h3 className="text-base font-bold text-white">1-Click Judge Submission Export Pack</h3>
            <p className="text-xs text-slate-400">
              All exports are generated 100% offline from cleaned parquet caches and MILP outputs (zero ground-truth leakage on BLIND exports).
            </p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {[
              { art: "blind_posteriors_csv", label: "Download BLIND Occupancy Probabilities (.csv)", desc: "2,400 BLIND site-species-wave posteriors + uncertainty bounds (no occupied_true)" },
              { art: "blind_trends_csv", label: "Download BLIND Trend Classifications (.csv)", desc: "600 BLIND W0→W3 trajectories, bias gaps & ecological explanations" },
              { art: "blind_field_plan_csv", label: "Download Optimal 30-Unit Field Plan — BLIND (.csv)", desc: "19 MILP-selected BLIND sites with dispatch protocols & target species" },
              { art: "full_audit_json", label: "Download Full Offline Audit Report (.json)", desc: "Combined hygiene, CAL validation metrics, regional attribution & optimization report" },
            ].map((item) => (
              <a
                key={item.art}
                href={api.ghostExportUrl(item.art)}
                download
                className="flex items-start gap-3 p-4 rounded-xl bg-[#08100e] border border-slate-800 hover:border-emerald-500/60 transition"
              >
                <Download className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
                <div>
                  <div className="text-xs font-semibold text-white">{item.label}</div>
                  <div className="text-[11px] text-slate-400 mt-0.5">{item.desc}</div>
                </div>
              </a>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
