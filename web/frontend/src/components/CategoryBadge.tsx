import React from "react";
import type { CategoryType } from "../types";

const STYLES: Record<CategoryType, string> = {
  KNOWN_SPECIES: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  UNKNOWN_SPECIES: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  AMBIGUOUS_CONFLICT: "bg-orange-500/15 text-orange-300 border-orange-500/40",
  UNFAMILIAR_OBSERVATION: "bg-purple-500/15 text-purple-300 border-purple-500/40",
};

export const CategoryBadge: React.FC<{
  category: CategoryType;
  isNoise?: boolean;
}> = ({ category, isNoise }) => {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span
        className={`inline-flex items-center px-2.5 py-1 rounded-md text-xs font-semibold border tracking-wide ${
          STYLES[category] || "bg-slate-700 text-slate-200 border-slate-600"
        }`}
      >
        {category}
      </span>
      {isNoise && (
        <span className="inline-flex items-center px-2.5 py-1 rounded-md text-xs font-semibold border bg-rose-500/15 text-rose-300 border-rose-500/40">
          ENVIRONMENTAL_NOISE
        </span>
      )}
    </div>
  );
};
