/**
 * Canonical Reality Engine API client.
 *
 * Every production screen imports from here — never `fetch()` directly, never
 * a static row array. `client.ts` owns the transport and the error contract;
 * the resource modules own the endpoints; `adapters.ts` converts server DTOs
 * into the row types the UI renders.
 */
export * from "./client";
export * from "./types";
export * from "./adapters";
export * from "./sessions";
export * from "./worlds";
export * from "./evidence";
export * from "./evidence-quality";
export * from "./analysis";
export * from "./platform";
export * from "./unsupported";
export * from "./worldir";
export * from "./reconstructions";
export * from "./readiness";
export * from "./scale";
export * from "./version-evidence";
export * from "./reconstruction-decision";
export * from "./sites";
export * from "./geo";
export * from "./checks";
export * from "./quality";
export * from "./hooks";
export * from "./capture-requests";
export * from "./corrections";
export * from "./geo-anchor-model";
export * from "./construction";
export * from "./navigation";
export * from "./splats";
export * from "./temporal";
export * from "./bcf";
export * from "./surface-quality";
export * from "./drawings";
export * from "./mep";
export * from "./collab";
export * from "./takeoff";
export * from "./life-safety";
export * from "./thermal-envelope";

/**
 * The row shapes the API layer emits are the UI's view model; re-exported here
 * so screens import one module instead of two.
 */
export type {
  AnalysisRow,
  EvidenceProcessingState,
  EvidenceRow,
  EvidenceType,
  PlaceRow,
  ProcessingState,
  ReportRow,
  ResultRow,
  SessionRow,
  SessionStage,
  WorldRow,
  WorldVersionRow,
} from "@/lib/types";
