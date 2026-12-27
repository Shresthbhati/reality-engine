"use client";

import { useEffect, useState } from "react";
import PageHeader from "@/components/ui/PageHeader";
import { apiGet } from "@/lib/api/client";

interface Model {
  key: string;
  name: string;
  task: string;
  licence: string | null;
  commercial: boolean | null;
  status: string;
  detail?: string;
  measured_at?: string;
}

interface Group {
  number: number;
  name: string;
  engines: { name: string; status: string }[];
}

interface Run {
  run: string;
  reference: string;
  metric: string;
  status: string;
  photos: number;
  models: Record<string, number>;
  best_single_chosen_on_fit_points: number;
  fused_weighted: number;
  fusion_beats_best_single: boolean;
  failed_branches: Record<string, string>;
}

const tally = (engines: Group["engines"]) =>
  Object.entries(
    engines.reduce<Record<string, number>>((n, e) => ({ ...n, [e.status]: (n[e.status] ?? 0) + 1 }), {}),
  )
    .map(([status, count]) => `${count} ${status.replace(/_/g, " ")}`)
    .join(", ");

const percent = (value: number | null | undefined) =>
  typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : "unknown";

const licenceText = (licensed: boolean | null | undefined) =>
  licensed === true ? "commercial use allowed" : licensed === false ? "non-commercial" : "licence unclear";

const headingId = (prefix: string, value: string) =>
  `${prefix}-${value.replace(/[^a-zA-Z0-9_-]/g, "-")}`;

const focusRing =
  "focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]";

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export default function EnginesPage() {
  const [models, setModels] = useState<Model[] | null>(null);
  const [groups, setGroups] = useState<Group[] | null>(null);
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [unreadable, setUnreadable] = useState<string[]>([]);
  const [catalogueError, setCatalogueError] = useState<string | null>(null);
  const [ensembleError, setEnsembleError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [settledKey, setSettledKey] = useState(-1);
  const loading = settledKey !== reloadKey;

  useEffect(() => {
    let active = true;

    Promise.allSettled([
      apiGet<{ hub_models?: Model[]; registry?: Group[] }>("/api/engines/catalogue"),
      apiGet<{ runs?: Run[]; unreadable?: string[] }>("/api/engines/ensemble"),
    ]).then(([catalogueResult, ensembleResult]) => {
      if (!active) return;

      if (catalogueResult.status === "fulfilled") {
        setModels(Array.isArray(catalogueResult.value.hub_models) ? catalogueResult.value.hub_models : []);
        setGroups(Array.isArray(catalogueResult.value.registry) ? catalogueResult.value.registry : []);
        setCatalogueError(null);
      } else {
        setModels(null);
        setGroups(null);
        setCatalogueError(errorMessage(catalogueResult.reason));
      }

      if (ensembleResult.status === "fulfilled") {
        setRuns(Array.isArray(ensembleResult.value.runs) ? ensembleResult.value.runs : []);
        setUnreadable(Array.isArray(ensembleResult.value.unreadable) ? ensembleResult.value.unreadable : []);
        setEnsembleError(null);
      } else {
        setRuns(null);
        setUnreadable([]);
        setEnsembleError(errorMessage(ensembleResult.reason));
      }

      setSettledKey(reloadKey);
    });

    return () => {
      active = false;
    };
  }, [reloadKey]);

  const retry = () => setReloadKey((k) => k + 1);

  const hasError = Boolean(catalogueError || ensembleError);
  const cell = "py-1.5 pr-4 text-left align-top";

  return (
    <div className="flex flex-col h-full overflow-hidden">
      <PageHeader
        title="Engines"
        action={
          hasError ? (
            <button
              type="button"
              onClick={retry}
              disabled={loading}
              className={`px-3 py-1.5 text-xs font-medium rounded border cursor-pointer disabled:opacity-50 ${focusRing}`}
              style={{ borderColor: "var(--border)", color: "var(--text-primary)" }}
            >
              {loading ? "Retrying…" : "Retry"}
            </button>
          ) : undefined
        }
      />
      <div
        className="flex-1 overflow-auto px-4 sm:px-6 py-4 sm:py-5 space-y-8 text-xs"
        style={{ color: "var(--text-secondary)" }}
        aria-busy={loading}
      >
        {loading && models === null && runs === null && !hasError && (
          <p role="status" aria-live="polite">
            Loading engines…
          </p>
        )}

        {catalogueError && (
          <div
            role="alert"
            className="rounded border p-3 space-y-1"
            style={{ borderColor: "var(--warning)", color: "var(--warning)" }}
          >
            <p className="font-medium">Engine catalogue could not be loaded.</p>
            <p className="break-words">{catalogueError}</p>
          </div>
        )}

        {ensembleError && (
          <div
            role="alert"
            className="rounded border p-3 space-y-1"
            style={{ borderColor: "var(--warning)", color: "var(--warning)" }}
          >
            <p className="font-medium">Ensemble reports could not be loaded.</p>
            <p className="break-words">{ensembleError}</p>
          </div>
        )}

        {models !== null && (
          <section aria-labelledby="models-heading">
            <h2 id="models-heading" className="text-sm font-semibold mb-1" style={{ color: "var(--text-primary)" }}>
              Local models
            </h2>
            <p className="mb-3">
              “runs” means it passed a recorded smoke test on the date shown; it is not re-checked now and is not a
              measure of accuracy. Models without cleared commercial licences run only in developer mode.
            </p>
            {models.length === 0 ? (
              <p role="status">No local models reported by the backend.</p>
            ) : (
              <>
                <div className="hidden sm:block overflow-x-auto">
                  <table className="w-full">
                    <caption className="sr-only">Local model status and licences</caption>
                    <thead style={{ color: "var(--text-tertiary)" }}>
                      <tr>
                        {["Model", "Task", "Status", "Licence"].map((h) => (
                          <th key={h} scope="col" className={cell}>
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {models.map((m) => (
                        <tr key={m.key} className="border-t" style={{ borderColor: "var(--border-subtle)" }}>
                          <td className={cell} style={{ color: "var(--text-primary)" }}>
                            {m.name} <span style={{ color: "var(--text-tertiary)" }}>{m.key}</span>
                          </td>
                          <td className={cell}>{m.task.replace(/_/g, " ")}</td>
                          <td
                            className={cell}
                            style={{ color: m.status === "runs" ? "var(--success)" : "var(--warning)" }}
                          >
                            {m.status}
                            {m.measured_at ? ` · ${m.measured_at.slice(0, 10)}` : ""}
                            {m.status !== "runs" && m.detail ? (
                              <div className="mt-0.5 break-words" style={{ color: "var(--text-secondary)" }}>
                                {m.detail}
                              </div>
                            ) : null}
                          </td>
                          <td className={`${cell} break-words`}>
                            {m.licence ?? "not stated"} · {licenceText(m.commercial)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <ul className="sm:hidden divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                  {models.map((m) => (
                    <li
                      key={m.key}
                      className="py-2.5 space-y-1 border-t first:border-t-0"
                      style={{ borderColor: "var(--border-subtle)" }}
                    >
                      <div className="font-medium break-words" style={{ color: "var(--text-primary)" }}>
                        {m.name} <span className="font-normal" style={{ color: "var(--text-tertiary)" }}>{m.key}</span>
                      </div>
                      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
                        <dt style={{ color: "var(--text-tertiary)" }}>Task</dt>
                        <dd className="min-w-0 break-words">{m.task.replace(/_/g, " ")}</dd>
                        <dt style={{ color: "var(--text-tertiary)" }}>Status</dt>
                        <dd
                          className="min-w-0 break-words"
                          style={{ color: m.status === "runs" ? "var(--success)" : "var(--warning)" }}
                        >
                          {m.status}
                          {m.measured_at ? ` · ${m.measured_at.slice(0, 10)}` : ""}
                          {m.status !== "runs" && m.detail ? (
                            <div className="mt-0.5 break-words" style={{ color: "var(--text-secondary)" }}>
                              {m.detail}
                            </div>
                          ) : null}
                        </dd>
                        <dt style={{ color: "var(--text-tertiary)" }}>Licence</dt>
                        <dd className="min-w-0 break-words">
                          {m.licence ?? "not stated"} · {licenceText(m.commercial)}
                        </dd>
                      </dl>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </section>
        )}

        {unreadable.length > 0 && (
          <div
            role="alert"
            className="rounded border p-3 space-y-1"
            style={{ borderColor: "var(--warning)", color: "var(--warning)" }}
          >
            <p className="font-medium">Ensemble reports that could not be read:</p>
            <ul className="list-disc pl-5 break-words">
              {unreadable.map((name) => (
                <li key={name}>{name}</li>
              ))}
            </ul>
          </div>
        )}

        {runs !== null && runs.length === 0 && unreadable.length === 0 && !ensembleError && (
          <section aria-labelledby="ensemble-empty-heading">
            <h2 id="ensemble-empty-heading" className="text-sm font-semibold mb-1" style={{ color: "var(--text-primary)" }}>
              Depth ensemble
            </h2>
            <p role="status">No recorded ensemble runs found.</p>
          </section>
        )}

        {runs?.map((run) => {
          const runHeadingId = headingId("ensemble-run", run.run);
          const modelEntries = Object.entries(run.models ?? {}).sort((a, b) => a[1] - b[1]);
          const failedEntries = Object.entries(run.failed_branches ?? {});

          return (
            <section key={run.run} aria-labelledby={runHeadingId}>
              <h2 id={runHeadingId} className="text-sm font-semibold mb-1 break-words" style={{ color: "var(--text-primary)" }}>
                Depth ensemble · {run.run.replace(/_/g, " ")}
              </h2>
              <p className="break-words">
                {run.photos} photos, {run.status}. Reference: {run.reference}. Metric: {run.metric}.
              </p>
              <p
                className="my-2 break-words"
                style={{ color: run.fusion_beats_best_single ? "var(--success)" : "var(--warning)" }}
              >
                Fusion {percent(run.fused_weighted)} {run.fusion_beats_best_single ? "beats" : "does not beat"} picking
                the best model per photo on fit points ({percent(run.best_single_chosen_on_fit_points)}).
              </p>
              {modelEntries.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full sm:w-auto">
                    <caption className="sr-only">Per-model error for ensemble run {run.run}</caption>
                    <thead style={{ color: "var(--text-tertiary)" }}>
                      <tr>
                        <th scope="col" className={cell}>
                          Model
                        </th>
                        <th scope="col" className={`${cell} pr-0 sm:pr-4`}>
                          Error (lower is better)
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {modelEntries.map(([key, error_]) => (
                        <tr key={key} className="border-t" style={{ borderColor: "var(--border-subtle)" }}>
                          <td className={`${cell} break-all sm:break-normal`}>{key}</td>
                          <td className={`${cell} pr-0 sm:pr-4 tabular-nums whitespace-nowrap`}>{percent(error_)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p>No per-model errors recorded in this run.</p>
              )}
              {failedEntries.map(([key, reason]) => (
                <p key={key} role="alert" className="mt-1 break-words" style={{ color: "var(--warning)" }}>
                  {key} failed: {reason}
                </p>
              ))}
            </section>
          );
        })}

        {groups !== null && (
          <section aria-labelledby="registry-heading">
            <h2 id="registry-heading" className="text-sm font-semibold mb-1" style={{ color: "var(--text-primary)" }}>
              Technology registry
            </h2>
            <p className="mb-3">Listed means named only: nothing installed, adapted or licence-checked.</p>
            {groups.length === 0 ? (
              <p role="status">No registry groups reported by the backend.</p>
            ) : (
              groups.map((g) => (
                <details key={g.number} className="border-t py-1.5" style={{ borderColor: "var(--border-subtle)" }}>
                  <summary
                    className={`cursor-pointer break-words rounded-sm ${focusRing}`}
                    style={{ color: "var(--text-primary)" }}
                  >
                    {g.number}. {g.name} — {tally(g.engines)}
                  </summary>
                  <ul className="mt-2 columns-1 sm:columns-2 lg:columns-3">
                    {g.engines.map((e) => (
                      <li key={e.name} className="break-words">
                        {e.name} <span style={{ color: "var(--text-tertiary)" }}>({e.status.replace(/_/g, " ")})</span>
                      </li>
                    ))}
                  </ul>
                </details>
              ))
            )}
          </section>
        )}
      </div>
    </div>
  );
}
