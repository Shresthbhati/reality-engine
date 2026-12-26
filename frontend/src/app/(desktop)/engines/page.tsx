"use client";

import { useEffect, useState } from "react";
import PageHeader from "@/components/ui/PageHeader";
import { apiGet } from "@/lib/api/client";

interface Model { key: string; name: string; task: string; licence: string | null; commercial: boolean | null; status: string; detail?: string; measured_at?: string }
interface Group { number: number; name: string; engines: { name: string; status: string }[] }
interface Run {
  run: string; reference: string; metric: string; status: string; photos: number;
  models: Record<string, number>; best_single_chosen_on_fit_points: number; fused_weighted: number;
  fusion_beats_best_single: boolean; failed_branches: Record<string, string>;
}

const tally = (engines: Group["engines"]) =>
  Object.entries(engines.reduce<Record<string, number>>((n, e) => ({ ...n, [e.status]: (n[e.status] ?? 0) + 1 }), {}))
    .map(([status, count]) => `${count} ${status.replace(/_/g, " ")}`)
    .join(", ");
const percent = (value: number) => `${(value * 100).toFixed(2)}%`;
const licenceText = (licensed: boolean | null) => (licensed === true ? "commercial use allowed" : licensed === false ? "non-commercial" : "licence unclear");

export default function EnginesPage() {
  const [models, setModels] = useState<Model[] | null>(null);
  const [groups, setGroups] = useState<Group[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [unreadable, setUnreadable] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([
      apiGet<{ hub_models: Model[]; registry: Group[] }>("/api/engines/catalogue"),
      apiGet<{ runs: Run[]; unreadable: string[] }>("/api/engines/ensemble"),
    ])
      .then(([catalogue, ensemble]) => {
        setModels(catalogue.hub_models);
        setGroups(catalogue.registry);
        setRuns(ensemble.runs);
        setUnreadable(ensemble.unreadable);
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  const cell = "py-1.5 pr-4 text-left align-top";
  return (
    <div className="flex flex-col h-full overflow-hidden">
      <PageHeader title="Engines" />
      <div className="flex-1 overflow-auto px-6 py-5 space-y-8 text-xs" style={{ color: "var(--text-secondary)" }}>
        {error && <p role="alert" style={{ color: "var(--warning)" }}>Engine data could not be loaded: {error}</p>}
        {!error && models === null && <p role="status">Loading engines…</p>}

        {models && (
          <section aria-labelledby="models-heading">
            <h2 id="models-heading" className="text-sm font-semibold mb-1" style={{ color: "var(--text-primary)" }}>Local models</h2>
            <p className="mb-3">“runs” means it passed a recorded smoke test on the date shown; it is not re-checked now and is not a measure of accuracy. Models without cleared commercial licences run only in developer mode.</p>
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead style={{ color: "var(--text-tertiary)" }}>
                  <tr>{["Model", "Task", "Status", "Licence"].map((h) => <th key={h} scope="col" className={cell}>{h}</th>)}</tr>
                </thead>
                <tbody>
                  {models.map((m) => (
                    <tr key={m.key} className="border-t" style={{ borderColor: "var(--border-subtle)" }}>
                      <td className={cell} style={{ color: "var(--text-primary)" }}>
                        {m.name} <span style={{ color: "var(--text-tertiary)" }}>{m.key}</span>
                      </td>
                      <td className={cell}>{m.task.replace(/_/g, " ")}</td>
                      <td className={cell} style={{ color: m.status === "runs" ? "var(--success)" : "var(--warning)" }}>
                        {m.status}{m.measured_at ? ` · ${m.measured_at.slice(0, 10)}` : ""}
                      </td>
                      <td className={cell}>{m.licence ?? "not stated"} · {licenceText(m.commercial)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {unreadable.length > 0 && <p role="alert" style={{ color: "var(--warning)" }}>Ensemble reports that could not be read: {unreadable.join(", ")}</p>}

        {runs.map((run) => (
          <section key={run.run} aria-label={`Ensemble run ${run.run}`}>
            <h2 className="text-sm font-semibold mb-1" style={{ color: "var(--text-primary)" }}>Depth ensemble · {run.run.replace(/_/g, " ")}</h2>
            <p>{run.photos} photos, {run.status}. Reference: {run.reference}. Metric: {run.metric}.</p>
            <p className="my-2" style={{ color: run.fusion_beats_best_single ? "var(--success)" : "var(--warning)" }}>
              Fusion {percent(run.fused_weighted)} {run.fusion_beats_best_single ? "beats" : "does not beat"} picking the best model per photo on fit points ({percent(run.best_single_chosen_on_fit_points)}).
            </p>
            <table>
              <thead style={{ color: "var(--text-tertiary)" }}>
                <tr><th scope="col" className={cell}>Model</th><th scope="col" className={cell}>Error (lower is better)</th></tr>
              </thead>
              <tbody>
                {Object.entries(run.models).sort((a, b) => a[1] - b[1]).map(([key, error_]) => (
                  <tr key={key} className="border-t" style={{ borderColor: "var(--border-subtle)" }}>
                    <td className={cell}>{key}</td><td className={cell}>{percent(error_)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {Object.entries(run.failed_branches).map(([key, reason]) => <p key={key} style={{ color: "var(--warning)" }}>{key} failed: {reason}</p>)}
          </section>
        ))}

        {groups.length > 0 && (
          <section aria-labelledby="registry-heading">
            <h2 id="registry-heading" className="text-sm font-semibold mb-1" style={{ color: "var(--text-primary)" }}>Technology registry</h2>
            <p className="mb-3">Listed means named only: nothing installed, adapted or licence-checked.</p>
            {groups.map((g) => (
              <details key={g.number} className="border-t py-1.5" style={{ borderColor: "var(--border-subtle)" }}>
                <summary className="cursor-pointer" style={{ color: "var(--text-primary)" }}>
                  {g.number}. {g.name} — {tally(g.engines)}
                </summary>
                <ul className="mt-2 columns-1 sm:columns-2 lg:columns-3">
                  {g.engines.map((e) => <li key={e.name}>{e.name} <span style={{ color: "var(--text-tertiary)" }}>({e.status.replace(/_/g, " ")})</span></li>)}
                </ul>
              </details>
            ))}
          </section>
        )}
      </div>
    </div>
  );
}
