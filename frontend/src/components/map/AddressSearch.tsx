"use client";

import { useState, type FormEvent } from "react";
import { geocoderAddress, parsePlaces, searchUrl, type FoundPlace } from "@/lib/map/geocoder";

// The full literal name, so Next.js inlines it.
const address = () => geocoderAddress(process.env.NEXT_PUBLIC_GEOCODER_URL);

/** Hidden without a configured service. Nothing leaves the browser until Search is pressed. */
export default function AddressSearch({ onPick, className = "" }: { onPick: (place: FoundPlace) => void; className?: string }) {
  const service = address();
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [found, setFound] = useState<FoundPlace[] | null>(null);
  const [picked, setPicked] = useState<FoundPlace | null>(null);
  const [error, setError] = useState<string | null>(null);
  if (!service) return null;

  const pick = (place: FoundPlace) => {
    setPicked(place);
    setFound(null);
    onPick(place);
  };

  const search = async (e: FormEvent) => {
    e.preventDefault();
    if (!text.trim() || busy) return;
    setBusy(true);
    setError(null);
    setFound(null);
    setPicked(null);
    try {
      const res = await fetch(searchUrl(service, text.trim()), { referrerPolicy: "no-referrer", signal: AbortSignal.timeout(10_000) });
      if (!res.ok) throw new Error(`The address service answered ${res.status}.`);
      const places = parsePlaces(await res.json()).slice(0, 5);
      // One result is still only a suggestion, but there is nothing to choose between.
      if (places.length === 1) pick(places[0]!);
      else setFound(places);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className={`rounded-md border border-[var(--border)] bg-[var(--bg-elevated)] p-2 text-xs text-[var(--text-secondary)] ${className}`}>
      <form role="search" onSubmit={search} className="flex gap-1">
        <input
          aria-label="Address"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Find an address"
          className="h-8 min-w-0 flex-1 rounded border border-[var(--border)] bg-[var(--bg-surface)] px-2 text-[var(--text-primary)]"
        />
        <button type="submit" disabled={busy || !text.trim()} className="h-8 rounded border border-[var(--border)] px-2 cursor-pointer disabled:opacity-40">
          {busy ? "Searching…" : "Search"}
        </button>
      </form>
      <p className="mt-1 text-[11px] text-[var(--text-tertiary)]">Search sends the typed text to {new URL(service).host}.</p>
      {error && <p role="alert" className="mt-1 text-[var(--error)]">{error}</p>}
      {found && found.length === 0 && <p role="status" className="mt-1">No address found.</p>}
      {found && found.length > 0 && (
        <ul aria-label="Addresses found" className="mt-1 max-h-40 overflow-y-auto">
          {found.map((p, i) => (
            <li key={i}>
              <button type="button" onClick={() => pick(p)} className="w-full rounded px-1 py-1 text-left hover:bg-[var(--bg-hover)] cursor-pointer">{p.label}</button>
            </li>
          ))}
        </ul>
      )}
      {picked && (
        <p role="status" className="mt-1">
          Suggestion, not saved: {picked.label} ({picked.lat}, {picked.lon}). Source: geocoder, accuracy not known.
        </p>
      )}
    </div>
  );
}
