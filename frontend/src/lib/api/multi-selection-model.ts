/** Studio multi-selection (pure, no imports so `npm run test:contract` can run it). */

const NONE: string[] = [];

/** The ids selected together, or a stable empty array. Clearing or moving the primary entity elsewhere ends the set. */
export function activeMultiSelection(multi: string[], primary: string | null): string[] {
  return primary !== null && multi.length > 1 && multi.includes(primary) ? multi : NONE;
}

/** What survives a single select: a member of the set keeps it, anything else drops it. */
export function keepOnSelect(multi: string[], id: string | null): string[] {
  return id !== null && multi.includes(id) ? multi : NONE;
}
