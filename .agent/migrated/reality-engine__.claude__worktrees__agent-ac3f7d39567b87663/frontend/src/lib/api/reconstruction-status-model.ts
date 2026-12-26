import type { ModelState, VersionStatus, WorldStatus } from "./reconstructions";

export interface ActiveModelDisplay {
  label: string;
  detail: string;
  modelState: ModelState | null;
  imagesUsed: number;
  imagesRegistered: number | null;
  stripPlacement: string;
  detailPlacement: string;
}

const MODEL_COPY: Record<ModelState, { label: string; detail: string }> = {
  ROUGH: { label: "Rough", detail: "A first estimate. Add more views to improve it." },
  PARTIAL: { label: "Partial", detail: "Real geometry from several views, but not everything is covered." },
  REFINED: {
    label: "Refined",
    detail: "Built from many views with structure recovered. Still a reconstruction, not a survey.",
  },
};

/**
 * Computes the honest status-bar summary for either the current model or an
 * inspected earlier version. Never reports "0/0 photos placed" or claims
 * placement when `registered_ids` was not recorded.
 */
export function describeActiveModel(
  status: Pick<WorldStatus, "has_model" | "model">,
  inspecting: Pick<VersionStatus, "is_current" | "model_state" | "images_used" | "registered_ids" | "evidence_ids"> | null,
): ActiveModelDisplay | null {
  const viewingOld = Boolean(inspecting && !inspecting.is_current);
  const model = status.model;

  if (!model && !(viewingOld && inspecting)) {
    return null;
  }

  const modelState: ModelState | null = viewingOld && inspecting
    ? inspecting.model_state
    : model?.model_state ?? null;
  const imagesUsed = viewingOld && inspecting
    ? inspecting.images_used
    : model?.images_used ?? 0;
  const imagesRegistered: number | null = viewingOld && inspecting
    ? (Array.isArray(inspecting.registered_ids) ? inspecting.registered_ids.length : null)
    : (model ? model.images_registered : null);

  const hasModel = viewingOld && inspecting
    ? Boolean(inspecting.model_state || inspecting.images_used > 0 || inspecting.evidence_ids?.length)
    : status.has_model;

  const copy = modelState
    ? MODEL_COPY[modelState]
    : hasModel
      ? { label: "Unrecorded model state", detail: "This version did not record a reconstruction quality state." }
      : { label: "No model yet", detail: "" };

  let stripPlacement: string;
  let detailPlacement: string;
  if (imagesUsed === 0) {
    stripPlacement = "0 photos used";
    detailPlacement = "0 photos used in this version";
  } else if (imagesRegistered === null) {
    const noun = imagesUsed === 1 ? "photo" : "photos";
    stripPlacement = `${imagesUsed} ${noun} used (placement unrecorded)`;
    detailPlacement = `${imagesUsed} ${noun} used; placement count was not recorded for this version`;
  } else {
    stripPlacement = `${imagesRegistered}/${imagesUsed} photos placed`;
    detailPlacement = `${imagesRegistered} of ${imagesUsed} photos placed in the model`;
  }

  return {
    label: copy.label,
    detail: copy.detail,
    modelState,
    imagesUsed,
    imagesRegistered,
    stripPlacement,
    detailPlacement,
  };
}
