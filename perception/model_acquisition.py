"""Reproducible acquisition of ``torch.hub`` models: cache first, pinned refs, bounded retries, honest errors.

Why this exists: on a cold cache ``torch.hub.load("intel-isl/MiDaS", ...)`` resolves the repository through
``api.github.com`` (``_validate_not_a_forked_repo``). Unauthenticated API calls are rate limited, so the
real-image workflow failed with ``HTTP 403`` while MiDaS was being pre-downloaded -- and the same 403 can hit
any first run. This module makes acquisition deterministic and diagnosable:

* **Cache first, no network.** An already-extracted hub repository is loaded with ``source="local"``: torch does
  not resolve a ref, does not call the GitHub API, and does not download anything.
* **Pinned ref.** ``MIDAS_HUB_REF`` pins the MiDaS repository to one immutable commit. A ref that is a full
  40-hex commit is passed to torch as ``repo:ref``; the branch probe is skipped and, because the ref is
  immutable, the fork validation (the API call) can be skipped with ``skip_validation`` -- the archive comes
  from the canonical ``github.com/<owner>/<repo>`` URL for that exact commit.
* **Legacy cache reuse, recorded.** A cache extracted from an unpinned ref (``intel-isl_MiDaS_master``) is
  reused rather than forcing a re-download, and the acquisition record says the cached snapshot's commit was
  not verified. Never silent.
* **Bounded retries.** Transient failures (connection errors, timeouts, 5xx) are retried a bounded number of
  times with exponential backoff. A rate-limit 403 is NOT retried (it cannot heal in seconds): it raises with
  the remediation instead.
* **Checksum verification when declared.** ``verify_declared_checkpoint`` checks a cached checkpoint against
  the sha256 declared in :mod:`perception.model_registry`. A mismatch is a hard error -- the weights are never
  swapped silently. (torch's own ``check_hash=True`` only verifies URLs whose filename embeds a hash; the MiDaS
  DPT checkpoints do not, so for them no hash is declared and the record says "unverified" honestly.)
* **No substitution.** Every failure raises :class:`ModelAcquisitionError` naming the repo, ref, cache dir and
  the attempts made. This module never falls back to a different model or different weights.
"""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "MIDAS_HUB_REPO",
    "MIDAS_HUB_REF",
    "ModelAcquisitionError",
    "HubAcquisition",
    "resolve_cached_hub_repo",
    "acquire_hub_model",
    "verify_declared_checkpoint",
    "resolve_urls",
    "unresolved",
    "main",
]

MIDAS_HUB_REPO = "intel-isl/MiDaS"
#: The MiDaS commit this project pins (master HEAD 2024-08-23; MiDaS is unchanged since). A full commit, not a
#: branch: torch skips its branch probe, and the archive URL is immutable.
MIDAS_HUB_REF = "454597711a62eabcbf7d1e89f3fb9f569051ac9b"

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
#: HTTP statuses that are worth retrying: server-side trouble / throttling that may pass later.
_RETRYABLE_HTTP = frozenset({429, 500, 502, 503, 504})


class ModelHubError(RuntimeError):
    """Base class for hub acquisition failures."""


class ModelAcquisitionError(ModelHubError):
    """A hub model could not be acquired. Carries every attempt; never means "use other weights"."""


@dataclass(frozen=True)
class HubAcquisition:
    """How a hub repository was obtained: the local directory, and where it came from."""

    repo: str
    ref: str | None
    repo_dir: Path | None
    source: str  # "cache:<dirname>" | "cache-legacy:<dirname>" | "downloaded:<ref>" | "default-ref"
    note: str = ""
    attempts: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {"repo": self.repo, "ref": self.ref, "repo_dir": str(self.repo_dir) if self.repo_dir else None,
                "source": self.source, "note": self.note, "attempts": list(self.attempts)}


def _import_hub() -> Any:
    import torch

    return torch.hub


def _repo_dir_names(repo: str, ref: str | None) -> list[tuple[str, str]]:
    """Candidate cache directory names, best first, with a source tag each."""
    owner, name = repo.split("/")
    out: list[tuple[str, str]] = []
    if ref:
        out.append((f"{owner}_{name}_{ref}", "cache"))
    # A cache extracted from an unpinned branch load (what torch.hub wrote before the pin).
    for ref_name in ("main", "master"):
        d = f"{owner}_{name}_{ref_name}"
        if all(d != existing for existing, _ in out):
            out.append((d, "cache-legacy"))
    return out


def resolve_cached_hub_repo(repo: str, ref: str | None = None, *, hub: Any = None) -> HubAcquisition | None:
    """Return the cached repository for ``repo`` (exact ref first, then a legacy unpinned cache), or None.

    Pure filesystem lookup: no network, no torch import unless ``hub`` is omitted (only ``hub.get_dir`` is used).
    """
    hub = hub or _import_hub()
    hub_dir = Path(hub.get_dir())
    for dirname, tag in _repo_dir_names(repo, ref):
        candidate = hub_dir / dirname
        if (candidate / "hubconf.py").is_file():
            note = ("" if tag == "cache" else
                    f"reused cached snapshot {dirname!r}; its commit was not verified against the pinned ref")
            return HubAcquisition(repo=repo, ref=ref, repo_dir=candidate, source=f"{tag}:{dirname}", note=note)
    return None


def _is_commit(ref: str | None) -> bool:
    return bool(ref and _COMMIT_RE.match(ref))


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _RETRYABLE_HTTP
    return isinstance(exc, (urllib.error.URLError, ConnectionError, TimeoutError))


def _is_rate_limit(exc: BaseException) -> bool:
    return isinstance(exc, urllib.error.HTTPError) and exc.code == 403


def acquire_hub_model(
    repo: str,
    model: str,
    *,
    ref: str | None = None,
    retries: int = 2,
    backoff_s: float = 1.0,
    hub: Any = None,
    sleep: Callable[[float], None] = time.sleep,
    **kwargs: Any,
) -> tuple[Any, HubAcquisition]:
    """``torch.hub.load(repo, model, ...)`` with a cache-first fast path and bounded retries.

    Returns ``(loaded_model, acquisition_record)``. Raises :class:`ModelAcquisitionError` -- never returns a
    different model -- when every attempt failed.
    """
    hub = hub or _import_hub()
    cached = resolve_cached_hub_repo(repo, ref, hub=hub)
    if cached is not None and cached.repo_dir is not None:
        return hub.load(str(cached.repo_dir), model, source="local", **kwargs), cached

    target = f"{repo}:{ref}" if ref else repo
    load_kwargs = dict(kwargs)
    load_kwargs.setdefault("trust_repo", True)
    # An immutable commit ref makes the fork validation (the unauthenticated GitHub API call that
    # rate-limits) useless: the exact commit is already named, and the archive is fetched from the
    # canonical repository URL. A branch/tag ref keeps the validation.
    load_kwargs.setdefault("skip_validation", _is_commit(ref))
    attempts: list[str] = []
    for attempt in range(retries + 1):
        try:
            loaded = hub.load(target, model, **load_kwargs)
            after = resolve_cached_hub_repo(repo, ref, hub=hub)
            return loaded, HubAcquisition(
                repo=repo, ref=ref, repo_dir=after.repo_dir if after else None,
                source=f"downloaded:{ref}" if ref else "default-ref", attempts=tuple(attempts))
        except Exception as exc:  # noqa: BLE001 -- classified below, then either retried or raised
            attempts.append(f"attempt {attempt + 1}/{retries + 1}: {type(exc).__name__}: {exc}")
            if _is_rate_limit(exc):
                raise ModelAcquisitionError(
                    f"cannot acquire {repo!r} ({model}): GitHub API rate limit (HTTP 403) while resolving the "
                    f"repository.\n  attempts: {'; '.join(attempts)}\n"
                    f"  cache dir: {hub.get_dir()}\n"
                    "  remediation: set GITHUB_TOKEN (torch.hub sends it to the API), pre-populate the cache "
                    f"under {hub.get_dir()}, or retry later."
                ) from exc
            if not _is_transient(exc) or attempt >= retries:
                raise ModelAcquisitionError(
                    f"cannot acquire {repo!r} ({model}): {type(exc).__name__}: {exc}\n"
                    f"  attempts: {'; '.join(attempts)}\n  cache dir: {hub.get_dir()}\n"
                    "  No fallback weights are used."
                ) from exc
            sleep(backoff_s * (2 ** attempt))
    raise ModelAcquisitionError(  # pragma: no cover -- the loop always returns or raises
        f"cannot acquire {repo!r} ({model}); attempts: {'; '.join(attempts)}")


def verify_declared_checkpoint(name: str) -> dict:
    """Check a registry model's cached checkpoint against its declared sha256.

    Returns a small record: ``{"model", "checkpoint", "declared_sha256", "status"}`` where status is
    ``verified`` | ``unverified_no_declared_hash`` | ``missing``. Raises
    :class:`~perception.model_registry.CheckpointMismatch` when bytes do not match the declared hash.
    """
    from perception import model_registry

    spec = model_registry.get(name)
    if spec is None:
        raise ModelAcquisitionError(f"model {name!r} is not in the model registry")
    ckpt = spec.checkpoint
    if ckpt is None or not Path(ckpt).is_file():
        return {"model": name, "checkpoint": str(ckpt) if ckpt else None,
                "declared_sha256": spec.sha256, "status": "missing"}
    if not spec.sha256:
        return {"model": name, "checkpoint": str(ckpt), "declared_sha256": None,
                "status": "unverified_no_declared_hash"}
    model_registry.require_verified(Path(ckpt))
    return {"model": name, "checkpoint": str(ckpt), "declared_sha256": spec.sha256, "status": "verified"}


def resolve_urls(spec: Any) -> list[str] | None:
    """URLs that must all answer for ``spec``'s declared source to still resolve. ``[]`` for in-repo code; ``None``
    for a source kind this check does not know (reported as a failure, never silently skipped)."""
    kind, _, ident = spec.source.partition(":")
    filename = spec.checkpoint.name if spec.checkpoint else ""
    if kind == "internal":
        return []
    if kind == "url":
        return [ident]
    if kind == "huggingface":
        repo, _, revision = ident.partition("@")
        return [f"https://huggingface.co/api/models/{repo}" + (f"/revision/{revision}" if revision else "")]
    if kind == "torch.hub":  # torch.hub.load needs a hubconf.py, not just a repository
        ref = MIDAS_HUB_REF if ident == MIDAS_HUB_REPO else "HEAD"
        return [f"https://raw.githubusercontent.com/{ident}/{ref}/hubconf.py"]
    if kind == "github":
        return [f"https://github.com/{ident}"]
    if kind == "torchvision":
        return [f"https://download.pytorch.org/models/{filename}"]
    if spec.source == "manual:meta/segment-anything":
        return [f"https://dl.fbaipublicfiles.com/segment_anything/{filename}"]
    return None


def _http_status(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "checkpoint-check"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def unresolved(fetch: Callable[[str], int] = _http_status) -> dict[str, str]:
    """``{registry name: why}`` for every registered checkpoint that no longer resolves."""
    from perception import model_registry

    failed: dict[str, str] = {}
    for name, spec in model_registry.all_specs().items():
        urls = resolve_urls(spec)
        if urls is None:
            failed[name] = f"no way to check source {spec.source!r}"
            continue
        for url in urls:
            try:
                status = fetch(url)
            except OSError as exc:
                failed[name] = f"{url}: {exc}"
                break
            if status != 200:
                failed[name] = f"{url}: HTTP {status}"
                break
    return failed


def main(argv: list[str] | None = None) -> int:
    """``python -m perception.model_acquisition midas [--model DPT_Hybrid]`` -- pre-download into the hub cache."""
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", choices=["midas", "check"], help="pre-download midas, or check every registered id resolves")
    ap.add_argument("--model", default="DPT_Hybrid", help="torch.hub model entry (MiDaS model type)")
    args = ap.parse_args(argv)
    if args.target == "check":
        failed = unresolved()
        for name, why in failed.items():
            print(f"UNRESOLVED {name}: {why}")
        print(f"{len(failed)} registered checkpoint(s) unresolved")
        return 1 if failed else 0
    repo, ref = MIDAS_HUB_REPO, MIDAS_HUB_REF
    _, acq = acquire_hub_model(repo, args.model, ref=ref, pretrained=True)
    print(acq.to_dict())
    print(verify_declared_checkpoint("midas_dpt_hybrid"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
