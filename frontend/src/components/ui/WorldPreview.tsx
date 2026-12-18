"use client";

import { useEffect, useRef, useState } from "react";
import { Globe } from "lucide-react";
import { resolveApiUrl } from "@/lib/api/client";

/** A real evidence photo when available, with a stable visual fallback otherwise. */
export default function WorldPreview({
  src,
  alt = "",
  className = "",
}: {
  src?: string | null;
  alt?: string;
  className?: string;
}) {
  const resolvedSrc = resolveApiUrl(src);
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const showImage = Boolean(resolvedSrc && failedSrc !== resolvedSrc);

  useEffect(() => {
    const img = imgRef.current;
    if (resolvedSrc && img && img.complete && img.naturalWidth === 0) {
      setFailedSrc(resolvedSrc);
    }
  }, [resolvedSrc]);

  return (
    <div className={`relative w-full overflow-hidden bg-base ${className}`}>
      {showImage ? (
        <img
          ref={imgRef}
          src={resolvedSrc!}
          alt={alt}
          loading="eager"
          decoding="async"
          className="block h-full w-full object-cover"
          onError={() => setFailedSrc(resolvedSrc!)}
        />
      ) : (
        <div
          className="flex h-full w-full items-center justify-center text-fg-subtle"
          aria-hidden={alt ? undefined : "true"}
          role={alt ? "img" : undefined}
          aria-label={alt || undefined}
        >
          <Globe className="h-6 w-6" aria-hidden="true" />
        </div>
      )}
    </div>
  );
}
