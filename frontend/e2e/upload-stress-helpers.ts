import { execFileSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { MAX_FILES_PER_SESSION, MAX_UPLOAD_BYTES } from "../src/lib/capture/upload-queue-model.ts";
import { isSupportedMediaFile } from "../src/lib/reconstruct/upload-files.ts";

export const DEFAULT_MAX_TOTAL_STRESS_BYTES = 2 * 1024 * 1024 * 1024; // 2 GiB safety cap

export interface StressPlanOptions {
  count: number;
  maxFiles?: number;
  maxFileBytes?: number;
  maxTotalBytes?: number;
}

export interface StressFileEntry {
  path: string;
  name: string;
  size: number;
  sha256: string;
}

export interface StressPlanSummary {
  totalBytes: number;
  minBytes: number;
  maxBytes: number;
  avgBytes: number;
  expectedUniqueCount: number;
  duplicateCount: number;
  formats: Record<string, number>;
}

export function assertLocalBackend(urlStr: string): void {
  const parsed = new URL(urlStr);
  const host = parsed.hostname.toLowerCase();
  if (host !== "localhost" && host !== "127.0.0.1" && host !== "::1") {
    throw new Error(`Refusing upload stress run against non-local backend host: ${urlStr}`);
  }
}

export function percentile(values: ReadonlyArray<number>, p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.ceil((p / 100) * sorted.length) - 1;
  const idx = Math.max(0, Math.min(sorted.length - 1, rank));
  return Number(sorted[idx].toFixed(1));
}

export function validateStressPlan(
  files: ReadonlyArray<Pick<StressFileEntry, "name" | "size">>,
  opts: StressPlanOptions,
): { totalBytes: number; minBytes: number; maxBytes: number; avgBytes: number } {
  const maxFiles = Math.min(opts.maxFiles ?? MAX_FILES_PER_SESSION, MAX_FILES_PER_SESSION);
  const maxFileBytes = Math.min(opts.maxFileBytes ?? MAX_UPLOAD_BYTES, MAX_UPLOAD_BYTES);
  const maxTotalBytes = opts.maxTotalBytes ?? DEFAULT_MAX_TOTAL_STRESS_BYTES;

  if (!Number.isInteger(opts.count) || opts.count < 1 || opts.count > maxFiles) {
    throw new Error(`Unsafe upload count ${opts.count}: must be an integer between 1 and ${maxFiles}.`);
  }
  if (files.length === 0) {
    throw new Error("Refusing stress run: no files selected.");
  }
  if (files.length > maxFiles) {
    throw new Error(`Unsafe batch: ${files.length} files exceeds maxFiles=${maxFiles}.`);
  }

  let totalBytes = 0;
  let minBytes = Number.POSITIVE_INFINITY;
  let maxBytes = 0;

  for (const f of files) {
    if (!isSupportedMediaFile({ name: f.name, type: "" })) {
      throw new Error(`Refusing unsupported file in stress batch: ${f.name}`);
    }
    if (f.size <= 0) {
      throw new Error(`Refusing empty (0-byte) file in stress batch: ${f.name}`);
    }
    if (f.size > maxFileBytes) {
      throw new Error(`Refusing oversized file ${f.name} (${f.size} bytes > ${maxFileBytes} bytes).`);
    }
    totalBytes += f.size;
    if (f.size < minBytes) minBytes = f.size;
    if (f.size > maxBytes) maxBytes = f.size;
  }

  if (totalBytes > maxTotalBytes) {
    throw new Error(
      `Refusing unsafe total batch size ${totalBytes} bytes (exceeds limit ${maxTotalBytes} bytes).`,
    );
  }

  return {
    totalBytes,
    minBytes,
    maxBytes,
    avgBytes: Math.round(totalBytes / files.length),
  };
}

export function inspectFiles(filePaths: ReadonlyArray<string>): {
  entries: StressFileEntry[];
  expectedUniqueCount: number;
  duplicateCount: number;
  formats: Record<string, number>;
} {
  const entries: StressFileEntry[] = [];
  const seenHashes = new Set<string>();
  const formats: Record<string, number> = {};

  for (const p of filePaths) {
    const buf = fs.readFileSync(p);
    const sha256 = crypto.createHash("sha256").update(buf).digest("hex");
    seenHashes.add(sha256);
    const ext = path.extname(p).toLowerCase().replace(/^\./, "") || "unknown";
    formats[ext] = (formats[ext] ?? 0) + 1;
    entries.push({
      path: p,
      name: path.basename(p),
      size: buf.length,
      sha256,
    });
  }

  return {
    entries,
    expectedUniqueCount: seenHashes.size,
    duplicateCount: entries.length - seenHashes.size,
    formats,
  };
}

/**
 * Generates deterministic realistic camera-sized images (mixed .jpg/.png/.webp and mixed dimensions)
 * using Python Pillow into `outDir`. Clearly synthetic; never committed to Git.
 */
export function generateRealisticImageBatch(
  outDir: string,
  opts: { count: number; duplicates: number; width: number; height: number },
): { filePaths: string[]; dimensionsLabel: string } {
  const script = `
import json, os, sys
from PIL import Image, ImageDraw

out_dir = sys.argv[1]
count = int(sys.argv[2])
duplicates = int(sys.argv[3])
base_w = int(sys.argv[4])
base_h = int(sys.argv[5])

distinct_count = max(1, count - duplicates)
# Mixed realistic camera/capture dimensions around the configured base
dims = [
    (base_w, base_h),
    (max(640, (base_w * 2) // 3), max(480, (base_h * 2) // 3)),
    (min(3840, (base_w * 4) // 3), min(2160, (base_h * 4) // 3)),
]
formats = [("jpg", "JPEG", {"quality": 82}), ("png", "PNG", {"compress_level": 3}), ("webp", "WEBP", {"quality": 80})]

# Build 3 deterministic textured base images (pseudo-random noise + gradients) so file sizes are realistic (~80-450 KB)
bases = []
for w, h in dims:
    raw = bytearray(w * h * 3)
    # Fast deterministic LCG noise + gradient blocks so compression yields realistic camera byte sizes
    seed = (w * 31 + h * 17) & 0xFFFFFFFF
    for y in range(h):
        row_off = y * w * 3
        gy = (y * 255) // max(1, h - 1)
        for x in range(0, w, 4):
            seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
            r = ((seed >> 16) & 0x7F) + (gy >> 1)
            g = ((seed >> 8) & 0x7F) + ((x * 127) // max(1, w))
            b = (seed & 0x7F) + 64
            for k in range(min(4, w - x)):
                idx = row_off + (x + k) * 3
                raw[idx] = r & 0xFF
                raw[idx + 1] = g & 0xFF
                raw[idx + 2] = b & 0xFF
    bases.append(Image.frombytes("RGB", (w, h), bytes(raw)))

paths = []
first_bytes = None
first_ext = None

for i in range(distinct_count):
    d_idx = i % len(dims)
    f_idx = i % len(formats)
    ext, pil_fmt, save_kw = formats[f_idx]
    img = bases[d_idx].copy()
    draw = ImageDraw.Draw(img)
    # Stamp unique deterministic stripe so every distinct image has a unique SHA-256
    draw.rectangle([16, 16, 220, 64], fill=((i * 53) % 255, (i * 97) % 255, (i * 151) % 255))
    draw.text((24, 30), f"SYNTH_{i:04d}", fill=(255, 255, 255))
    out_path = os.path.join(out_dir, f"realistic_{i:04d}.{ext}")
    img.save(out_path, format=pil_fmt, **save_kw)
    paths.append(out_path)
    if i == 0:
        with open(out_path, "rb") as fh:
            first_bytes = fh.read()
        first_ext = ext

for j in range(duplicates):
    dup_path = os.path.join(out_dir, f"realistic_dup_{j:04d}.{first_ext}")
    with open(dup_path, "wb") as fh:
        fh.write(first_bytes)
    paths.append(dup_path)

print(json.dumps({"paths": paths, "dims": [f"{w}x{h}" for w, h in dims]}))
`;
  const stdout = execFileSync(
    "python",
    ["-c", script, outDir, String(opts.count), String(opts.duplicates), String(opts.width), String(opts.height)],
    { encoding: "utf8", maxBuffer: 10 * 1024 * 1024 },
  );
  const parsed = JSON.parse(stdout.trim()) as { paths: string[]; dims: string[] };
  return {
    filePaths: parsed.paths,
    dimensionsLabel: `mixed (${parsed.dims.join(", ")})`,
  };
}
