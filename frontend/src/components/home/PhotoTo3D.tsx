"use client";

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { apiPostForm } from "@/lib/api/client";

interface Generated {
  glb_base64: string;
  record: { faces: number; seconds: number };
}

/** One photo of one object to a generated 3D model (TripoSR), with a preview and a download. */
export default function PhotoTo3D() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ url: string; glb: ArrayBuffer; name: string; faces: number; seconds: number } | null>(null);

  useEffect(() => () => { if (result) URL.revokeObjectURL(result.url); }, [result]);

  const generate = async (file: File) => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const res = await apiPostForm<Generated>("/api/engines/image-to-3d", { file }, { timeoutMs: 300_000 });
      const bytes = Uint8Array.from(atob(res.glb_base64), (c) => c.charCodeAt(0));
      setResult({
        url: URL.createObjectURL(new Blob([bytes], { type: "model/gltf-binary" })),
        glb: bytes.buffer,
        name: `${file.name.replace(/\.[^.]+$/, "")}.generated.glb`,
        faces: res.record.faces,
        seconds: res.record.seconds,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section aria-label="Photo to 3D model" className="min-w-0 rounded-xl border border-line bg-surface p-4 text-sm">
      <h2 className="font-semibold">Photo to 3D model</h2>
      <p className="mt-1 text-fg-muted">
        One photo of one object, centred. The back is guessed and the size is not real: do not measure from it.
      </p>
      <label className="mt-3 inline-flex cursor-pointer rounded border px-3 py-1 font-semibold focus-within:ring-2 has-[[aria-disabled=true]]:opacity-50">
        {busy ? "Generating…" : "Upload a photo"}
        <input
          type="file"
          accept="image/png,image/jpeg,image/webp"
          className="sr-only"
          aria-disabled={busy} // not `disabled`: that drops keyboard focus
          onClick={(e) => { if (busy) e.preventDefault(); }}
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = ""; // so the same photo can be chosen again
            if (file && !busy) void generate(file);
          }}
        />
      </label>
      <p role="status" className="mt-2">
        {busy ? "This takes about half a minute." : result ? `Done in ${result.seconds}s · ${result.faces.toLocaleString()} triangles` : ""}
      </p>
      {error && <p role="alert">{error}</p>}
      {result && (
        <>
          <Preview glb={result.glb} onError={setError} />
          <a href={result.url} download={result.name} className="mt-2 inline-block rounded border px-3 py-1">
            Download 3D model
          </a>
        </>
      )}
    </section>
  );
}

function Preview({ glb, onError }: { glb: ArrayBuffer; onError: (message: string) => void }) {
  const host = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      onError("This browser cannot show a 3D preview. The download still works.");
      return;
    }
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    // the colours are baked into the vertices: flat white light shows them as they are
    scene.add(new THREE.AmbientLight(0xffffff, 2.4));
    const sun = new THREE.DirectionalLight(0xffffff, 1.2);
    sun.position.set(1, 2, 3);
    scene.add(sun);
    const camera = new THREE.PerspectiveCamera(40, el.clientWidth / el.clientHeight, 0.01, 20);
    camera.position.set(0.7, 0.5, 2);
    const controls = new OrbitControls(camera, renderer.domElement);
    new GLTFLoader().parse(
      glb.slice(0),
      "",
      (gltf) => {
        const centre = new THREE.Box3().setFromObject(gltf.scene).getCenter(new THREE.Vector3());
        gltf.scene.position.sub(centre);
        scene.add(gltf.scene);
      },
      () => onError("The model could not be shown. The download still works."),
    );
    const turn = (e: KeyboardEvent) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      scene.rotation.y += e.key === "ArrowLeft" ? -0.2 : 0.2;
    };
    el.addEventListener("keydown", turn);
    renderer.setAnimationLoop(() => renderer.render(scene, camera));
    return () => {
      el.removeEventListener("keydown", turn);
      renderer.setAnimationLoop(null);
      controls.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [glb, onError]);

  return <div ref={host} role="img" tabIndex={0} aria-label="3D preview, drag or use the arrow keys to rotate" className="mt-3 h-72 w-full touch-none" />;
}
