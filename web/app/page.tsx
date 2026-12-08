"use client";

import { useEffect, useRef, useState } from "react";
import { MAX_TEXT_LENGTH } from "@/lib/speech";
import { GPU_OFF_MESSAGE, GPU_UNAVAILABLE_MESSAGE, WRITE_UP_URL } from "@/lib/config";

import { DemoModal } from "@/components/demo-modal";
import { GpuOffModal } from "@/components/gpu-off-modal";

function RefLink({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noreferrer">
      {children}
    </a>
  );
}

const SAMPLE_TEXT = "Hi, I am Rumik, a text-to-speech model built for India. I turn your words into speech across Indian languages and English.";

type Kind = "warmup" | "synthesize";

// The GPU backend is shut down. The buttons play this staged progress, purely
// client-side with no requests, then reveal that the GPU is off.
const FAKE_PROGRESS: Record<Kind, string[]> = {
  synthesize: ["Sending your text to the H100…", "Allocating an H100…", "Loading Rumik OSS 1 onto the GPU…"],
  warmup: ["Starting the H100…", "Allocating an H100…", "Preparing the voice…"],
};
const STEP_MS = 1100;

export default function Home() {
  const [introOpen, setIntroOpen] = useState(false);
  const [text, setText] = useState(SAMPLE_TEXT);
  const [gpuOffOpen, setGpuOffOpen] = useState(false);
  const [working, setWorking] = useState<Kind | null>(null);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const timers = useRef<number[]>([]);
  const busy = working !== null;
  const textLength = Array.from(text.trim()).length;
  const tooLong = textLength > MAX_TEXT_LENGTH;

  useEffect(() => () => timers.current.forEach(clearTimeout), []);

  function run(kind: Kind) {
    if (busy) return;
    setWorking(kind);
    setError("");
    const steps = [...FAKE_PROGRESS[kind], GPU_OFF_MESSAGE];
    timers.current = steps.map((message, index) => window.setTimeout(() => setStatus(message), index * STEP_MS));
    timers.current.push(window.setTimeout(() => {
      timers.current = [];
      setWorking(null);
      setStatus("");
      setError(GPU_UNAVAILABLE_MESSAGE);
      setGpuOffOpen(true);
    }, steps.length * STEP_MS));
  }

  return (
    <>
    <main className="page" inert={introOpen || gpuOffOpen}>
      <header className="intro">
        <a className="write-up-link" href={WRITE_UP_URL}><span aria-hidden="true">←</span> Read the write-up</a>
        <h1>Fast text<br className="mobile-break" /> to <span>speech.</span></h1>
        <p className="tagline">Rumik OSS 1 text-to-speech inference on an NVIDIA H100.</p>
        <p className="stack-summary">INT8 weight-only decode, fused Triton kernels, and GPU-controlled CUDA graphs.</p>
        <p className="stack-summary">The first request can take a few minutes while the GPU starts.</p>
        <button type="button" className="demo-info" onClick={() => setIntroOpen(true)}>About this demo</button>
      </header>

      <section className="demo" aria-label="Text to speech">
        <form onSubmit={(event) => { event.preventDefault(); run("synthesize"); }} aria-busy={busy}>
          <div className="input-heading">
            <label htmlFor="speech-text">Text to speak</label>
            <span id="text-count" className={tooLong ? "count is-invalid" : "count"}>{textLength} / {MAX_TEXT_LENGTH}</span>
          </div>
          <textarea id="speech-text" value={text} onChange={(event) => setText(event.target.value)}
            rows={6} required readOnly={busy} aria-describedby="text-count"
            aria-invalid={tooLong} spellCheck placeholder={SAMPLE_TEXT} />
          <div className="actions">
            <button type="submit" className="primary" disabled={busy || !textLength || tooLong}>
              {working === "synthesize" ? "Generating speech…" : "Generate speech"}
              <svg className="primary-arrow" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
                <path d="M7 17 17 7M7 7h10v10" />
              </svg>
            </button>
            <button type="button" className="secondary" disabled={busy} onClick={() => run("warmup")}>
              {working === "warmup" ? "Warming up…" : "Warm up GPU"}
            </button>
          </div>
        </form>
        <div className={`request-status${busy ? " is-working" : ""}`} hidden={!status && !error}>
          {busy && <div className="activity" aria-hidden="true"><span /></div>}
          <p role="status" aria-live="polite">{status}</p>
          {error && <p className="error" role="alert">{error}</p>}
        </div>
      </section>

      <section className="references" aria-labelledby="references-title">
        <h2 id="references-title">References</h2>
        <ul>
          <li>
            Original model: <RefLink href="https://huggingface.co/rumik-ai/rumik-oss-1">rumik-ai/rumik-oss-1</RefLink> on Hugging Face.
          </li>
          <li>
            Rumik research: <RefLink href="https://rumik.ai/research/rumik-oss">Introducing Rumik OSS 1</RefLink>.
          </li>
          <li>
            Base language model: <RefLink href="https://huggingface.co/CohereLabs/tiny-aya-fire">CohereLabs/tiny-aya-fire</RefLink>.
          </li>
          <li>
            Audio codec: <RefLink href="https://huggingface.co/kyutai/mimi">kyutai/mimi</RefLink>.
          </li>
        </ul>
      </section>
      <footer><a href="https://x.com/arora_mrinaal" target="_blank" rel="noopener noreferrer">by <span>@arora_mrinaal</span></a></footer>
    </main>
    {introOpen && <DemoModal onDismiss={() => setIntroOpen(false)} />}
    {gpuOffOpen && <GpuOffModal onDismiss={() => setGpuOffOpen(false)} />}
    </>
  );
}
