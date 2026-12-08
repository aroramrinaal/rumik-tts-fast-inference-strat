"use client";

import { WRITE_UP_URL } from "@/lib/config";
import { ModalShell } from "@/components/modal-shell";

type DemoModalProps = { onDismiss: () => void };

export function DemoModal({ onDismiss }: DemoModalProps) {
  return (
    <ModalShell title="About this demo" description="Pushing text-to-speech inference on an NVIDIA H100."
      closeLabel="Close introduction" onDismiss={onDismiss}>
      <div className="demo-modal-stack">
        <h3>Inference stack</h3>
        <p>INT8 weight-only decode, fused Triton kernels, Hopper programmatic dependent launch, and a GPU-controlled CUDA WHILE graph. A BF16 phase-aware audio head feeds the Mimi waveform decoder. Served one request at a time on Modal, behind a Next.js / Cloudflare Worker frontend.</p>
      </div>
      <div className="demo-modal-notes">
        <div>
          <h3>GPU startup</h3>
          <p>Generate speech directly, or warm up the GPU first. The first request can take a few minutes while the H100 loads the model. It scales down after 2 minutes idle.</p>
        </div>
        <div>
          <h3>Inference timing</h3>
          <p>Measures text to the completed CPU waveform. Model loading, warmup, WAV encoding, queueing, and network time are excluded.</p>
        </div>
      </div>
      <div className="demo-modal-actions">
        <a href={WRITE_UP_URL}>Read write-up</a>
        <button type="button" onClick={onDismiss}>Open demo</button>
      </div>
    </ModalShell>
  );
}
