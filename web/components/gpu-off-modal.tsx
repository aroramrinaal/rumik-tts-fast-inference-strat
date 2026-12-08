"use client";

import { GPU_OFF_MESSAGE, WRITE_UP_URL } from "@/lib/config";
import { ModalShell } from "@/components/modal-shell";

type GpuOffModalProps = { onDismiss: () => void };

export function GpuOffModal({ onDismiss }: GpuOffModalProps) {
  return (
    <ModalShell title="GPU switched off" description={GPU_OFF_MESSAGE}
      closeLabel="Close GPU notice" onDismiss={onDismiss}>
      <div className="demo-modal-stack">
        <h3>What happened</h3>
        <p>The H100 behind this demo has been retired and the credits are spent, so no speech is generated here anymore. The write-up still covers the full inference stack, with measured timings and audio results.</p>
      </div>
      <div className="demo-modal-actions">
        <a href={WRITE_UP_URL}>Read write-up</a>
        <button type="button" onClick={onDismiss}>Close</button>
      </div>
    </ModalShell>
  );
}
