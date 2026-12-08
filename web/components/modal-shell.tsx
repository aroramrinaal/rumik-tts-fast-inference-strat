"use client";

import { useEffect, useId, useRef } from "react";

type ModalShellProps = {
  title: string;
  description: string;
  closeLabel: string;
  onDismiss: () => void;
  children: React.ReactNode;
};

// Adapted from Before It Codes' analysis-modal and mobile-analysis-modal.
export function ModalShell({ title, description, closeLabel, onDismiss, children }: ModalShellProps) {
  const titleId = useId();
  const descriptionId = useId();
  const card = useRef<HTMLElement>(null);

  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    document.body.style.overflow = "hidden";
    card.current?.focus();
    return () => {
      document.body.style.overflow = previousOverflow;
      const target = previousFocus && previousFocus !== document.body && previousFocus.isConnected
        ? previousFocus : document.getElementById("speech-text");
      target?.focus({ preventScroll: true });
    };
  }, []);

  return (
    <div className="demo-modal-backdrop" onClick={(event) => {
      // Tapping the dimmed area outside the card dismisses it, as on a native sheet.
      if (event.target === event.currentTarget) onDismiss();
    }} onKeyDown={(event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onDismiss();
      }
      if (event.key !== "Tab") return;
      const buttons = card.current?.querySelectorAll<HTMLElement>("button:not(:disabled), a[href]");
      if (!buttons?.length) return;
      const first = buttons[0];
      const last = buttons[buttons.length - 1];
      if (event.shiftKey && (document.activeElement === first || document.activeElement === card.current)) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }}>
      <section ref={card} className="demo-modal-card" role="dialog" aria-modal="true"
        aria-labelledby={titleId} aria-describedby={descriptionId} tabIndex={-1}>
        <header className="demo-modal-header">
          <h2 id={titleId}>{title}</h2>
          <button type="button" className="demo-modal-close" aria-label={closeLabel} onClick={onDismiss}>×</button>
        </header>
        <p id={descriptionId} className="demo-modal-description">{description}</p>
        {children}
      </section>
    </div>
  );
}
