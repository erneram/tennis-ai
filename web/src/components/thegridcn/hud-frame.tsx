import type * as React from "react";
import { cn } from "@/lib/utils";

interface HUDFrameProps extends React.HTMLAttributes<HTMLDivElement> {
  label?: string;
}

/** A glass panel with a cyan light along its top edge and two corner brackets. */
export function HUDFrame({ label, children, className, ...props }: HUDFrameProps) {
  return (
    <div data-slot="tron-hud-frame" className={cn("glass relative", className)} {...props}>
      <span aria-hidden="true" className="light-line absolute inset-x-8 -top-px h-px" />
      <span
        aria-hidden="true"
        className="pointer-events-none absolute -top-px -left-px size-3 rounded-tl-xl border-primary/70 border-t border-l"
      />
      <span
        aria-hidden="true"
        className="pointer-events-none absolute -right-px -bottom-px size-3 rounded-br-xl border-primary/70 border-r border-b"
      />
      <div className="relative p-5 sm:p-6">
        {label ? (
          <h2 className="label-hud mb-5 flex items-center gap-2 text-ink">
            <span aria-hidden="true" className="light-line h-px w-4" />
            {label}
          </h2>
        ) : null}
        {children}
      </div>
    </div>
  );
}
