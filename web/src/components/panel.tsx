import type * as React from "react";
import { cn } from "@/lib/utils";

interface PanelProps extends React.HTMLAttributes<HTMLDivElement> {
  label?: string;
}

/** A card with an optional title. */
export function Panel({ label, children, className, ...props }: PanelProps) {
  return (
    <div className={cn("rounded-xl border bg-card p-5 sm:p-6", className)} {...props}>
      {label ? <h2 className="mb-5 font-semibold text-lg">{label}</h2> : null}
      {children}
    </div>
  );
}
