
import type * as React from "react";
import { cn } from "@/lib/utils";

interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  dot?: boolean;
  size?: "sm" | "md";
  variant?: "default" | "success" | "warning" | "danger" | "outline";
}

export function Badge({
  variant = "default",
  size = "sm",
  dot = false,
  className,
  children,
  ...props
}: BadgeProps) {
  const variants: Record<string, string> = {
    danger: "border-destructive/40 bg-destructive/10 text-destructive",
    default: "border-border bg-muted/60 text-foreground",
    outline: "border-border bg-muted/60 text-muted-foreground",
    success: "border-success/40 bg-success/10 text-success",
    warning: "border-warning/40 bg-warning/10 text-warning",
  };

  const dotColors: Record<string, string> = {
    danger: "bg-destructive",
    default: "bg-primary",
    outline: "bg-muted-foreground",
    success: "bg-success",
    warning: "bg-warning",
  };

  return (
    <span
      data-slot="tron-badge"
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border",
        size === "sm" ? "px-2.5 py-0.5 text-[0.8125rem]" : "px-3 py-1 text-sm",
        variants[variant],
        className
      )}
      {...props}
    >
      {dot ? (
        <span className={cn("size-1.5 rounded-full", dotColors[variant])} />
      ) : null}
      {children}
    </span>
  );
}
