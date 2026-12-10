import { useState } from "react"
import type { Moment } from "@/api"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { cn } from "@/lib/utils"

// The key moments of the serve, with the skeleton drawn and the part each one is about in orange.
// A moment that shows a point to improve is marked with a word and a border, never color alone.
export function MomentTiles({ moments }: { moments: Moment[] }) {
  const [open, setOpen] = useState<Moment | null>(null)

  return (
    <>
      <ol className="grid grid-cols-2 gap-x-3 gap-y-5 @xl:grid-cols-3 @3xl:grid-cols-5">
        {moments.map((m, i) => (
          <li key={m.id} className="animate-enter" style={{ animationDelay: `${i * 40}ms` }}>
            <button
              type="button"
              onClick={() => setOpen(m)}
              className="press group flex w-full flex-col gap-2 rounded-lg text-left"
              aria-label={`${m.label}${m.evidence ? ", aquí se ve un punto a mejorar" : ""}. Ver en grande`}
            >
              <span
                className={cn(
                  "relative block aspect-square w-full overflow-hidden rounded-lg border bg-muted transition-[border-color,box-shadow] duration-200",
                  m.evidence
                    ? "border-destructive shadow-[0_0_12px_color-mix(in_oklch,var(--destructive)_45%,transparent)]"
                    : "border-border group-hover:border-ink/60",
                )}
              >
                <img
                  src={m.image_url}
                  alt=""
                  loading="lazy"
                  className="size-full object-contain transition-transform duration-200 ease-out group-hover:scale-[1.03]"
                />
                {m.evidence ? (
                  <span className="absolute top-1.5 left-1.5 rounded-full bg-destructive px-2 py-0.5 font-mono text-background text-xs">
                    ★ Aquí
                  </span>
                ) : null}
              </span>
              <span className="text-muted-foreground text-sm leading-tight group-hover:text-foreground">{m.label}</span>
            </button>
          </li>
        ))}
      </ol>

      <Dialog open={!!open} onOpenChange={(o) => !o && setOpen(null)}>
        <DialogContent className="max-h-[92dvh] grid-rows-[auto_minmax(0,1fr)] sm:max-w-2xl">
          {open ? (
            <>
              <DialogHeader className="pr-10 text-left">
                <DialogTitle className="text-2xl">{open.label}</DialogTitle>
                <DialogDescription className="text-base">
                  {open.evidence ? "★ Aquí se ve un punto a mejorar. " : ""}
                  {open.note}
                </DialogDescription>
              </DialogHeader>
              <img
                src={open.image_url}
                alt={`Cuadro de ${open.label} con el esqueleto dibujado`}
                className={cn(
                  "mx-auto max-h-[75dvh] min-h-0 w-auto max-w-full rounded-lg border bg-muted object-contain",
                  open.evidence ? "border-destructive" : "border-border",
                )}
              />
            </>
          ) : null}
        </DialogContent>
      </Dialog>
    </>
  )
}
