import { useState } from "react"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"

const CONTACT = "ernestoascencio2005@gmail.com"

interface Props {
  /** The file waiting for consent; the dialog is open while there is one. */
  file: File | null
  onAccept: () => void
  onDecline: () => void
}

// What the visitor agrees to before a video of theirs leaves the device. A new text needs a new
// CONSENT_VERSION in src/api.ts: the server keeps that version next to each video.
export function ConsentDialog({ file, onAccept, onDecline }: Props) {
  const [read, setRead] = useState(false)

  return (
    <Dialog
      open={file !== null}
      onOpenChange={(open) => {
        if (!open) {
          setRead(false)
          onDecline()
        }
      }}
    >
      <DialogContent className="flex max-h-[calc(100dvh-2rem)] flex-col gap-4 sm:max-w-xl">
        <DialogHeader className="pr-10 text-left">
          <DialogTitle className="font-semibold text-xl">Antes de subir tu video</DialogTitle>
          <DialogDescription className="text-base">
            Vas a subir <span className="break-all font-mono text-sm text-foreground">{file?.name}</span>. Léelo y
            acéptalo para seguir; los videos de la demo no lo necesitan.
          </DialogDescription>
        </DialogHeader>

        <div className="-mx-1 flex min-h-0 flex-col gap-4 overflow-y-auto px-1 text-base">
          <section>
            <h3 className="eyebrow text-foreground">Qué subes</h3>
            <p className="mt-1">Un video de un saque. En él aparece una persona: tú o alguien a quien grabaste.</p>
          </section>
          <section>
            <h3 className="eyebrow text-foreground">Para qué lo usamos</h3>
            <ul className="mt-1 list-disc space-y-1 pl-5">
              <li>Para analizar el saque y darte la respuesta.</li>
              <li>
                Para entrenar y mejorar los modelos de Serve Lab, un proyecto académico de la Universidad del Valle de
                Guatemala. Por eso guardamos el video.
              </li>
            </ul>
          </section>
          <section>
            <h3 className="eyebrow text-foreground">Lo que nunca haremos</h3>
            <ul className="mt-1 list-disc space-y-1 pl-5">
              <li>Publicar el video o partes de él, ni mostrarlo en presentaciones o informes sin pedirte otro permiso.</li>
              <li>Venderlo o pasárselo a otras personas o empresas.</li>
              <li>Usarlo para identificar, juzgar o exponer a la persona, ni para nada fuera del análisis y el entrenamiento.</li>
            </ul>
          </section>
          <section>
            <h3 className="eyebrow text-foreground">Quién lo ve y cómo retirarlo</h3>
            <p className="mt-1">
              Solo el equipo del proyecto. Si cambias de opinión, escribe a{" "}
              <a className="break-all text-ink underline underline-offset-4" href={`mailto:${CONTACT}`}>
                {CONTACT}
              </a>{" "}
              con el día y la hora en que lo subiste: lo borramos, y los modelos que se entrenen después ya no lo usan.
            </p>
          </section>
        </div>

        <label className="flex cursor-pointer items-start gap-3 rounded-md border bg-card p-3">
          <input
            type="checkbox"
            checked={read}
            onChange={(e) => setRead(e.target.checked)}
            className="mt-1 size-5 shrink-0 accent-[var(--ink)]"
          />
          <span>
            Leí todo y acepto. Soy la persona del video o tengo su permiso; si es menor de edad, también el de su
            madre, padre o tutor.
          </span>
        </label>

        <DialogFooter className="gap-2">
          <Button
            variant="ghost"
            className="border border-transparent"
            onClick={() => {
              setRead(false)
              onDecline()
            }}
          >
            No acepto
          </Button>
          <Button
            disabled={!read}
            onClick={() => {
              setRead(false)
              onAccept()
            }}
          >
            Acepto
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
