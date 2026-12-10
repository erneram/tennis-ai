import { TriangleAlertIcon } from "lucide-react"
import type { ReactNode } from "react"
import type { Compared, Config, ImprovementPoint, Occlusion, Part, Result, Summary, TossModel } from "@/api"
import { PLACE } from "@/api"
import type { Run } from "@/App"
import { Tips } from "@/components/InputPanel"
import { MomentTiles } from "@/components/MomentTiles"
import { ProgressPanel } from "@/components/ProgressPanel"
import { AlertBanner } from "@/components/thegridcn/alert"
import { Badge } from "@/components/thegridcn/badge"
import { DataCard } from "@/components/thegridcn/data-card"
import { HUDFrame } from "@/components/thegridcn/hud-frame"
import { cn } from "@/lib/utils"

export interface Attempt {
  n: number
  result: Result
}

interface Props {
  config: Config | null
  run: Run
  current?: Attempt
  previous?: Attempt
  summary: Summary | null
}

const CONFIDENCE = { high: "success", medium: "warning", low: "outline" } as const
const STATUS = { improve: "warning", fine: "success", outside: "outline", inside: "success", unseen: "outline" } as const
const DOT = { improve: "bg-warning", fine: "bg-success", outside: "bg-muted-foreground", inside: "bg-success", unseen: "bg-border" } as const
const percent = (p: number) => `${Math.round(p * 100)} %`
/** "a, b y c", or "a, b ni c" for what was not done. */
const list = (items: string[], last = "y") =>
  items.length > 1 ? `${items.slice(0, -1).join(", ")} ${last} ${items[items.length - 1]}` : (items[0] ?? "")

export function ResultPanel({ config, run, current, previous, summary }: Props) {
  return (
    <div className="flex flex-col gap-8 @container">
      {summary ? <SummaryPanel summary={summary} /> : null}
      {run.status === "idle" ? <Idle /> : null}
      {run.status === "running" ? <ProgressPanel job={run.job} /> : null}
      {run.status === "done" && run.result.kind !== "feedback" ? (
        <Retake result={run.result} tips={config?.tips ?? []} />
      ) : null}
      {run.status === "done" && current ? <Feedback key={current.n} attempt={current} previous={previous} /> : null}
    </div>
  )
}

function Idle() {
  const steps = [
    "Elige un video de la demo o sube el tuyo, grabado de lado.",
    `Pulsa Analizar saque: tarda unos 10 s, todo en ${PLACE}.`,
    "Mira tu saque fase por fase: hasta 3 puntos a mejorar con su ejercicio, y cada parte frente a los profesionales.",
  ]
  return (
    <HUDFrame label="Cómo funciona" className="animate-enter">
      <ol className="grid gap-6 @2xl:grid-cols-3">
        {steps.map((s, i) => (
          <li key={s} className="flex gap-4 @2xl:flex-col @2xl:gap-3">
            <span className="w-14 shrink-0 font-display font-bold text-3xl text-ink leading-none [text-shadow:var(--glow)]">
              {String(i + 1).padStart(2, "0")}
            </span>
            <span className="text-lg leading-snug">{s}</span>
          </li>
        ))}
      </ol>
    </HUDFrame>
  )
}

function Retake({ result, tips }: { result: Result; tips: string[] }) {
  return (
    <div className="flex animate-enter flex-col gap-6">
      <AlertBanner
        title={
          result.title ??
          (result.kind === "retake" ? "Necesitamos una nueva grabación" : "No pudimos analizar el video")
        }
        icon={<TriangleAlertIcon aria-hidden="true" className="size-6" />}
      >
        {result.message}
      </AlertBanner>
      <HUDFrame label="Cómo grabar el saque">
        <Tips tips={tips} />
      </HUDFrame>
    </div>
  )
}

function Feedback({ attempt, previous }: { attempt: Attempt; previous?: Attempt }) {
  const r = attempt.result
  const points = r.points ?? []
  const parts = r.parts ?? []
  const poster = r.moments?.find((m) => m.evidence) ?? r.moments?.find((m) => m.id === "contact")

  return (
    <HUDFrame label="Resultado" className="animate-enter">
      <div className="flex flex-col gap-8">
        <header className="flex flex-col gap-2">
          <p className="label-hud font-mono text-muted-foreground">
            Intento {attempt.n}
            {r.seconds != null ? (
              <>
                {" "}
                · <span className="normal-case">{Math.round(r.seconds)} s</span>
              </>
            ) : null}
            {r.cached ? " · Respuesta guardada" : null}
          </p>
          <h2 className="font-bold text-3xl leading-tight tracking-tight sm:text-4xl">{r.title}</h2>
          <p className="max-w-[68ch] text-lg text-muted-foreground">
            Revisamos {parts.length} partes de tu saque
            {points.length
              ? `: ${points.length} ${points.length > 1 ? "tienen" : "tiene"} algo que mejorar.`
              : " y no vimos nada claro que mejorar."}
          </p>
        </header>

        {!points.length && r.drill ? (
          <DataCard subtitle="Ejercicio" title={r.drill.name}>
            <p className="text-lg leading-normal">{r.drill.instructions}</p>
          </DataCard>
        ) : null}

        {parts.length ? <Phases parts={parts} points={points} toss={r.toss} unchecked={r.unchecked ?? []} /> : null}

        <section aria-labelledby="moments-title" className="flex flex-col gap-3">
          <SectionTitle id="moments-title">Momentos clave</SectionTitle>
          <MomentTiles moments={r.moments ?? []} />
        </section>

        {r.slow_url ? (
          <section aria-labelledby="slow-title" className="flex flex-col gap-3">
            <SectionTitle id="slow-title">Cámara lenta</SectionTitle>
            <video
              src={r.slow_url}
              poster={poster?.image_url}
              controls
              loop
              muted
              playsInline
              preload="metadata"
              className="aspect-video max-h-[min(55vh,420px)] w-full rounded-xl border border-border object-contain"
            />
          </section>
        ) : null}

        {previous ? <Comparison previous={previous} current={attempt} /> : null}
      </div>
    </HUDFrame>
  )
}

/** Every part of the serve the app looked at, in the order of the motion. A point to improve (1 to
 * 3, the one right most often on validation first) has its drill, a badge of how far to trust it
 * and its numbers; a part measured next to the professionals' has its bar; the tossing arm has how
 * its model decided. */
function Phases({
  parts,
  points,
  toss,
  unchecked,
}: {
  parts: Part[]
  points: ImprovementPoint[]
  toss?: TossModel
  unchecked: string[]
}) {
  return (
    <section aria-labelledby="parts-title" className="flex flex-col gap-3">
      <SectionTitle id="parts-title">Tu saque, fase por fase</SectionTitle>
      <ol className="flex flex-col">
        {parts.map((part, i) => {
          const point = part.point ? points[part.point - 1] : undefined
          return (
            <li key={part.aspect} className="relative grid grid-cols-[2rem_minmax(0,1fr)] gap-x-4 pb-8 last:pb-0">
              {i < parts.length - 1 ? (
                <span
                  aria-hidden="true"
                  className="absolute top-10 bottom-2 left-4 w-px -translate-x-1/2 bg-linear-to-b from-primary/40 to-border"
                />
              ) : null}
              <span
                className={cn(
                  "relative mt-0.5 flex size-8 items-center justify-center rounded-full border",
                  point
                    ? "border-primary bg-primary font-bold font-mono text-primary-foreground shadow-[var(--glow)]"
                    : "border-border bg-card",
                )}
              >
                {point ? (
                  <>
                    <span className="sr-only">Punto </span>
                    {part.point}
                  </>
                ) : (
                  <span aria-hidden="true" className={cn("size-2 rounded-full", DOT[part.status])} />
                )}
              </span>
              <div className="flex min-w-0 flex-col gap-3">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
                  <h4 className="font-bold text-xl leading-tight">{part.label}</h4>
                  <Badge variant={STATUS[part.status]} size="sm">
                    {part.status_label}
                  </Badge>
                  {point ? (
                    <Badge variant={CONFIDENCE[point.sure]} size="sm" dot>
                      {point.sure_label}
                    </Badge>
                  ) : null}
                </div>
                <div className="flex max-w-[68ch] flex-col gap-1 leading-normal">
                  <p className="text-lg">{part.seen}</p>
                  {part.goal ? <p className="text-muted-foreground">{part.goal}</p> : null}
                </div>
                {point ? (
                  <div className="max-w-[68ch] rounded-lg border border-primary/25 bg-primary/[0.06] p-4">
                    <p className="label-hud text-ink">Ejercicio · {point.drill.name}</p>
                    <p className="mt-1.5 text-lg leading-normal">{point.drill.instructions}</p>
                  </div>
                ) : null}
                {part.measure ? <Measure measure={part.measure} /> : null}
                {point ? <p className="max-w-[68ch] text-muted-foreground text-sm">{point.trust}</p> : null}
                {part.note ? <p className="max-w-[68ch] text-muted-foreground text-sm">{part.note}</p> : null}
                {point ? (
                  <details className="max-w-[68ch] text-muted-foreground text-sm">
                    <summary className="w-fit cursor-pointer hover:text-foreground">Detalle técnico</summary>
                    <p className="mt-1">{point.detail}</p>
                  </details>
                ) : null}
                {part.aspect === "toss" && toss ? <TossDetails model={toss} /> : null}
              </div>
            </li>
          )
        })}
      </ol>
      <details className="max-w-[68ch] rounded-lg border border-border bg-background/40 text-muted-foreground">
        <summary className="press cursor-pointer px-4 py-3 text-foreground hover:text-ink">
          Cómo leer los números y las barras
        </summary>
        <div className="flex flex-col gap-2 px-4 pb-4">
          <p>
            Los números 1 a 3 son los puntos a mejorar, del más probable al menos. Su etiqueta («Muy probable»,
            «Probable» o «En duda») dice cuánto confiar en él: la sacamos de probar la app con videos que también
            revisó una persona.
          </p>
          <p className="text-sm">
            En cada barra, la raya de color es tu saque: más a la derecha es mejor. La zona verde es donde están 9 de
            cada 10 saques de jugadores profesionales, que medimos en video igual que el tuyo, y la raya blanca es su
            saque típico. Sirve para ver tu avance entre sesiones; no es un diagnóstico.
          </p>
        </div>
      </details>
      {unchecked.length ? (
        <p className="max-w-[68ch] text-muted-foreground text-sm">
          Todavía no revisamos {list(unchecked, "ni")}: la app aún no es confiable en eso.
        </p>
      ) : null}
    </section>
  )
}

/** A measure next to the professionals': what it is, its bar and what it shows in plain words. */
function Measure({ measure: m }: { measure: Compared }) {
  return (
    <div className="flex w-full max-w-xl flex-col gap-1.5">
      <p className="label-hud text-muted-foreground">{m.label} · frente a los profesionales</p>
      <RangeMeter measure={m} />
      <p className="text-muted-foreground text-sm">{m.caption}</p>
    </div>
  )
}

/** One measure on a line from 0 to past the professionals' median, their range shaded. */
function RangeMeter({ measure: m }: { measure: Compared }) {
  const top = Math.max(m.pros_median * 1.3, m.value + 0.1)
  const at = (v: number) => `${(Math.min(Math.max(v, 0), top) / top) * 100}%`
  return (
    <div
      role="meter"
      aria-valuemin={0}
      aria-valuemax={Math.round(top * 100) / 100}
      aria-valuenow={m.value}
      aria-label={`${m.label}, en largos de torso`}
      title={`Tú: ${m.value}. Profesionales: típico ${m.pros_median}, 9 de cada 10 desde ${m.pros_floor} (largos de torso).`}
      className="relative my-1.5 h-2 w-full rounded-full bg-muted"
    >
      <span className="absolute inset-y-0 rounded-full bg-success/25" style={{ left: at(m.pros_floor), right: 0 }} />
      <span
        className={cn(
          "absolute -inset-y-1 w-1 -translate-x-1/2 rounded-full",
          m.in_range ? "bg-success shadow-[0_0_8px_var(--success)]" : "bg-destructive shadow-[0_0_8px_var(--destructive)]",
        )}
        style={{ left: at(m.value) }}
      />
      <span
        aria-hidden="true"
        className="absolute -inset-y-1.5 w-0.5 -translate-x-1/2 rounded-full bg-foreground"
        style={{ left: at(m.pros_median) }}
      />
    </div>
  )
}

/** How the model of the tossing arm decided, folded: confidence, probability, occlusion map. */
function TossDetails({ model }: { model: TossModel }) {
  return (
    <details className="group rounded-lg border border-border bg-background/40">
      <summary className="press label-hud flex cursor-pointer list-none items-center justify-between gap-3 p-4 text-ink [&::-webkit-details-marker]:hidden">
        Cómo decide el modelo del brazo que lanza
        <span aria-hidden="true" className="transition-transform duration-200 group-open:rotate-180">
          ▾
        </span>
      </summary>
      <div className="flex flex-col gap-4 border-border border-t p-4">
        <div className="flex flex-col items-start gap-3">
          <Badge variant={CONFIDENCE[model.confidence]} size="md" dot>
            Confianza {model.confidence_label}
          </Badge>
          <Meter model={model} />
          <p className="max-w-[68ch]">{model.certainty}</p>
        </div>
        <p className="max-w-[68ch] text-lg">{model.reason}</p>
        <OcclusionMap occlusion={model.occlusion} />
      </div>
    </details>
  )
}

/** The probability of "drops early" against the threshold chosen for the most value. */
function Meter({ model }: { model: TossModel }) {
  const low = Math.min(...model.seeds)
  const high = Math.max(...model.seeds)
  return (
    <div className="flex w-full max-w-xl flex-col gap-1.5">
      <div
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(model.probability * 100)}
        aria-label="Probabilidad de que el brazo baje antes de tiempo"
        className="relative my-1.5 h-2 w-full rounded-full bg-muted"
      >
        <span
          className="absolute inset-y-0 left-0 rounded-full bg-ink/40"
          style={{ left: `${low * 100}%`, width: `${(high - low) * 100}%` }}
        />
        <span
          className={cn(
            "absolute -inset-y-1 w-1 -translate-x-1/2 rounded-full",
            model.drops_early ? "bg-destructive" : "bg-success",
          )}
          style={{ left: `${model.probability * 100}%` }}
        />
        <span
          aria-hidden="true"
          className="absolute -inset-y-1.5 w-0.5 -translate-x-1/2 rounded-full bg-foreground"
          style={{ left: `${model.threshold * 100}%` }}
        />
      </div>
      <p className="text-sm text-muted-foreground">
        Probabilidad {percent(model.probability)} (versiones: {percent(low)} a {percent(high)}); lo marca desde{" "}
        {percent(model.threshold)}.
      </p>
    </div>
  )
}

/** Joints by stretch of time: red pushes toward "drops early", blue toward a clean serve. */
function OcclusionMap({ occlusion }: { occlusion: Occlusion }) {
  const largest = Math.max(0.02, ...occlusion.values.flat().map(Math.abs))
  const shade = (v: number) =>
    `color-mix(in oklch, var(${v >= 0 ? "--destructive" : "--ink"}) ${Math.round((Math.abs(v) / largest) * 85)}%, transparent)`
  return (
    <figure className="flex flex-col gap-2">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[420px] border-separate border-spacing-0.5 font-mono text-sm">
          <thead>
            <tr>
              <th scope="col" className="sr-only">
                Articulación
              </th>
              {occlusion.starts.map((s) => (
                <th key={s} scope="col" className="font-normal text-muted-foreground">
                  {s > 0 ? "+" : ""}
                  {s.toFixed(1)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {occlusion.parts.map((part, j) => (
              <tr key={part}>
                <th scope="row" className="whitespace-nowrap pr-2 text-left font-sans font-normal">
                  {part}
                </th>
                {occlusion.values[j].map((v, k) => (
                  <td
                    key={k}
                    title={`${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)} puntos`}
                    className="h-7 min-w-8 rounded-sm border border-border"
                    style={{ background: shade(v) }}
                  >
                    <span className="sr-only">{(v * 100).toFixed(1)} puntos</span>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption className="text-muted-foreground">
        Columnas: segundos desde el impacto. Cada casilla dice cuánto cambiaría la probabilidad si esa articulación se
        moviera, en ese tramo, como en un saque sin el problema. Rojo: empuja hacia «baja antes»; azul: hacia «está
        bien».
      </figcaption>
    </figure>
  )
}

/** What changed in the points since the attempt before, with both contacts side by side. */
function Comparison({ previous, current }: { previous: Attempt; current: Attempt }) {
  const before = previous.result.points ?? []
  const now = current.result.points ?? []
  const names = (points: ImprovementPoint[]) => list(points.map((p) => p.label.toLowerCase()))
  const gone = before.filter((b) => !now.some((n) => n.aspect === b.aspect))
  const stays = now.filter((n) => before.some((b) => b.aspect === n.aspect))
  const fresh = now.filter((n) => !before.some((b) => b.aspect === n.aspect))
  const sentence =
    [
      gone.length ? `Ya no sale: ${names(gone)}.` : "",
      stays.length ? `Sigue: ${names(stays)}.` : "",
      fresh.length ? `Nuevo: ${names(fresh)}.` : "",
    ]
      .filter(Boolean)
      .join(" ") || "En ninguno de los dos intentos vimos un problema claro."
  const image = (a: Attempt) => a.result.moments?.find((m) => m.id === "contact")?.image_url

  return (
    <section aria-labelledby="compare-title" className="flex flex-col gap-3">
      <SectionTitle id="compare-title">Comparación con el intento anterior</SectionTitle>
      <p className="text-lg">{sentence}</p>
      <div className="grid max-w-md grid-cols-2 gap-3">
        {[
          ["Intento " + previous.n, image(previous)],
          ["Intento " + current.n + " (este)", image(current)],
        ].map(([caption, src]) => (
          <figure key={caption} className="flex flex-col gap-1.5">
            <img
              src={src}
              alt={`${caption}: el impacto`}
              className="aspect-square w-full rounded-lg border border-border bg-muted object-contain"
            />
            <figcaption className="label-hud text-muted-foreground">{caption}</figcaption>
          </figure>
        ))}
      </div>
    </section>
  )
}

function SummaryPanel({ summary }: { summary: Summary }) {
  return (
    <HUDFrame label="Resumen de la sesión" className="animate-enter">
      <div className="flex flex-col gap-4">
        <p className="max-w-[68ch] text-xl leading-normal">{summary.text}</p>
        <dl className="grid gap-4 @2xl:grid-cols-2">
          <div>
            <dt className="label-hud text-muted-foreground">Ejercicio para la próxima sesión</dt>
            <dd className="mt-1 font-bold text-lg">{summary.focus_label}</dd>
          </div>
          <div>
            <dt className="label-hud text-muted-foreground">Cómo hacerlo</dt>
            <dd className="mt-1 text-lg">{summary.next_focus}</dd>
          </div>
        </dl>
        {summary.saved ? <p className="text-muted-foreground">✓ Guardado en {PLACE}.</p> : null}
      </div>
    </HUDFrame>
  )
}

function SectionTitle({ id, children }: { id: string; children: ReactNode }) {
  return (
    <h3 id={id} className="label-hud flex items-center gap-3 text-muted-foreground">
      {children}
      <span aria-hidden="true" className="h-px flex-1 bg-border" />
    </h3>
  )
}
