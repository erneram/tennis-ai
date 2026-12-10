// Typed client for the Serve Lab API (same origin, under /api).
// VITE_MOCK=1 swaps every call for fixtures in src/fixtures with a fake ~4 s job.

export interface Config {
  model: string
  version: string
  demo: { id: string; label: string; kind: "amateur" | "pro"; video_url: string }[]
  tips: string[]
}

export interface Drill {
  name: string
  instructions: string
}

/** A key frame of the serve with the skeleton drawn; `note` says which part is in orange. */
export interface Moment {
  id: string
  label: string
  note: string
  evidence: boolean
  image_url: string
}

/** Fall in the probability when one arm joint moves like a clean serve during one stretch. */
export interface Occlusion {
  parts: string[]
  starts: number[]
  values: number[][]
}

/** How the model of the tossing arm decided: its probability, seeds and occlusion map. */
export interface TossModel {
  drops_early: boolean
  reason: string
  probability: number
  threshold: number
  seeds: number[]
  confidence: "high" | "medium" | "low"
  confidence_label: "alta" | "media" | "baja"
  certainty: string
  occlusion: Occlusion
}

/** A pose measure (torso lengths) that separates amateurs from professionals, next to theirs:
 * a bar, with what it shows in plain words. */
export interface Compared {
  aspect: string
  label: string
  caption: string
  value: number
  pros_median: number
  pros_floor: number
  in_range: boolean
}

/** One point to improve, in plain words: what the app saw, what to aim for and how far to trust
 * it (the badge `sure_label`, explained in `trust`); the numbers are in `detail`. */
export interface ImprovementPoint {
  aspect: string
  label: string
  level: "validated" | "trial" | "measure" | "exploratory" | "value"
  level_label: string
  precision: number
  sure: "high" | "medium" | "low"
  sure_label: string
  seen: string
  goal: string
  trust: string
  detail: string
  drill: Drill
}

/** A part of the serve the app looked at, in the order of the motion: one of the points (`point`,
 * its place among them from 1), fine, next to the professionals' or not seen; with its measure next
 * to the professionals' (`measure`) when it has one. */
export interface Part {
  aspect: string
  label: string
  status: "improve" | "fine" | "outside" | "inside" | "unseen"
  status_label: string
  seen: string
  goal?: string
  note?: string
  point?: number
  measure?: Compared
}

export interface AttemptRecord {
  time: string
  category: string
  probability: number
  drill_id: string
  points: string[]
  parts: Record<string, Part["status"]>
}

export interface Result {
  kind: "feedback" | "retake" | "error"
  title?: string
  message?: string
  seconds?: number
  cached?: boolean
  points?: ImprovementPoint[]
  parts?: Part[]
  unchecked?: string[]
  drill?: Drill
  moments?: Moment[]
  toss?: TossModel
  slow_url?: string
  record?: AttemptRecord
}

export interface Job {
  status: "queued" | "running" | "done"
  step: number
  progress: number
  message: string
  result?: Result
}

export interface Summary {
  text: string
  focus_label: string
  next_focus: string
  saved: boolean
}

export type Source = { file: File } | { demo: string }

export const MOCK = import.meta.env.VITE_MOCK === "1"

/** Opened on this computer (the presentation) or through a public URL: what the page says about
 * where the analysis runs. */
export const LOCAL = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)
export const PLACE = LOCAL ? "esta computadora" : "el servidor de Serve Lab"

/** An answer of the server that says what went wrong, in Spanish (FastAPI's `detail`). */
export class ServerError extends Error {}

/** The consent text the visitor accepts before uploading (src/components/ConsentDialog.tsx); the
 * server keeps this version next to each uploaded video. */
export const CONSENT_VERSION = "2026-11-21"

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const detail = await res.json().then((b) => b?.detail, () => null)
    throw typeof detail === "string" ? new ServerError(detail) : new Error(`HTTP ${res.status}`)
  }
  return res.json() as Promise<T>
}

export async function getConfig(): Promise<Config> {
  if (MOCK) return (await import("./fixtures")).config
  return json(await fetch("/api/config"))
}

export async function startAnalysis(source: Source): Promise<string> {
  if (MOCK) return (await import("./fixtures")).mockStart(source)
  const init: RequestInit =
    "file" in source
      ? { method: "POST", body: formData(source.file) }
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ demo: source.demo }),
        }
  const { job } = await json<{ job: string }>(await fetch("/api/analyze", init))
  return job
}

function formData(file: File) {
  const data = new FormData()
  data.append("file", file)
  data.append("consent", CONSENT_VERSION)
  return data
}

export async function getJob(job: string): Promise<Job> {
  if (MOCK) return (await import("./fixtures")).mockJob(job)
  return json(await fetch(`/api/jobs/${encodeURIComponent(job)}`))
}

/** Polls every 500 ms until the job is done; reports each update. */
export async function waitForJob(job: string, onUpdate: (job: Job) => void, signal: AbortSignal): Promise<Result> {
  for (;;) {
    const state = await getJob(job)
    if (signal.aborted) throw new DOMException("aborted", "AbortError")
    onUpdate(state)
    if (state.status === "done") {
      return state.result ?? { kind: "error", title: "No pudimos analizar el video" }
    }
    await new Promise((resolve) => setTimeout(resolve, 500))
  }
}

export async function getSummary(player: string, attempts: AttemptRecord[]): Promise<Summary> {
  if (MOCK) return (await import("./fixtures")).mockSummary(attempts)
  const res = await fetch("/api/summary", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ player, attempts }),
  })
  const body = await json<Summary | { error: string }>(res)
  if ("error" in body) throw new Error(body.error)
  return body
}
