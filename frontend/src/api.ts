export type Claim = {
  claim_id: string
  payer: string
  cpt: string
  icd10: string
  specialty: string
  place_of_service: string
  patient_age: number
  billed_amount: number
  prior_auth_on_file: number
  documentation_score: number
  days_to_submit: number
}

export type RuleHit = { carc: string; message: string; fix: string }
export type Driver = { feature: string; contribution: number }
export type Action = 'fix_before_submit' | 'human_review_high_risk' | 'human_review_uncertain' | 'submit'

export type ScoreResult = { risk: number; action: Action; rule_hits: RuleHit[]; drivers: Driver[] }
export type QueueItem = ScoreResult & {
  claim: Claim
  simulated_outcome?: { denied: number; reasons: string[] }
}

export type Meta = {
  payers: Record<string, { prior_auth: string[]; timely_filing_days: number }>
  procedures: Record<string, { desc: string; base_cost: number }>
  diagnoses: Record<string, string>
  carc: Record<string, string>
  specialties: string[]
  places_of_service: Record<string, string>
}

export type Evidence = {
  retro_auth_number?: string
  corrected_icd10?: string
  documentation_attached?: boolean
  proof_of_timely_filing?: boolean
  notes?: string
}

export type AppealResult = {
  letter: string
  generator: 'llm' | 'template'
  citation_check: { cited: string[]; invalid: string[]; valid: boolean }
  rejected_llm_drafts: number
  evidence_provided: boolean
  retrieved: { id: string; title: string; text: string; score: number }[]
  status: string
  appeal_id: string
}

export type Decision = 'approved' | 'edited' | 'rejected'
export type ReviewedAppeal = {
  id: string
  status: Decision | 'draft_needs_human_review'
  reviewer: string | null
  final_letter: string | null
  reviewed_ts: string | null
}

const NUMERIC_FIELDS = ['patient_age', 'billed_amount', 'prior_auth_on_file', 'documentation_score', 'days_to_submit'] as const

/** Minimal CSV parser (handles quoted fields) for the claim upload. */
export function parseClaimsCsv(text: string): Claim[] {
  const rows: string[][] = []
  let row: string[] = [], cell = '', quoted = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++ }
      else if (ch === '"') quoted = false
      else cell += ch
    } else if (ch === '"') quoted = true
    else if (ch === ',') { row.push(cell); cell = '' }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++
      row.push(cell); cell = ''
      if (row.some(c => c.trim() !== '')) rows.push(row)
      row = []
    } else cell += ch
  }
  row.push(cell)
  if (row.some(c => c.trim() !== '')) rows.push(row)
  if (rows.length < 2) throw new Error('CSV needs a header row and at least one claim')
  const header = rows[0].map(h => h.trim())
  const required = ['payer', 'cpt', 'icd10', 'billed_amount']
  const missing = required.filter(r => !header.includes(r))
  if (missing.length) throw new Error(`CSV is missing column(s): ${missing.join(', ')}`)
  return rows.slice(1).map((r, n) => {
    const o: Record<string, string | number> = {}
    header.forEach((h, i) => { if (r[i] !== undefined && r[i].trim() !== '') o[h] = r[i].trim() })
    for (const f of NUMERIC_FIELDS) if (f in o) o[f] = Number(o[f])
    if (!o.claim_id) o.claim_id = `ROW-${n + 1}`
    return o as unknown as Claim
  })
}

async function call<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, body === undefined ? undefined : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const text = await res.text()
    let detail = text
    try {
      const d = JSON.parse(text).detail
      detail = typeof d === 'string' ? d : Array.isArray(d) ? d.map((x: { msg?: string }) => x.msg ?? '').join('; ') : text
    } catch { /* not JSON */ }
    throw new Error(`${res.status}: ${detail}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  meta: () => call<Meta>('/api/meta'),
  metrics: () => call<Record<string, any>>('/api/metrics'),
  queue: () => call<QueueItem[]>('/api/claims/queue'),
  score: (claim: Claim) => call<ScoreResult>('/api/score', claim),
  scoreBatch: (claims: Claim[]) => call<QueueItem[]>('/api/score/batch', { claims }),
  review: (id: string, decision: Decision, reviewer: string, final_letter?: string) =>
    call<ReviewedAppeal>(`/api/appeals/${id}/review`, { decision, reviewer, final_letter }),
  appeal: (claim: Claim, reason: string, evidence: Evidence) =>
    call<AppealResult>('/api/appeal', { claim, reason, evidence }),
}
