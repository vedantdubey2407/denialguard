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
  simulated_outcome: { denied: number; reasons: string[] }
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
}

async function call<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, body === undefined ? undefined : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`)
  return res.json() as Promise<T>
}

export const api = {
  meta: () => call<Meta>('/api/meta'),
  metrics: () => call<Record<string, any>>('/api/metrics'),
  queue: () => call<QueueItem[]>('/api/claims/queue'),
  score: (claim: Claim) => call<ScoreResult>('/api/score', claim),
  appeal: (claim: Claim, reason: string, evidence: Evidence) =>
    call<AppealResult>('/api/appeal', { claim, reason, evidence }),
}
