import { useEffect, useMemo, useState } from 'react'
import { api, parseClaimsCsv } from './api'
import type { Action, AppealResult, Claim, Decision, Evidence, Meta, QueueItem, ReviewedAppeal, ScoreResult } from './api'

const ACTION_LABEL: Record<Action, string> = {
  fix_before_submit: 'Fix before submit',
  human_review_high_risk: 'Review: high risk',
  human_review_uncertain: 'Review: uncertain',
  submit: 'Ready to submit',
}

const FEATURE_LABEL: Record<string, string> = {
  payer: 'Payer', cpt: 'Procedure (CPT)', icd10: 'Diagnosis (ICD-10)', specialty: 'Specialty',
  place_of_service: 'Place of service', patient_age: 'Patient age', billed_amount: 'Billed amount',
  prior_auth_on_file: 'Prior auth on file', documentation_score: 'Documentation completeness',
  days_to_submit: 'Days to submit',
}

const pct = (x: number) => `${Math.round(x * 100)}%`

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [metrics, setMetrics] = useState<Record<string, any> | null>(null)
  const [queue, setQueue] = useState<QueueItem[]>([])
  const [filter, setFilter] = useState<Action | 'all'>('all')
  const [selected, setSelected] = useState<QueueItem | null>(null)
  const [tab, setTab] = useState<'queue' | 'new'>('queue')
  const [error, setError] = useState<string | null>(null)
  const [source, setSource] = useState<string>('40 unseen synthetic claims')
  const [uploadErr, setUploadErr] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)

  const showQueue = (q: QueueItem[]) => {
    const sorted = [...q].sort((a, b) => b.risk - a.risk)
    setQueue(sorted); setSelected(sorted[0] ?? null); setFilter('all')
  }

  const upload = async (file: File) => {
    setUploadErr(null); setUploading(true)
    try {
      const claims = parseClaimsCsv(await file.text())
      if (claims.length > 500) throw new Error('Upload at most 500 claims at a time')
      showQueue(await api.scoreBatch(claims))
      setSource(`${claims.length} claims from ${file.name}`)
    } catch (e) {
      setUploadErr(String(e))
    } finally {
      setUploading(false)
    }
  }

  useEffect(() => {
    Promise.all([api.meta(), api.metrics(), api.queue()])
      .then(([m, mt, q]) => {
        setMeta(m); setMetrics(mt); showQueue(q)
      })
      .catch(e => setError(String(e)))
  }, [])

  const shown = useMemo(() => queue.filter(q => filter === 'all' || q.action === filter), [queue, filter])
  const counts = useMemo(() => {
    const c: Record<string, number> = {}
    queue.forEach(q => { c[q.action] = (c[q.action] ?? 0) + 1 })
    return c
  }, [queue])

  if (error) return <div className="page"><p className="error">Could not reach the API: {error}</p></div>
  if (!meta) return <div className="page"><p className="muted">Loading model and claims…</p></div>

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>DenialGuard</h1>
          <p className="muted">Predict, explain and prevent claim denials before submission, and draft policy-grounded appeals.</p>
        </div>
        <span className="badge">Synthetic data demo</span>
      </header>

      {metrics?.xgboost && (
        <section className="stats">
          <Stat label="ROC-AUC (held-out)" value={metrics.xgboost.roc_auc.toFixed(3)}
                note={`baseline ${metrics.logistic_regression_baseline.roc_auc.toFixed(3)}`} />
          <Stat label="PR-AUC (held-out)" value={metrics.xgboost.pr_auc.toFixed(3)}
                note={`baseline ${metrics.logistic_regression_baseline.pr_auc.toFixed(3)}`} />
          {metrics.explanation_validation && (
            <Stat label="Top driver = true cause" value={pct(metrics.explanation_validation.top1_driver_matches_true_cause)}
                  note={`${metrics.explanation_validation.n_denied_claims} denied test claims`} />
          )}
          {metrics.triage && (
            <Stat label="Denials caught pre-submission" value={pct(metrics.triage.denials_intercepted)}
                  note={`holding back ${pct(metrics.triage.claims_held_back)} of claims`} />
          )}
          <Stat label="Claims in queue" value={String(queue.length)}
                note={`${counts.fix_before_submit ?? 0} need fixes`} />
        </section>
      )}

      <nav className="tabs">
        <button className={tab === 'queue' ? 'on' : ''} onClick={() => setTab('queue')}>Pre-submission queue</button>
        <button className={tab === 'new' ? 'on' : ''} onClick={() => setTab('new')}>Check a new claim</button>
      </nav>

      {tab === 'queue' ? (
        <div className="grid">
          <section className="card">
            <div className="row small upload">
              <span className="muted">Showing {source}</span>
              <span>
                <a href="/api/claims/sample.csv" download>Sample CSV</a>
                <label className={`chip ${uploading ? 'on' : ''}`}>
                  {uploading ? 'Scoring…' : 'Upload claims CSV'}
                  <input type="file" accept=".csv,text/csv" hidden disabled={uploading}
                         onChange={e => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = '' }} />
                </label>
              </span>
            </div>
            {uploadErr && <p className="error small">{uploadErr}</p>}
            <div className="filters">
              {(['all', 'fix_before_submit', 'human_review_high_risk', 'human_review_uncertain', 'submit'] as const).map(f => (
                <button key={f} className={filter === f ? 'chip on' : 'chip'} onClick={() => setFilter(f)}>
                  {f === 'all' ? `All (${queue.length})` : `${ACTION_LABEL[f]} (${counts[f] ?? 0})`}
                </button>
              ))}
            </div>
            <table className="queue">
              <thead><tr><th>Claim</th><th>Payer</th><th>CPT</th><th>Risk</th><th>Action</th></tr></thead>
              <tbody>
                {shown.map(q => (
                  <tr key={q.claim.claim_id} onClick={() => setSelected(q)}
                      className={selected?.claim.claim_id === q.claim.claim_id ? 'sel' : ''}>
                    <td className="mono">{q.claim.claim_id}</td>
                    <td>{q.claim.payer}</td>
                    <td className="mono">{q.claim.cpt}</td>
                    <td><RiskBar risk={q.risk} /></td>
                    <td><span className={`pill ${q.action}`}>{ACTION_LABEL[q.action]}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
          {selected && <ClaimDetail key={selected.claim.claim_id} item={selected} meta={meta} />}
        </div>
      ) : (
        <NewClaim meta={meta} />
      )}

      <footer className="muted small">
        All claims, payers and payer rules are fictional. CPT, ICD-10 and CARC codes are real code-system entries.
        Appeal drafts always require human review.
      </footer>
    </div>
  )
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return <div className="stat"><div className="muted small">{label}</div><div className="big">{value}</div><div className="muted small">{note}</div></div>
}

function RiskBar({ risk }: { risk: number }) {
  const level = risk >= 0.6 ? 'high' : risk > 0.2 ? 'mid' : 'low'
  return (
    <div className="riskbar" title={pct(risk)}>
      <div className={`fill ${level}`} style={{ width: pct(risk) }} />
      <span>{pct(risk)}</span>
    </div>
  )
}

function Analysis({ claim, result, meta }: { claim: Claim; result: ScoreResult; meta: Meta }) {
  const max = Math.max(...result.drivers.map(d => Math.abs(d.contribution)), 0.01)
  return (
    <>
      <dl className="facts">
        <dt>Payer</dt><dd>{claim.payer}</dd>
        <dt>Procedure</dt><dd><span className="mono">{claim.cpt}</span> {meta.procedures[claim.cpt]?.desc}</dd>
        <dt>Diagnosis</dt><dd><span className="mono">{claim.icd10}</span> {meta.diagnoses[claim.icd10]}</dd>
        <dt>Prior auth</dt><dd>{claim.prior_auth_on_file ? 'On file' : 'Not on file'}</dd>
        <dt>Documentation</dt><dd>{pct(claim.documentation_score)} complete</dd>
        <dt>Days to submit</dt><dd>{claim.days_to_submit} (limit {meta.payers[claim.payer]?.timely_filing_days})</dd>
      </dl>

      <div className="row">
        <div><div className="muted small">Denial risk</div><RiskBar risk={result.risk} /></div>
        <span className={`pill ${result.action}`}>{ACTION_LABEL[result.action]}</span>
      </div>

      <h3>Policy checks</h3>
      {result.rule_hits.length === 0 ? <p className="muted">No payer-policy rule violations found.</p> : (
        <ul className="hits">
          {result.rule_hits.map((h, i) => (
            <li key={i}><span className="mono tag">{h.carc}</span> {h.message}<div className="fix">Fix: {h.fix}</div></li>
          ))}
        </ul>
      )}

      <h3>Why the model thinks so (SHAP)</h3>
      <div className="drivers">
        {result.drivers.map(d => (
          <div key={d.feature} className="driver">
            <span>{FEATURE_LABEL[d.feature] ?? d.feature}</span>
            <div className="track">
              <div className={d.contribution > 0 ? 'up' : 'down'} style={{ width: `${(Math.abs(d.contribution) / max) * 100}%` }} />
            </div>
            <span className="mono small">{d.contribution > 0 ? '+' : ''}{d.contribution.toFixed(2)}</span>
          </div>
        ))}
        <p className="muted small">Positive values push towards denial; negative values push towards payment.</p>
      </div>
    </>
  )
}

function ClaimDetail({ item, meta }: { item: QueueItem; meta: Meta }) {
  const out = item.simulated_outcome
  return (
    <section className="card">
      <h2 className="mono">{item.claim.claim_id}</h2>
      <Analysis claim={item.claim} result={item} meta={meta} />
      {out && (
        <p className="muted small">
          Simulated payer outcome: {out.denied ? `denied (${out.reasons.join(', ')})` : 'paid'}. Shown for evaluation only;
          the model does not see it.
        </p>
      )}
      <AppealPanel claim={item.claim} meta={meta}
                   defaultReason={out?.reasons[0] ?? item.rule_hits[0]?.carc ?? 'CO-197'} />
    </section>
  )
}

function AppealPanel({ claim, meta, defaultReason }: { claim: Claim; meta: Meta; defaultReason: string }) {
  const [reason, setReason] = useState(defaultReason)
  const [ev, setEv] = useState<Evidence>({})
  const [res, setRes] = useState<AppealResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const run = () => {
    setBusy(true); setErr(null)
    api.appeal(claim, reason, ev).then(setRes).catch(e => setErr(String(e))).finally(() => setBusy(false))
  }

  return (
    <div className="appeal">
      <h3>Draft an appeal (RAG)</h3>
      <div className="form">
        <label>Denial reason
          <select value={reason} onChange={e => setReason(e.target.value)}>
            {Object.entries(meta.carc).map(([k, v]) => <option key={k} value={k}>{k}: {v}</option>)}
          </select>
        </label>
        <label>Retro authorization no.
          <input value={ev.retro_auth_number ?? ''} placeholder="e.g. RA-88213"
                 onChange={e => setEv({ ...ev, retro_auth_number: e.target.value || undefined })} />
        </label>
        <label>Corrected diagnosis
          <select value={ev.corrected_icd10 ?? ''} onChange={e => setEv({ ...ev, corrected_icd10: e.target.value || undefined })}>
            <option value="">None</option>
            {Object.entries(meta.diagnoses).map(([k, v]) => <option key={k} value={k}>{k}: {v}</option>)}
          </select>
        </label>
        <label className="check"><input type="checkbox" checked={!!ev.documentation_attached}
               onChange={e => setEv({ ...ev, documentation_attached: e.target.checked })} /> Complete documentation attached</label>
        <label className="check"><input type="checkbox" checked={!!ev.proof_of_timely_filing}
               onChange={e => setEv({ ...ev, proof_of_timely_filing: e.target.checked })} /> Proof of timely filing</label>
      </div>
      <button className="primary" onClick={run} disabled={busy}>{busy ? 'Drafting…' : 'Draft appeal'}</button>
      {err && <p className="error">{err}</p>}
      {res && (
        <div className="result">
          <div className="row small">
            <span className={res.citation_check.valid ? 'ok' : 'error'}>
              {res.citation_check.valid ? '✓ All citations match retrieved policies' : '✗ Citation check failed'}
            </span>
            <span className="muted">
              Generator: {res.generator === 'llm' ? 'LLM' : 'safe template'}
              {res.rejected_llm_drafts > 0 && ` · ${res.rejected_llm_drafts} LLM draft(s) rejected`}
            </span>
          </div>
          {!res.evidence_provided && <p className="warn small">No supporting evidence was provided. A reviewer must add it before sending.</p>}
          <ReviewPanel key={res.appeal_id} draft={res} />
          <details>
            <summary>Retrieved policy passages ({res.retrieved.length})</summary>
            {res.retrieved.map(p => (
              <div key={p.id} className="passage">
                <div><span className="mono tag">{p.id}</span> <b>{p.title}</b> <span className="muted small">score {p.score}</span></div>
                <p className="small">{p.text}</p>
              </div>
            ))}
          </details>
        </div>
      )}
    </div>
  )
}

function NewClaim({ meta }: { meta: Meta }) {
  const first = Object.keys(meta.payers)[0]
  const [c, setC] = useState<Claim>({
    claim_id: 'NEW-001', payer: first, cpt: '72148', icd10: 'M54.50', specialty: 'Radiology',
    place_of_service: '22', patient_age: 47, billed_amount: 1800, prior_auth_on_file: 0,
    documentation_score: 0.7, days_to_submit: 15,
  })
  const [res, setRes] = useState<ScoreResult | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const set = (k: keyof Claim, v: string | number) => setC({ ...c, [k]: v })

  return (
    <div className="grid">
      <section className="card">
        <h2>Claim details</h2>
        <div className="form two">
          <label>Payer<select value={c.payer} onChange={e => set('payer', e.target.value)}>
            {Object.keys(meta.payers).map(p => <option key={p}>{p}</option>)}</select></label>
          <label>Specialty<select value={c.specialty} onChange={e => set('specialty', e.target.value)}>
            {meta.specialties.map(s => <option key={s}>{s}</option>)}</select></label>
          <label>Procedure (CPT)<select value={c.cpt} onChange={e => set('cpt', e.target.value)}>
            {Object.entries(meta.procedures).map(([k, v]) => <option key={k} value={k}>{k}: {v.desc}</option>)}</select></label>
          <label>Diagnosis (ICD-10)<select value={c.icd10} onChange={e => set('icd10', e.target.value)}>
            {Object.entries(meta.diagnoses).map(([k, v]) => <option key={k} value={k}>{k}: {v}</option>)}</select></label>
          <label>Place of service<select value={c.place_of_service} onChange={e => set('place_of_service', e.target.value)}>
            {Object.entries(meta.places_of_service).map(([k, v]) => <option key={k} value={k}>{k}: {v}</option>)}</select></label>
          <label>Billed amount ($)<input type="number" value={c.billed_amount} onChange={e => set('billed_amount', Number(e.target.value))} /></label>
          <label>Patient age<input type="number" value={c.patient_age} onChange={e => set('patient_age', Number(e.target.value))} /></label>
          <label>Days since service<input type="number" value={c.days_to_submit} onChange={e => set('days_to_submit', Number(e.target.value))} /></label>
          <label>Documentation completeness: {pct(c.documentation_score)}
            <input type="range" min={0} max={1} step={0.05} value={c.documentation_score}
                   onChange={e => set('documentation_score', Number(e.target.value))} /></label>
          <label className="check"><input type="checkbox" checked={!!c.prior_auth_on_file}
                 onChange={e => set('prior_auth_on_file', e.target.checked ? 1 : 0)} /> Prior authorization on file</label>
        </div>
        <button className="primary" onClick={() => api.score(c).then(setRes).catch(e => setErr(String(e)))}>Check claim</button>
        {err && <p className="error">{err}</p>}
      </section>
      <section className="card">
        {res ? <><h2>Result</h2><Analysis claim={c} result={res} meta={meta} />
          <AppealPanel key={JSON.stringify(c)} claim={c} meta={meta} defaultReason={res.rule_hits[0]?.carc ?? 'CO-50'} /></>
          : <p className="muted">Fill in the claim and press “Check claim” to see its denial risk, policy issues and explanation.</p>}
      </section>
    </div>
  )
}

function ReviewPanel({ draft }: { draft: AppealResult }) {
  const [text, setText] = useState(draft.letter)
  const [reviewer, setReviewer] = useState('')
  const [done, setDone] = useState<ReviewedAppeal | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const edited = text.trim() !== draft.letter.trim()
  const placeholder = text.includes('[REVIEWER:')

  const decide = (decision: Decision) => {
    if (!reviewer.trim()) { setErr('Enter the reviewer name first.'); return }
    setBusy(true); setErr(null)
    api.review(draft.appeal_id, decision, reviewer.trim(), decision === 'edited' ? text : undefined)
      .then(setDone).catch(e => setErr(String(e))).finally(() => setBusy(false))
  }

  if (done) {
    return (
      <>
        <pre className="letter">{done.final_letter ?? draft.letter}</pre>
        <p className={done.status === 'rejected' ? 'warn small' : 'ok small'}>
          {done.status === 'rejected' ? '✗ Rejected' : done.status === 'edited' ? '✓ Edited and approved' : '✓ Approved'}
          {' '}by {done.reviewer}. Recorded in the audit trail (appeal {done.id}).
        </p>
      </>
    )
  }
  return (
    <div className="review">
      <textarea className="letter" value={text} onChange={e => setText(e.target.value)} rows={14} />
      <div className="row small">
        <input placeholder="Reviewer name" value={reviewer} onChange={e => setReviewer(e.target.value)} />
        <span className="actions">
          {edited
            ? <button className="primary" disabled={busy || placeholder} onClick={() => decide('edited')}>Save edit &amp; approve</button>
            : <button className="primary" disabled={busy || placeholder || !draft.citation_check.valid} onClick={() => decide('approved')}>Approve</button>}
          <button disabled={busy} onClick={() => decide('rejected')}>Reject</button>
          {edited && <button disabled={busy} onClick={() => setText(draft.letter)}>Undo edits</button>}
        </span>
      </div>
      {placeholder && <p className="warn small">Replace the [REVIEWER: …] note with the supporting evidence before approving, or reject the appeal.</p>}
      {err && <p className="error small">{err}</p>}
      <p className="muted small">Draft {draft.appeal_id}: needs human review before it is sent. Edited letters are re-checked and may only cite the retrieved passages.</p>
    </div>
  )
}
