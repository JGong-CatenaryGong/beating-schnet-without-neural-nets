import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

const rootDir = process.env.DSH_SESSION_DIR || process.argv[2] || './sessions';
const ws = process.env.HL_WORKSPACE || process.argv[3] || process.cwd();

function loadSession(dir) {
  const p = path.join(dir, 'session.v4.jsonl.zstd');
  if (!fs.existsSync(p)) return null;
  let buf;
  try { buf = zlib.zstdDecompressSync(fs.readFileSync(p)); } catch (e) { return { error: String(e) }; }
  const lines = buf.toString('utf8').split('\n');
  let meta = null, desc = null, model = null;
  const events = [];
  for (const l of lines) {
    if (!l) continue;
    let o; try { o = JSON.parse(l); } catch { continue; }
    if (o.type === 'session') meta = o;
    else if (o.type === 'subagent/descriptor') desc = o.data;
    else if (o.type === 'model/selection') model = o.data;
    else events.push(o);
  }
  return { id: path.basename(dir), meta, desc, model, events, mtime: fs.statSync(p).mtimeMs };
}

const all = [];
for (const d of fs.readdirSync(rootDir)) {
  const s = loadSession(path.join(rootDir, d));
  if (s && s.meta) all.push(s);
}
const subagents = all.filter(s => s.meta.origin === 'subagent');
const parentCounts = {};
for (const s of subagents) parentCounts[s.meta.parentSession] = (parentCounts[s.meta.parentSession] || 0) + 1;
console.log('subagent count:', subagents.length, 'parent counts:', parentCounts);
const leadId = Object.entries(parentCounts).sort((a, b) => b[1] - a[1])[0][0];
const lead = all.find(s => s.meta.id === leadId) || all.find(s => s.id === leadId);

function summarizeUsage(evts) {
  let steps = 0, toolCalls = 0, turns = new Set(), userMsgs = 0;
  let inputTokens = 0, outputTokens = 0, cacheReadTokens = 0, totalTokens = 0, otherUsageTokens = 0;
  for (const e of evts) {
    if (e.type === 'assistant/message') {
      steps++;
      if (e.data?.turn !== undefined) turns.add(e.data.turn);
      const u = e.data?.usage;
      if (u) {
        inputTokens += u.inputTokens || 0;
        outputTokens += u.outputTokens || 0;
        cacheReadTokens += u.cacheReadTokens || 0;
        totalTokens += u.totalTokens || 0;
        const known = (u.inputTokens||0) + (u.outputTokens||0) + (u.cacheReadTokens||0);
        if (u.totalTokens && u.totalTokens > known) otherUsageTokens += (u.totalTokens - known);
      }
    } else if (e.type === 'tool/call') toolCalls++;
    else if (e.type === 'user/message') userMsgs++;
  }
  return { llm_calls_or_steps: steps, distinct_turns: turns.size, tool_calls: toolCalls, user_messages_included: userMsgs,
           inputTokens, outputTokens, cacheReadTokens, totalTokens, cacheWriteOrOtherTokens: otherUsageTokens,
           nonCachedTokens: inputTokens + outputTokens };
}

const targets = [
  { track: 'track1', roundId: 'track1_formal_014', label: 'track1 up to round 14' },
  { track: 'track2', roundId: 'track2_formal_022', label: 'track2 up to round 22' },
  { track: 'track3', roundId: 'track3_formal_016', label: 'track3 up to round 16' },
];

const jl = fs.readFileSync(path.join(ws, 'lineage/submissions.jsonl'), 'utf8').trim().split('\n').map(l => JSON.parse(l));
const firstFormalTs = Math.min(...jl.filter(r => r.mode === 'formal').map(r => Date.parse(r.timestamp_utc.endsWith('Z') ? r.timestamp_utc : r.timestamp_utc + 'Z')));

const out = { generated_at: new Date().toISOString(), lead_session_id: leadId, formal_start_utc: new Date(firstFormalTs).toISOString(), tracks: {}, pilots: {} };

for (const t of targets) {
  const rec = jl.find(r => r.submission_id === t.roundId);
  const runRecPath = path.join(ws, 'lineage/runs', t.roundId, 'run_record.json');
  // run_record.json written right before submissions.jsonl append; use submissions.jsonl record mtime or run_record mtime
  const runRecMtime = fs.statSync(runRecPath).mtimeMs;
  const tsMs = Date.parse(rec.timestamp_utc.endsWith('Z') ? rec.timestamp_utc : rec.timestamp_utc + 'Z');
  const cutoffMs = runRecMtime; // precise ms when round completed and lineage written
  const tSessions = subagents.filter(s => {
    const label = s.desc?.label || '';
    const m = label.match(/Formal HL track (\d) batch (\d)/);
    return m && `track${m[1]}` === t.track;
  }).sort((a, b) => a.meta.createdAt - b.meta.createdAt);

  let agg = { sessions_started_before_cutoff: 0, llm_calls_or_steps: 0, distinct_turns_sum: 0, tool_calls: 0,
              inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, totalTokens: 0, nonCachedTokens: 0 };
  const breakdown = [];
  for (const s of tSessions) {
    if (s.meta.createdAt > cutoffMs) continue;
    const evCut = s.events.filter(e => (e.time || 0) <= cutoffMs);
    const st = summarizeUsage(evCut);
    const stFull = summarizeUsage(s.events);
    agg.sessions_started_before_cutoff++;
    for (const k of ['llm_calls_or_steps','tool_calls','inputTokens','outputTokens','cacheReadTokens','totalTokens','nonCachedTokens']) agg[k] += st[k];
    agg.distinct_turns_sum += st.distinct_turns;
    breakdown.push({
      label: s.desc?.label, model: s.model?.model, created_utc: new Date(s.meta.createdAt).toISOString(),
      started_after_prev_cutoff_note: '', events_before_cutoff: st,
      full_session_tokens_if_finished: { totalTokens: stFull.totalTokens, nonCachedTokens: stFull.nonCachedTokens, steps: stFull.llm_calls_or_steps },
      session_finished_before_cutoff: (s.events.length ? s.events[s.events.length - 1].time || s.mtime : s.mtime) <= cutoffMs,
    });
  }
  // Lead orchestration tokens in window [firstFormalTs, cutoffMs]
  const leadWin = lead ? summarizeUsage(lead.events.filter(e => (e.time || 0) >= firstFormalTs && (e.time || 0) <= cutoffMs)) : null;

  // Wall time from formal start to cutoff
  const wallHours = (cutoffMs - firstFormalTs) / 3600000;
  out.tracks[t.track] = {
    target_round: t.roundId, cutoff_utc: new Date(cutoffMs).toISOString(), cutoff_iso_utc: rec.timestamp_utc + 'Z',
    best_cv_mae_at_target: (() => { const ok = jl.filter(r => r.mode==='formal' && r.track===t.track && r.timestamp_utc && (Date.parse(r.timestamp_utc.endsWith('Z') ? r.timestamp_utc : r.timestamp_utc+'Z') <= cutoffMs + 2000) && r.status==='ok' && r.cv_mae_ev); return Math.min(...ok.map(r => r.cv_mae_ev)); })(),
    wall_hours_since_first_formal_start: Number(wallHours.toFixed(3)),
    aggregate_formal_subagents: agg,
    lead_shared_orchestration_window: leadWin,
    per_session: breakdown,
  };
  console.log(`\n=== ${t.label} (${t.roundId}) cutoff=${new Date(cutoffMs).toISOString()} wall=${wallHours.toFixed(2)}h ===`);
  console.log('AGG:', JSON.stringify(agg));
  console.log('LEAD shared window:', leadWin ? JSON.stringify({steps: leadWin.llm_calls_or_steps, totalTokens: leadWin.totalTokens, nonCachedTokens: leadWin.nonCachedTokens}) : null);
  for (const b of breakdown) {
    console.log(`  - ${b.label} (${b.model}) finished_before_cutoff=${b.session_finished_before_cutoff}: steps=${b.events_before_cutoff.llm_calls_or_steps} totalTok=${b.events_before_cutoff.totalTokens} nonCacheTok=${b.events_before_cutoff.nonCachedTokens} (full session tok=${b.full_session_tokens_if_finished.totalTokens})`);
  }
}

// Pilot subagent usage (full sessions)
const pilotOut = [];
for (const s of subagents.filter(s => (s.desc?.label || '').startsWith('HL pilot'))) {
  const st = summarizeUsage(s.events);
  pilotOut.push({ label: s.desc.label, model: s.model?.model, ...st });
}
out.pilots = pilotOut;
fs.mkdirSync(path.join(ws, 'results'), { recursive: true }); fs.writeFileSync(path.join(ws, 'results/formal_agent_cost_stats.json'), JSON.stringify(out, null, 2));
console.log('\nSaved results/formal_agent_cost_stats.json');
