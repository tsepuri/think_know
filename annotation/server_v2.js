// Complement annotation server for CHILDES think/know tokens. Node built-ins only.
//
//   ADMIN_KEY=... PORT=8890 TLS_DIR=/etc/letsencrypt/live/stanford-cogsci.org node server.js
//
// Items come from data/items.json (scripts/make_annotation_items.py). Every annotator labels the
// overlap items (for inter-rater reliability), one every OVERLAP_EVERY items; every other item
// goes to a single annotator. Annotations are appended to data/annotations.jsonl; the latest
// line per (annotator, item) wins, so going back and relabelling is just another line.
//
// /review?key=REVIEW_KEY is a page comparing the human labels with the parsers' (data/model_labels.json,
// from scripts/export_model_labels.py). It is linked from nowhere and needs its own key, so
// annotators never see parser output.

const fs = require("fs");
const http = require("http");
const https = require("https");
const path = require("path");

const PORT = Number(process.env.PORT || 8890);
const ADMIN_KEY = process.env.ADMIN_KEY || "";
const REVIEW_KEY = process.env.REVIEW_KEY || "";
const OVERLAP_EVERY = Number(process.env.OVERLAP_EVERY || 3);
const LEASE_MS = 30 * 60 * 1000;
// PRIORITY=tsepuri:know serves that annotator's remaining overlap items of that verb next, back
// to back, before resuming the usual order (comma-separated for several annotators). Which
// unique items go to whom is unaffected.
const PRIORITY = new Map(String(process.env.PRIORITY || "").split(",").filter((s) => s.includes(":")).map((s) => s.split(":").map((x) => x.trim().toLowerCase())));
const DATA = path.join(__dirname, "data");
const LOG = path.join(DATA, "annotations.jsonl"); // two-label scheme; the old single-label log is data/annotations_v1.jsonl
// Every annotation has two required labels: how the verb's own clause is used (matrix) and what it
// takes as a complement (embedded; "none" when nothing follows).
const MATRIX = new Set(["declarative", "polar_question", "matrix_wh_question", "imperative", "parenthetical", "you_know_what", "unclear"]);
const EMBEDDED = new Set(["none", "declarative", "interrogative", "so", "infinitival", "NP", "PP", "unclear"]);

const items = JSON.parse(fs.readFileSync(path.join(DATA, "items.json"), "utf8"));
const byId = new Map(items.map((it) => [it.item, it]));
const overlap = items.filter((it) => it.overlap).map((it) => it.item);
const unique = items.filter((it) => !it.overlap).map((it) => it.item);
// items picked because the parsers disagree (scripts/add_disagreement_items.py): unique items,
// served before anything else (each to one annotator) until they are all labelled
const picked = unique.filter((i) => byId.get(i).source === "disagreement");
// unique items to double-code (data/recode.json, scripts/recode_items.py: tokens the parsers disagree on):
// once one coder has labelled one, it goes, ahead of everything else, to each coder in RECODERS who hasn't
const RECODE_PATH = path.join(DATA, "recode.json");
const recode = fs.existsSync(RECODE_PATH) ? JSON.parse(fs.readFileSync(RECODE_PATH, "utf8")).filter((i) => byId.has(i)) : [];
const RECODERS = new Set(String(process.env.RECODERS || "pp,tsepuri").split(",").map((s) => s.trim().toLowerCase()).filter(Boolean));

const latest = new Map(); // annotator -> Map(item -> annotation)
const labelledBy = new Map(); // unique item -> annotator who labelled it first
const leases = new Map(); // unique item -> {annotator, until}
const order = new Map(); // annotator -> items in the order they were first labelled

function record(a) {
  if (!latest.has(a.annotator)) latest.set(a.annotator, new Map());
  if (!order.has(a.annotator)) order.set(a.annotator, []);
  if (!latest.get(a.annotator).has(a.item)) order.get(a.annotator).push(a.item);
  latest.get(a.annotator).set(a.item, a);
  if (!byId.get(a.item).overlap && !labelledBy.has(a.item)) labelledBy.set(a.item, a.annotator);
}

if (fs.existsSync(LOG)) {
  for (const line of fs.readFileSync(LOG, "utf8").split("\n")) if (line.trim()) record(JSON.parse(line));
}

// labels from the old single-label scheme, read-only, so annotators can look back through them
const V1_LOG = path.join(DATA, "annotations_v1.jsonl");
const v1 = new Map(); // annotator -> Map(item -> annotation), latest wins
if (fs.existsSync(V1_LOG)) {
  for (const line of fs.readFileSync(V1_LOG, "utf8").split("\n")) {
    if (!line.trim()) continue;
    const a = JSON.parse(line);
    if (!byId.has(a.item)) continue;
    if (!v1.has(a.annotator)) v1.set(a.annotator, new Map());
    v1.get(a.annotator).delete(a.item);
    v1.get(a.annotator).set(a.item, a);
    // an item labelled under the old scheme is never served again as a new item (to anyone, if
    // it's a unique item); annotators can still open and relabel it from the old-scheme panel
    if (!byId.get(a.item).overlap && !labelledBy.has(a.item)) labelledBy.set(a.item, a.annotator);
  }
}

// items this annotator has labelled under either scheme
function doneSet(annotator) {
  return new Set([...(latest.get(annotator) || new Map()).keys(), ...(v1.get(annotator) || new Map()).keys()]);
}

function progress(annotator) {
  const done = doneSet(annotator), current = latest.get(annotator) || new Map();
  const doneOverlap = overlap.filter((i) => done.has(i)).length;
  return { done: current.size, oldOnly: done.size - current.size, doneOverlap, totalOverlap: overlap.length, uniqueLeft: unique.filter((i) => !labelledBy.has(i)).length };
}

function nextItem(annotator) {
  const done = doneSet(annotator);
  const now = Date.now();
  const second = RECODERS.has(annotator) && recode.find((i) => !done.has(i) && labelledBy.has(i));
  if (second) return second;
  const preferred = PRIORITY.get(annotator);
  const preferredOverlap = preferred && overlap.find((i) => !done.has(i) && byId.get(i).lemma === preferred);
  if (preferredOverlap) return preferredOverlap;
  const nextOverlap = overlap.find((i) => !done.has(i));
  const leased = (i) => leases.has(i) && leases.get(i).until >= now;
  const free = (i) => !labelledBy.has(i) && !leased(i);
  // a unique item this annotator was served but hasn't labelled yet (e.g. after a reload)
  const held = unique.find((i) => !labelledBy.has(i) && leased(i) && leases.get(i).annotator === annotator);
  const nextPicked = !held && picked.find(free);
  if (nextPicked) {
    leases.set(nextPicked, { annotator, until: now + LEASE_MS });
    return nextPicked;
  }
  if (nextOverlap && !held && done.size % OVERLAP_EVERY === 0) return nextOverlap;
  const nextUnique = held || unique.find(free);
  if (nextUnique) {
    leases.set(nextUnique, { annotator, until: now + LEASE_MS });
    return nextUnique;
  }
  return nextOverlap || null;
}

function publicItem(id, annotator) {
  const it = byId.get(id);
  const previous = (latest.get(annotator) || new Map()).get(id) || null;
  return { item: it.item, lemma: it.lemma, words: it.words, target: it.target, speaker: it.speaker, age_years: it.age_years, type: it.type, context: it.context, previous };
}

function csv(rows) {
  const cols = ["annotator", "item", "matrix", "embedded", "unsure", "notes", "ms", "time"];
  const cell = (v) => (v === undefined || v === null ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  return [cols.join(","), ...rows.map((r) => cols.map((c) => cell(r[c])).join(","))].join("\n") + "\n";
}

function send(res, status, body, type = "application/json") {
  res.writeHead(status, { "Content-Type": type, "Cache-Control": "no-store" });
  res.end(type === "application/json" ? JSON.stringify(body) : body);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let body = "";
    req.on("data", (chunk) => {
      body += chunk;
      if (body.length > 1e5) req.destroy();
    });
    req.on("end", () => {
      try { resolve(JSON.parse(body || "{}")); } catch (e) { reject(e); }
    });
  });
}

const cleanName = (s) => String(s || "").trim().toLowerCase().replace(/[^a-z0-9_.-]/g, "").slice(0, 40);

async function handle(req, res) {
  const url = new URL(req.url, "http://x");
  const annotator = cleanName(url.searchParams.get("annotator"));
  if (req.method === "GET" && (url.pathname === "/" || url.pathname === "/index.html")) {
    return send(res, 200, fs.readFileSync(path.join(__dirname, "public", "index.html")), "text/html; charset=utf-8");
  }
  if (req.method === "GET" && url.pathname === "/api/next") {
    if (!annotator) return send(res, 400, { error: "annotator required" });
    const id = nextItem(annotator);
    return send(res, 200, { progress: progress(annotator), item: id && publicItem(id, annotator) });
  }
  if (req.method === "GET" && url.pathname === "/api/item") {
    const id = url.searchParams.get("item");
    if (!annotator || !byId.has(id)) return send(res, 400, { error: "bad request" });
    return send(res, 200, { progress: progress(annotator), item: publicItem(id, annotator) });
  }
  if (req.method === "GET" && url.pathname === "/api/history") {
    if (!annotator) return send(res, 400, { error: "annotator required" });
    const done = latest.get(annotator) || new Map();
    const history = (order.get(annotator) || []).map((id) => {
      const it = byId.get(id), a = done.get(id);
      return { item: id, lemma: it.lemma, words: it.words, target: it.target, matrix: a.matrix, embedded: a.embedded, unsure: a.unsure, notes: a.notes, time: a.time };
    });
    return send(res, 200, { history });
  }
  if (req.method === "GET" && url.pathname === "/api/history_v1") {
    if (!annotator) return send(res, 400, { error: "annotator required" });
    const history = [...(v1.get(annotator) || new Map()).values()].map((a) => {
      const it = byId.get(a.item);
      return { item: a.item, lemma: it.lemma, words: it.words, target: it.target, label: a.label, polar: a.polar, unsure: a.unsure, notes: a.notes, time: a.time };
    });
    return send(res, 200, { history });
  }
  if (req.method === "POST" && url.pathname === "/api/annotate") {
    const b = await readBody(req);
    const a = {
      annotator: cleanName(b.annotator), item: String(b.item), matrix: String(b.matrix), embedded: String(b.embedded), unsure: Boolean(b.unsure),
      notes: String(b.notes || "").slice(0, 1000), ms: Number(b.ms) || null, time: new Date().toISOString(),
    };
    if (!a.annotator || !byId.has(a.item) || !MATRIX.has(a.matrix) || !EMBEDDED.has(a.embedded)) return send(res, 400, { error: "bad annotation" });
    fs.appendFileSync(LOG, JSON.stringify(a) + "\n");
    record(a);
    return send(res, 200, { ok: true, progress: progress(a.annotator) });
  }
  if (req.method === "GET" && url.pathname.startsWith("/api/export")) {
    if (!ADMIN_KEY || url.searchParams.get("key") !== ADMIN_KEY) return send(res, 403, { error: "forbidden" });
    const rows = [...latest.values()].flatMap((m) => [...m.values()]);
    if (url.pathname === "/api/export.csv") return send(res, 200, csv(rows), "text/csv; charset=utf-8");
    const summary = Object.fromEntries([...latest.keys()].map((a) => [a, progress(a)]));
    return send(res, 200, { summary, unlabelledUnique: unique.length - labelledBy.size, annotations: rows });
  }
  if (req.method === "GET" && (url.pathname === "/review" || url.pathname === "/api/review")) {
    // a wrong key looks like any other unknown path
    if (!REVIEW_KEY || url.searchParams.get("key") !== REVIEW_KEY) return send(res, 404, { error: "not found" });
    if (url.pathname === "/review") return send(res, 200, fs.readFileSync(path.join(__dirname, "public", "review.html")), "text/html; charset=utf-8");
    const modelsPath = path.join(DATA, "model_labels.json");
    const models = fs.existsSync(modelsPath) ? JSON.parse(fs.readFileSync(modelsPath, "utf8")) : { parsers: {}, items: {} };
    const labels = [...latest.values()].flatMap((m) => [...m.values()]);
    const labelled = new Set(labels.map((a) => a.item));
    const reviewed = items.filter((it) => labelled.has(it.item)).map((it) => ({ ...publicItem(it.item, ""), overlap: it.overlap, models: models.items[it.item] || null }));
    return send(res, 200, { parsers: models.parsers, items: reviewed, labels });
  }
  send(res, 404, { error: "not found" });
}

const listener = (req, res) => handle(req, res).catch((e) => send(res, 500, { error: String(e) }));
const tls = process.env.TLS_DIR;
const server = tls
  ? https.createServer({ key: fs.readFileSync(path.join(tls, "privkey.pem")), cert: fs.readFileSync(path.join(tls, "fullchain.pem")) }, listener)
  : http.createServer(listener);
server.listen(PORT, () => console.log(`${items.length} items (${overlap.length} overlap, ${picked.length} disagreement, ${recode.length} to double-code) on ${tls ? "https" : "http"}://localhost:${PORT}` +
  (PRIORITY.size ? `; priority ${[...PRIORITY].map(([a, l]) => `${a}:${l}`).join(", ")}` : "")));
