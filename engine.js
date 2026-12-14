/* 브라우저 전용 검색 엔진 — legalkr/retrieval.py + answer.py(AI 없는 경로)를 그대로 옮긴 것.
   서버 없이 동작하며, 질문은 이 기기 밖으로 전송되지 않는다.
   Python 쪽 로직을 바꾸면 여기도 같이 바꾸고 scripts/build_static.py 의 일치 검증(parity.json)으로 확인할 것. */
"use strict";
const LegalEngine = (() => {
  const ENDINGS = ["했습니다", "합니다", "입니다", "했는데", "하려는데", "하려고", "하는데", "합니까", "하나요", "인가요", "가능한가요",
    "되나요", "있나요", "해야", "해도", "하면", "했고", "해서", "으로", "에서", "에게", "까지", "부터", "하는", "했", "한", "할",
    "이나", "이고", "이", "가", "은", "는", "을", "를", "의", "에", "와", "과", "도", "로", "며", "고"];
  const ENDINGS_SORTED = ENDINGS.slice().sort((a, b) => b.length - a.length);  // 안정 정렬 = Python sorted(key=len, reverse=True)
  const STOPWORDS = new Set(["신고", "결과", "시간", "피해", "경기", "적발", "행위", "오늘", "내일", "어제", "알려주세요", "알려줘", "설명", "설명해줘", "추천", "추천해", "주세요", "해주세요", "어떻게", "어디까지", "가능", "가능한", "있습니다", "있는", "경우", "상황", "사람", "때문", "그냥", "계속", "현재", "지금", "합니다"]);
  const LEXICON = [
    ["체포", ["현행범", "긴급체포", "체포"]], ["검문", ["불심검문", "검문"]], ["음주", ["음주운전", "음주측정", "측정거부"]],
    ["폭행", ["폭행", "상해", "폭행죄"]], ["스토킹", ["스토킹", "스토킹범죄"]], ["가정폭력", ["가정폭력", "응급조치"]],
    ["압수", ["압수수색", "임의제출", "영장"]], ["수색", ["압수수색", "영장"]], ["보호", ["보호조치", "응급구호"]],
    ["무기", ["무기사용", "경찰장구"]], ["미란다", ["진술거부권", "체포이유"]], ["행패", ["주취소란", "경범죄"]],
    ["술", ["주취자", "음주"]], ["아동", ["아동학대"]], ["학대", ["아동학대"]], ["절도", ["절도", "야간주거침입"]]];
  const PENAL_RE = /징역|금고|벌금|구류/;
  const DISCLAIMER = "※ 참고용 정보입니다. 최종 판단은 현장 지휘 및 관련 지침을 따르세요.";
  const WORD = /[가-힣A-Za-z0-9]+/g;
  const K1 = 1.2, B = 0.75;

  let D = null, IDX = null;

  function uniq(arr) { const s = new Set(), o = []; for (const x of arr) if (!s.has(x)) { s.add(x); o.push(x); } return o; }
  const nows = s => s.replace(/\s+/g, "");

  function bigrams(text) {
    const out = [];
    for (const run of ((text || "").toLowerCase().match(WORD) || [])) {
      if (run.length === 1) out.push(run);
      else for (let i = 0; i < run.length - 1; i++) out.push(run.slice(i, i + 2));
    }
    return out;
  }

  function stems(q) {
    const out = [];
    for (let tok of (q.match(WORD) || [])) {
      for (const suf of ENDINGS_SORTED) {
        if (tok.endsWith(suf) && tok.length - suf.length >= 2) { tok = tok.slice(0, tok.length - suf.length); break; }
      }
      if (tok.length >= 2 && !STOPWORDS.has(tok)) {
        out.push(tok);
        if (tok.endsWith("죄") && tok.length >= 3) out.push(tok.slice(0, -1));
      }
    }
    return out;
  }

  function matchScenarios(q) {
    const s = nows(q);
    return D.scenarios.filter(sc => sc.triggers.some(t => s.includes(nows(t))));
  }

  function extractKeywords(q) {
    const kws = [];
    for (const sc of matchScenarios(q)) kws.push(...sc.keywords);
    for (const tok of stems(q)) {
      kws.push(tok);
      for (const [trig, exp] of LEXICON) if (tok.includes(trig)) kws.push(...exp);
    }
    return uniq(kws);
  }

  // ---- FTS5(unicode61) + bm25 재현: 문서 = 가중치만큼 반복한 bigram 토큰 열 ----
  function buildIndex(docs) {
    const post = new Map(), len = new Float64Array(docs.length);
    let total = 0;
    docs.forEach((parts, i) => {
      const tf = new Map(); let n = 0;
      for (const [text, w] of parts) {
        const bs = bigrams(text);
        for (let r = 0; r < w; r++) for (const b of bs) { tf.set(b, (tf.get(b) || 0) + 1); n++; }
      }
      len[i] = n; total += n;
      for (const [b, f] of tf) { let p = post.get(b); if (!p) post.set(b, p = []); p.push(i, f); }
    });
    return { post, len, avg: total / Math.max(docs.length, 1), N: docs.length };
  }

  function matchQuery(keywords, limit = 60) {
    const seen = new Set(), bs = [];
    for (const k of keywords) for (const b of bigrams(k)) if (!seen.has(b) && b.length === 2) { seen.add(b); bs.push(b); }
    return bs.slice(0, limit);
  }

  // 반환: Map(docIdx -> bm25) — FTS5와 같은 부호(작을수록 관련도 높음)
  function bm25(ix, terms) {
    const sc = new Map();
    for (const t of terms) {
      const p = ix.post.get(t); if (!p) continue;
      const n = p.length / 2;
      let idf = Math.log((ix.N - n + 0.5) / (n + 0.5)); if (idf <= 0) idf = 1e-6;
      for (let j = 0; j < p.length; j += 2) {
        const d = p[j], f = p[j + 1];
        const v = idf * (f * (K1 + 1)) / (f + K1 * (1 - B + B * ix.len[d] / ix.avg));
        sc.set(d, (sc.get(d) || 0) - v);
      }
    }
    return sc;
  }
  const topK = (entries, k) => entries.sort((a, b) => a[1] - b[1] || a[0] - b[0]).slice(0, k);

  function cov(keywords, hay) {
    const ks = keywords.filter(k => k.length >= 2);
    return ks.length ? ks.filter(k => hay.includes(k)).length / ks.length : 0;
  }

  const art = i => { const a = D.articles[i]; return [D.laws[a[0]], a[1], a[2] || "", a[3] || "", a[4] || ""]; };

  function searchLaws(keywords, priorLaws, n = 6) {
    const terms = matchQuery(keywords); if (!terms.length) return [];
    const s = bm25(IDX.a, terms);
    const rows = new Map();
    for (const [d, v] of topK([...s.entries()], 120)) rows.set(d, v);
    if (priorLaws.length) {
      const ps = new Set(priorLaws);
      const ent = [...s.entries()].filter(([d]) => ps.has(D.laws[D.articles[d][0]]));
      for (const [d, v] of topK(ent, 30)) if (!rows.has(d)) rows.set(d, v);
    }
    if (!rows.size) return [];
    const top = Math.max(...[...rows.values()].map(v => -v)) || 1.0;
    const scored = [];
    for (const [d, bm] of rows) {
      const [name, no, title, text, enf] = art(d);
      const c = cov(keywords, `${name} ${title} ${text}`), prior = priorLaws.includes(name);
      if (c === 0 && !prior) continue;
      const tHit = keywords.some(k => k.length >= 2 && title.includes(k));
      const tcore = title.replace(/\s|등$/g, "");
      const tExact = keywords.some(k => k.length >= 2 && (k === tcore || (tcore.startsWith(k) && k.length / Math.max(tcore.length, 1) >= 0.5)));
      const score = 0.45 * (-bm / top) + 0.35 * c + 0.15 * tHit + 0.3 * tExact + 0.25 * prior;
      scored.push([score, [name, no, title, text, enf]]);
    }
    scored.sort((a, b) => b[0] - a[0]);
    const out = [], per = {};
    for (const [, row] of scored) {
      if ((per[row[0]] || 0) >= 3) continue;
      per[row[0]] = (per[row[0]] || 0) + 1; out.push(row);
      if (out.length >= n) break;
    }
    return out;
  }

  function searchPrecs(keywords, n = 4) {
    const terms = matchQuery(keywords); if (!terms.length) return [];
    const rows = topK([...bm25(IDX.p, terms).entries()], 80);
    if (!rows.length) return [];
    const top = Math.max(...rows.map(r => -r[1])) || 1.0;
    const scored = [];
    for (const [d, bm] of rows) {
      const p = D.precs[d];  // case_no, court, decided, case_name, issues, summary, ref_laws
      const c = cov(keywords, `${p[3]} ${p[4]} ${p[5]} ${p[6]}`);
      if (c === 0) continue;
      const score = 0.5 * (-bm / top) + 0.35 * c + ((p[1] || "").includes("대법원") ? 0.1 : 0) + ((p[2] || "") >= "20150101" ? 0.05 : 0);
      scored.push([score, p.slice(0, 7)]);
    }
    scored.sort((a, b) => b[0] - a[0]);
    // 같은 판결이 다른 일련번호로 중복 등록된 경우: 사건번호+선고일 기준으로 한 번만 (retrieval.py 와 동일)
    const out = [], seen = new Set();
    for (const [, r] of scored) {
      const key = (r[0] || "").replace(/\s/g, "") + "|" + r[2];
      if (seen.has(key)) continue;
      seen.add(key); out.push(r);
      if (out.length >= n) break;
    }
    return out;
  }

  function relevant(kws, laws, precs) {
    const ks = kws.filter(k => k.length >= 2 && !STOPWORDS.has(k));
    const coreHit = (k, title) => { const t = nows(title || ""); return t.includes(k) && k.length / Math.max(t.length, 1) >= 0.25; };
    const criminal = l => D.field_laws.includes(l[0]) || PENAL_RE.test(l[3] || "");
    return laws.some(l => criminal(l) && ks.some(k => coreHit(k, l[2]))) || precs.some(p => ks.some(k => coreHit(k, p[3])));
  }

  function retrieve(q) {
    const kws = extractKeywords(q), scen = matchScenarios(q);
    const priors = uniq(scen.flatMap(s => s.laws));
    const laws = searchLaws(kws, priors), precs = searchPrecs(kws);
    if (!scen.length && !relevant(kws, laws, precs)) return [kws, [], []];
    return [kws, laws, precs];
  }

  function makeItem(id, v, kws) {
    let label, meta, hay, body;
    if (v.kind === "law") {
      label = `「${v.name}」 ${v.no}(${v.title})`; meta = `시행 ${v.enforce}`; hay = `${v.title} ${v.text}`;
      body = { text: v.text.slice(0, 1500), law_name: v.name, article_no: v.no };
    } else {
      label = `${v.court} ${v.case_no}`; meta = `선고 ${v.decided} · ${v.name}`; hay = `${v.name} ${v.issues} ${v.summary}`;
      body = { issues: v.issues.slice(0, 800), summary: v.summary.slice(0, 1500), case_no: v.case_no };
    }
    const matched = uniq(kws).filter(k => k.length >= 2 && hay.includes(k)).slice(0, 8);
    return { id, kind: v.kind, label, meta, relevance: "", matched, verified: true, ...body };
  }

  function renderItem(v) {
    if (v.kind === "law") return `「${v.name}」 ${v.no}(${v.title}) [시행 ${v.enforce}]\n   원문: ${v.text.slice(0, 500)}`;
    return `${v.court} ${v.case_no} (선고 ${v.decided}) ${v.name}\n   판시사항: ${v.issues.slice(0, 300)}\n   판결요지: ${v.summary.slice(0, 500)}`;
  }

  function ask(q) {
    q = (q || "").trim().slice(0, 500);
    const [kws, laws, precs] = retrieve(q);
    const asOf = D.meta.as_of;
    if (!laws.length && !precs.length)
      return { text: "확인된 근거 없음. 지휘 요청 또는 관련 지침 확인이 필요합니다.\n" + DISCLAIMER, keywords: kws, stats: {}, mode: "no_evidence",
        items: [], conclusion: "", cautions: [], need_confirm: true, as_of: asOf };
    const ev = [];
    laws.forEach(([name, no, title, text, enforce], i) => ev.push([`L${i + 1}`, { kind: "law", name, no, title, text, enforce }]));
    precs.forEach(([case_no, court, decided, name, issues, summary], i) =>
      ev.push([`P${i + 1}`, { kind: "prec", case_no, court, decided, name, issues: issues || "", summary: summary || "" }]));
    const body = ev.map(([, v]) => ` - ${renderItem(v)}`).join("\n\n");
    return { text: "(검색된 근거 원문만 표시, 상황 적합성은 직접 확인)\n\n" + body + "\n\n" + DISCLAIMER, keywords: kws, stats: {},
      mode: "evidence_only", items: ev.map(([id, v]) => makeItem(id, v, kws)), conclusion: "", cautions: [], need_confirm: false, as_of: asOf };
  }

  async function load(url) {
    const res = await fetch(url, { cache: "default" });
    if (!res.ok) throw new Error("데이터를 불러오지 못했습니다");
    D = await res.json();
    await new Promise(r => setTimeout(r));  // 화면 갱신 기회
    IDX = {
      a: buildIndex(D.articles.map(a => [[D.laws[a[0]], 1], [a[2] || "", 3], [a[3] || "", 1]])),
      p: buildIndex(D.precs.map(p => [[p[3], 2], [p[4], 2], [p[5], 1], [p[6], 1]])),
    };
    return { laws: D.laws.length, articles: D.articles.length, precs: D.precs.length, as_of: D.meta.as_of, llm: false, auth: false };
  }

  return { load, ask, retrieve, _internals: { stems, bigrams, extractKeywords } };
})();
if (typeof module !== "undefined") module.exports = LegalEngine;
