(function () {
  const D = window.NMT_DATA;
  const MODE = (window.APP_CONFIG || {}).mode || "static";
  const $ = (s, r = document) => r.querySelector(s);
  const fmt = n => n.toLocaleString("en-US");
  const langByCode = Object.fromEntries(D.langs.map(l => [l.code, l]));
  const M = {}; // M[system][lang][dir] -> metric row
  D.metrics.forEach(m => { ((M[m.system] ||= {})[m.lang] ||= {})[m.dir] = m; });
  const get = (sys, lang, dir) => (((M[sys] || {})[lang] || {})[dir]) || null;
  const mean = arr => arr.reduce((a, b) => a + b, 0) / arr.length;

  /* ───────── Hero stats ───────── */
  const m3All = D.metrics.filter(m => m.system === "m3").map(m => m.chrf);
  const m1All = D.metrics.filter(m => m.system === "m1").map(m => m.chrf);
  const wins = D.significance.filter(s => s.a === "m3" && s.b === "m1" && s.lo > 0).length;
  const totalPairs = D.langs.reduce((a, l) => a + l.cleanPairs, 0);
  $("#heroStats").innerHTML = [
    [D.langs.length, "languages, 22 translation directions"],
    [fmt(totalPairs), "cleaned sentence pairs"],
    [mean(m3All).toFixed(1), "mean chrF++ of our best model"],
    [`${wins} / 22`, "directions where it beats training from scratch"],
  ].map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join("");

  /* ───────── Research questions ───────── */
  const RQ = [
    ["RQ1", "Does a pretrained model beat training from scratch?", "M1 vs M3"],
    ["RQ2", "Does fine-tuning still help for languages the pretrained model already knows?", "M2 vs M3"],
    ["RQ3", "Does one multilingual model help the smaller languages, compared with one model per language?", "M3 vs M4"],
    ["RQ4", "How do data size, domain and script affect quality?", "analysis of M3"],
  ];
  $("#rqList").innerHTML = RQ.map(([t, q, c]) =>
    `<div class="card rq"><span class="rq-tag">${t}</span><p>${q}<br><small>${c}</small></p></div>`).join("");

  /* ───────── Data table ───────── */
  const maxPairs = Math.max(...D.langs.map(l => l.cleanPairs));
  $("#dataTable tbody").innerHTML = D.langs.map(l => `
    <tr>
      <td><strong>${l.name}</strong></td>
      <td>${l.script}</td>
      <td><span class="cat">${l.category}</span></td>
      <td class="dom">${l.domain}</td>
      <td class="num"><div class="bar-cell"><div class="bar-track"><div class="bar-fill" style="width:${(l.cleanPairs / maxPairs * 100).toFixed(1)}%"></div></div>${fmt(l.cleanPairs)}</div></td>
      <td class="num">${fmt(l.train)}</td><td class="num">${fmt(l.dev)}</td><td class="num">${fmt(l.test)}</td>
    </tr>`).join("");
  const mteiLang = langByCode.mtei;
  if (mteiLang && mteiLang.unkPct != null) $("#meiteiUnk").textContent = mteiLang.unkPct.toFixed(1) + "%";

  /* ───────── Models ───────── */
  const MODELS = [
    ["m1", "M1", "Transformer from scratch", "61M parameters (6+6 layers), own 32k SentencePiece vocabulary, trained on all 11 languages in both directions.", "Dropout 0.3, label smoothing 0.1"],
    ["m2", "M2", "NLLB-200, zero-shot", "The pretrained NLLB-200 distilled 600M model with no training, tested only on the three languages it already knows.", "Assamese, Mizo, Manipuri"],
    ["m3", "M3", "NLLB-200, fine-tuned", "The same model fine-tuned on all 11 languages in both directions. New language codes were added for the 8 it did not know.", "Our main model · Adafactor, bf16"],
    ["m4", "M4", "NLLB-200, one per language", "Four separate models, each fine-tuned on a single language, to test whether sharing across languages helps.", "Assamese, Mizo, Bodo, Kokborok"],
  ];
  const mcol = { m1: "#c3d3d4", m2: "#9ccbc7", m3: "#2f8f8b", m4: "#6f8fb0" };
  $("#modelGrid").innerHTML = MODELS.map(([k, tag, name, text, small]) =>
    `<div class="card model" style="border-top-color:${mcol[k]}"><span class="tag">${tag}</span><h4>${name}</h4><p>${text}</p><small>${small}</small></div>`).join("");

  /* ───────── Results table ───────── */
  const METRICS = {
    chrf:   { better: "max", note: "chrF++ compares character n-grams (higher is better). It is our primary metric because it works well for languages with long, inflected words." },
    spbleu: { better: "max", note: "spBLEU is BLEU computed on SentencePiece tokens (higher is better), the variant used for NLLB. Meitei is scored in Bengali script." },
    ter:    { better: "min", note: "TER counts the edits needed to turn the output into the reference (lower is better)." },
    comet:  { better: "max", note: "COMET is a learned quality metric (higher is better). It is only computed into English, because it has not seen most of these languages." },
  };
  let metric = "chrf", dir = "en-xx";
  const SYS = ["m1", "m2", "m3", "m4"];

  function renderResults() {
    const spec = METRICS[metric];
    $("#metricNote").textContent = spec.note;
    const noComet = metric === "comet" && dir === "en-xx";
    const body = [];
    const colVals = { m1: [], m2: [], m3: [], m4: [] };
    D.langs.forEach(l => {
      const vals = SYS.map(s => { const r = get(s, l.code, dir); return r ? r[metric] : null; });
      const present = vals.filter(v => v != null);
      const best = present.length ? (spec.better === "max" ? Math.max(...present) : Math.min(...present)) : null;
      const cells = SYS.map((s, i) => {
        const v = vals[i];
        if (v == null) return `<td class="num na">–</td>`;
        colVals[s].push(v);
        const r = get(s, l.code, dir);
        const ci = metric === "chrf" ? `<span class="ci">${r.lo.toFixed(1)} – ${r.hi.toFixed(1)}</span>` : "";
        const txt = v.toFixed(1);
        return `<td class="num">${v === best && present.length > 1 ? `<span class="best">${txt}</span>` : txt}${ci}</td>`;
      }).join("");
      body.push(`<tr><td><strong>${l.name}</strong></td>${cells}</tr>`);
    });
    $("#resultTable tbody").innerHTML = noComet
      ? `<tr><td colspan="5" class="na" style="padding:28px;text-align:center">COMET is only available when translating into English. Switch to “X → English”.</td></tr>`
      : body.join("");
    // M2 and M4 cover only some languages, so also show M3 on exactly those languages for a fair comparison.
    const m3Same = s => {
      const v = D.langs.filter(l => get(s, l.code, dir)).map(l => get("m3", l.code, dir)[metric]);
      return v.length ? mean(v) : null;
    };
    $("#resultTable tfoot").innerHTML = noComet ? "" :
      `<tr><td>Mean</td>${SYS.map(s => colVals[s].length
        ? `<td class="num">${mean(colVals[s]).toFixed(1)}<span class="ci">${colVals[s].length} languages</span></td>` : `<td class="num na">–</td>`).join("")}</tr>
       <tr><td>M3 on the same languages</td>${SYS.map(s => (s === "m2" || s === "m4") && m3Same(s) != null
        ? `<td class="num">${m3Same(s).toFixed(1)}</td>` : `<td></td>`).join("")}</tr>`;
    renderBars(); // the bar chart follows the chosen direction
  }

  /* ───────── Charts ───────── */
  const seriesOn = { m1: true, m2: false, m3: true, m4: false };
  const SERIES_LABEL = { m1: "M1 scratch", m2: "M2 zero-shot", m3: "M3 fine-tuned", m4: "M4 per-language" };
  function renderChips() {
    $("#seriesChips").innerHTML = SYS.map(s =>
      `<button class="chip ${seriesOn[s] ? "on" : ""}" data-s="${s}"><span class="dot s-${s}"></span>${SERIES_LABEL[s]}</button>`).join("");
  }
  function renderBars() {
    const series = SYS.filter(s => seriesOn[s]).map(s => ({ key: s, label: SERIES_LABEL[s] }));
    const rowsData = D.langs.map(l => ({
      label: l.name,
      values: Object.fromEntries(SYS.map(s => { const r = get(s, l.code, dir); return [s, r ? r.chrf : null]; })),
    }));
    $("#barsTitle").textContent = `chrF++ by language · ${dir === "en-xx" ? "English → X" : "X → English"}`;
    if (series.length) Charts.barRows($("#chartBars"), rowsData, series);
    else $("#chartBars").innerHTML = `<p class="muted">Select at least one model.</p>`;
  }
  function renderForest() {
    const items = D.significance.filter(s => s.a === "m3" && s.b === "m4")
      .map(s => ({ label: `${langByCode[s.lang].name} ${s.dir === "en-xx" ? "EN→X" : "X→EN"}`, delta: s.delta, lo: s.lo, hi: s.hi }));
    Charts.forest($("#chartForest"), items);
  }
  function renderScatter() {
    const mk = d => D.langs.map(l => ({ x: l.train, y: get("m3", l.code, d).chrf, label: l.name }));
    Charts.scatter($("#chartScatter"), [
      { name: "English → X", color: "#2f8f8b", points: mk("en-xx") },
      { name: "X → English", color: "#6f8fb0", points: mk("xx-en") },
    ]);
  }

  /* ───────── Findings ───────── */
  const mni = (s, d) => get(s, "mni", d).chrf;
  const gains = D.langs.map(l => ({ n: l.name, g: get("m3", l.code, "xx-en").chrf - get("m1", l.code, "xx-en").chrf }))
    .sort((a, b) => b.g - a.g);
  const FINDINGS = [
    ["RQ1", "Pretraining helps", `Fine-tuned NLLB beats the scratch model by ${(mean(m3All) - mean(m1All)).toFixed(1)} chrF++ on average and wins ${wins} of 22 directions. The gain is largest into English, up to +${gains[0].g.toFixed(1)} (${gains[0].n}), where the model can use what it learned about English.`],
    ["RQ2", "Fine-tuning helps even known languages", `English into Manipuri improves from ${mni("m2", "en-xx").toFixed(1)} (zero-shot) to ${mni("m3", "en-xx").toFixed(1)} chrF++, although NLLB already knew the language. M3 beats zero-shot in all 6 directions it was tested on.`],
    ["RQ3", "Sharing helps small languages", "The multilingual model is significantly better for both small languages tested, Bodo (+2.2 to +3.4) and Kokborok (+0.9 to +2.4). The two largest languages do slightly better with their own model (−0.3 to −1.2): transfer versus interference."],
    ["RQ4", "Data size is not the main driver", "Bodo (11k pairs) scores highest while Nyishi (48k) is among the lowest. Domain and style matter more: Nyishi and Tagin are mostly very short sentences and dictionary entries."],
    ["Caveat", "Where the best model loses", "On English → Nyishi the scratch model wins by 3.7 chrF++. M3 had seen Nyishi for about two epochs and M1 about eight times more often. Finishing M3's third epoch is the obvious next step."],
    ["Decoding", "Repetition blocking matters", "Without it, M3 looped on 4.4% of Tagin test sentences. Blocking repeated 4-grams, chosen on the dev set, raised English → Tagin from 27.5 to 31.0 chrF++."],
  ];
  $("#findingGrid").innerHTML = FINDINGS.map(([t, h, p]) =>
    `<div class="card finding"><span class="tag">${t}</span><h4>${h}</h4><p>${p}</p></div>`).join("");

  /* ───────── Wire up controls ───────── */
  function seg(id, cb) {
    $(id).addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      $(id).querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
      cb(b.dataset.v);
    });
  }
  seg("#metricSeg", v => { metric = v; renderResults(); });
  seg("#dirSeg", v => { dir = v; renderResults(); });
  $("#seriesChips").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    seriesOn[b.dataset.s] = !seriesOn[b.dataset.s];
    renderChips(); renderBars();
  });
  renderChips(); renderResults(); renderForest(); renderScatter();

  /* ───────── Translator ───────── */
  const EXAMPLES = [
    "Where is the nearest hospital?",
    "The farmers are preparing their fields before the rains.",
    "Please drink clean water and wash your hands.",
    "Education is the key to a better future.",
    "The festival will be celebrated in the village next week.",
  ];
  const st = { lang: "as", dir: "en-xx", ready: false, busy: false, last: "" };
  const langSel = $("#langSel"), srcText = $("#srcText"), outText = $("#outText"), errorMsg = $("#errorMsg");
  langSel.innerHTML = D.langs.map(l => `<option value="${l.code}">${l.name} (${l.script})</option>`).join("");

  const scriptHint = l => (l.code === "mtei" ? "Meitei Mayek script" : `${l.script} script`);
  function renderTranslatorLabels() {
    const l = langByCode[st.lang];
    const fromEn = st.dir === "en-xx";
    $("#fromBox").textContent = fromEn ? "English" : l.name;
    $("label[for=langSel]").textContent = fromEn ? "To" : "From (language)";
    $("#srcLabel").textContent = fromEn ? "English" : `${l.name} · ${scriptHint(l)}`;
    $("#tgtLabel").textContent = fromEn ? `${l.name} · ${scriptHint(l)}` : "English";
    srcText.placeholder = fromEn ? "Type or paste English text here" : `Type or paste ${l.name} text here (${scriptHint(l)})`;
    $("#exampleChips").innerHTML = fromEn ? EXAMPLES.map(t => `<button class="chip" data-t="${t}">${t}</button>`).join("") : "";
    const r = get("m3", st.lang, st.dir);
    if (r) {
      const q = r.chrf >= 50 ? "one of the stronger directions" : r.chrf >= 40 ? "moderate quality" : "one of the weaker directions, so expect mistakes";
      $("#qualityHint").textContent = `On our test set this direction scores ${r.chrf.toFixed(1)} chrF++ (${q}).`;
    }
  }
  function setOutput(text, empty) {
    outText.textContent = text; outText.classList.toggle("empty", !!empty);
    $("#copyBtn").disabled = $("#reuseBtn").disabled = !!empty || !text;
  }
  const showError = msg => { errorMsg.hidden = !msg; errorMsg.textContent = msg || ""; };
  const PLACEHOLDER = "Translation appears here";

  langSel.addEventListener("change", () => { st.lang = langSel.value; renderTranslatorLabels(); setOutput(PLACEHOLDER, true); });
  $("#swapBtn").addEventListener("click", () => {
    st.dir = st.dir === "en-xx" ? "xx-en" : "en-xx"; renderTranslatorLabels(); setOutput(PLACEHOLDER, true);
  });
  srcText.addEventListener("input", () => { $("#charCount").textContent = `${srcText.value.length} / 1000`; });
  $("#exampleChips").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    srcText.value = b.dataset.t; srcText.dispatchEvent(new Event("input"));
  });
  $("#copyBtn").addEventListener("click", () => {
    if (navigator.clipboard) navigator.clipboard.writeText(st.last);
    $("#copyBtn").textContent = "Copied"; setTimeout(() => { $("#copyBtn").textContent = "Copy"; }, 1200);
  });
  $("#reuseBtn").addEventListener("click", () => {
    const t = st.last; st.dir = st.dir === "en-xx" ? "xx-en" : "en-xx"; renderTranslatorLabels();
    srcText.value = t; srcText.dispatchEvent(new Event("input")); setOutput(PLACEHOLDER, true);
  });

  async function translate() {
    const text = srcText.value.trim();
    if (!text || st.busy || !st.ready) return;
    st.busy = true; showError("");
    const btn = $("#translateBtn"); btn.disabled = true; btn.textContent = "Translating…";
    setOutput("Translating…", true); $("#timing").textContent = "";
    try {
      const res = await fetch("/api/translate", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, lang: st.lang, direction: st.dir }),
      });
      const j = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(typeof j.detail === "string" ? j.detail : `Server returned ${res.status}`);
      st.last = j.translation; setOutput(j.translation, false);
      $("#timing").textContent = `${j.seconds.toFixed(1)} s · ${j.device}`;
    } catch (err) {
      setOutput(PLACEHOLDER, true); showError(err.message);
    } finally { st.busy = false; btn.textContent = "Translate"; btn.disabled = !st.ready; }
  }
  $("#translateBtn").addEventListener("click", translate);
  srcText.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") translate(); });

  function setStatus(kind, pill, text) {
    const p = $("#statusPill"); p.textContent = pill; p.className = "pill " + kind; $("#statusText").textContent = text || "";
  }
  async function pollHealth() {
    try {
      const j = await (await fetch("/api/health", { cache: "no-store" })).json();
      if (j.status === "ready") {
        st.ready = true; $("#translateBtn").disabled = false; $("#translatorCard").classList.remove("disabled");
        setStatus(j.demo ? "warn" : "ready", j.demo ? "Demo mode" : "Model ready",
          j.demo ? "Placeholder output only, no model loaded. Start without --demo for real translations." : `${j.model} · running on ${j.device}`);
        return;
      }
      if (j.status === "error") { setStatus("warn", "Model failed to load", j.message || ""); return; }
      setStatus("", "Loading model…", j.message || "The first launch downloads the model from Hugging Face, which can take a few minutes.");
    } catch (e) {
      setStatus("warn", "Server not reachable", "Is the local app still running?");
    }
    setTimeout(pollHealth, 2000);
  }

  renderTranslatorLabels(); setOutput(PLACEHOLDER, true);
  $("#translateBtn").disabled = true; $("#translatorCard").classList.add("disabled");
  if (MODE === "live") {
    setStatus("", "Connecting…"); pollHealth();
  } else {
    $("#localHowto").hidden = false;
    setStatus("warn", "Showcase version", "Preview only. The live translator runs in the local app.");
  }
})();
