"use strict";

const $ = (id) => document.getElementById(id);

function defaultFields() {
  return [
    { name: "mutation", description: "Amino-acid substitution, e.g. E327G" },
    { name: "protein", description: "Protein or gene the mutation occurs in" },
    { name: "effect", description: "Reported effect of the mutation (null if not stated)" },
  ];
}

function addField(containerId, name = "", description = "") {
  const container = $(containerId);
  const row = document.createElement("div");
  row.className = "row";
  const nameInput = document.createElement("input");
  nameInput.type = "text";
  nameInput.placeholder = "field_name";
  nameInput.className = "field-name";
  nameInput.value = name;
  const descInput = document.createElement("input");
  descInput.type = "text";
  descInput.placeholder = "description";
  descInput.className = "field-desc";
  descInput.value = description;
  const removeBtn = document.createElement("button");
  removeBtn.textContent = "×";
  removeBtn.className = "secondary";
  removeBtn.onclick = () => row.remove();
  row.append(nameInput, descInput, removeBtn);
  container.appendChild(row);
}

function readFields(containerId) {
  const fields = [];
  for (const row of $(containerId).children) {
    const name = row.querySelector(".field-name").value.trim();
    const description = row.querySelector(".field-desc").value.trim();
    if (name && description) fields.push({ name, description });
  }
  return fields;
}

function buildContext(goalId, fieldsId, multiId) {
  return {
    goal: $(goalId).value.trim(),
    fields: readFields(fieldsId),
    multi_record: $(multiId).checked,
  };
}

async function api(method, url, body, isForm) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    if (isForm) {
      options.body = body;
    } else {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
  }
  const resp = await fetch(url, options);
  const text = await resp.text();
  let data;
  try { data = JSON.parse(text); } catch { data = text; }
  if (!resp.ok) throw new Error(typeof data === "string" ? data : JSON.stringify(data));
  return data;
}

async function checkHealth() {
  try {
    const h = await api("GET", "/api/health");
    const ok = h.db_ok;
    $("health").innerHTML =
      `db: <span class="${ok ? "ok" : "bad"}">${ok ? "ok" : "error"}</span>` +
      ` · llm: <span class="${h.llm_configured ? "ok" : "bad"}">${h.llm_configured ? "configured" : "NOT configured"}</span>`;
  } catch (e) {
    $("health").textContent = "health check failed";
  }
}

async function submitPdf() {
  const files = $("pdf-files").files;
  if (!files.length) return alert("choose at least one PDF");
  const context = buildContext("pdf-goal", "pdf-fields", "pdf-multi");
  if (!context.goal) return alert("goal is required");
  if (!context.fields.length) return alert("at least one field is required");
  const form = new FormData();
  for (const f of files) form.append("files", f);
  form.append("context", JSON.stringify(context));
  const ds = $("pdf-dataset").value.trim();
  if (ds) form.append("dataset_name", ds);
  form.append("log_prompts", $("pdf-logprompts").checked);
  try {
    const result = await api("POST", "/api/runs/pdf", form, true);
    $("mon-run").value = result.run_id;
    watchRun();
  } catch (e) {
    alert("run failed to start: " + e.message);
  }
}

async function submitQuery() {
  const body = {
    query: $("q-query").value.trim(),
    context: buildContext("q-goal", "q-fields", "q-multi"),
  };
  if (!body.query) return alert("query is required");
  if (!body.context.goal) return alert("goal is required");
  if (!body.context.fields.length) return alert("at least one field is required");
  const ds = $("q-dataset").value.trim();
  if (ds) body.dataset_name = ds;
  body.log_prompts = $("q-logprompts").checked;
  try {
    const result = await api("POST", "/api/runs", body);
    $("mon-run").value = result.run_id;
    watchRun();
  } catch (e) {
    alert("run failed to start: " + e.message);
  }
}

let watchTimer = null;
let lastEventId = 0;

function watchRun() {
  const runId = $("mon-run").value.trim();
  if (!runId) return alert("enter a run_id");
  lastEventId = 0;
  $("mon-events").innerHTML = "";
  $("mon-result").textContent = "waiting…";
  if (watchTimer) clearInterval(watchTimer);
  watchTimer = setInterval(pollRun, 2000);
  pollRun();
}

async function pollRun() {
  const runId = $("mon-run").value.trim();
  if (!runId) return;
  try {
    const ev = await api("GET", `/api/runs/${runId}/events?since=${lastEventId}`);
    for (const event of ev.events) {
      lastEventId = Math.max(lastEventId, event.id || 0);
      const div = document.createElement("div");
      div.className = "event " + (event.severity || "info");
      const ts = (event.timestamp || "").replace("T", " ").slice(0, 19);
      div.innerHTML =
        `<span class="ts">${ts}</span><span class="stage">${event.stage}</span>` +
        `<span>${escapeHtml(event.message)}</span>`;
      $("mon-events").appendChild(div);
      $("mon-events").scrollTop = $("mon-events").scrollHeight;
    }
    const result = await api("GET", `/api/runs/${runId}`);
    $("mon-status").textContent = "status: " + result.status;
    if (["completed", "partial", "failed", "cancelled"].includes(result.status)) {
      $("mon-result").textContent = JSON.stringify(result, null, 2);
      clearInterval(watchTimer);
      watchTimer = null;
    }
  } catch (e) {
    $("mon-status").textContent = "poll error: " + e.message;
  }
}

async function cancelRun() {
  const runId = $("mon-run").value.trim();
  if (!runId) return alert("enter a run_id");
  try {
    await api("POST", `/api/runs/${runId}/cancel`);
    $("mon-status").textContent = "cancel requested";
  } catch (e) {
    alert("cancel failed: " + e.message);
  }
}

async function createDataset() {
  const name = $("ds-name").value.trim();
  if (!name) return alert("dataset name is required");
  const goal = $("ds-goal").value.trim() || "dataset fields";
  const fields = readFields($("pdf-fields").children.length ? "pdf-fields" : "q-fields");
  const payload = {
    name,
    fields: fields.length ? fields : defaultFields(),
  };
  try {
    await api("POST", "/api/datasets", payload);
    loadDatasets();
  } catch (e) {
    alert("create failed: " + e.message);
  }
}

async function loadDatasets() {
  try {
    const data = await api("GET", "/api/datasets");
    const rows = data.datasets
      .map(
        (d) =>
          `<tr><td>${escapeHtml(d.name)}</td><td>${d.row_count}</td>` +
          `<td>${escapeHtml((d.fields || []).map((f) => f.name).join(", "))}</td></tr>`
      )
      .join("");
    $("ds-list").innerHTML =
      "<table><tr><th>name</th><th>rows</th><th>fields</th></tr>" + rows.join("") + "</table>";
  } catch (e) {
    $("ds-list").textContent = "failed to load datasets: " + e.message;
  }
}

async function viewRecords() {
  const name = $("ds-view").value.trim();
  if (!name) return alert("enter a dataset name");
  try {
    const data = await api("GET", `/api/datasets/${encodeURIComponent(name)}/records?limit=200`);
    $("ds-records").textContent = JSON.stringify(data, null, 2);
  } catch (e) {
    $("ds-records").textContent = "failed: " + e.message;
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

// For Testing purposes!!!
addField("pdf-fields", "mutation", "Amino-acid substitution as [RefAA][Position][MutAA], e.g. E327G. No protein or gene prefix. Must match regex ^[A-Z]\\d+[A-Z]$.");
addField("pdf-fields", "protein", "Viral protein carrying the mutation. Must be exactly one of: HA, NA, M1, M2, NS1, NS2, NP, PA, PB1, PB2.");
addField("pdf-fields", "Subtype", "Virus subtype or serotype exactly as reported in the article, e.g. H3N2, H9N2, B/Victoria.");
addField("pdf-fields", "Host", "Natural host of the virus isolate in which the mutation was observed, selected, or experimentally tested, e.g. Human, Avian, Swine, Equine, Canine. Do not use laboratory cell lines or animal models. Multiple hosts must be separated with '/'.");
addField("pdf-fields", "Neutral_AA", "Single-letter amino acid corresponding to a neutral phenotypic effect according to the article. Must match regex ^[A-Z]$.");
addField("pdf-fields", "Negative_AA", "Single-letter amino acid corresponding to a negative phenotypic effect according to the article. Must match regex ^[A-Z]$.");
addField("pdf-fields", "Effects", "Effects explicitly stated or clearly demonstrated in the article. Must be exactly one of: Antigenic Drift, Virulence, Host Specificity Shift, Mild Drug Resistance, Strong Drug Resistance, Other.");
addField("pdf-fields", "Interaction", "Type of interaction involving the mutation studied or described in the article. Must be exactly one of: none, antibody, hostProtein, drug, nucleic_acids, other.");
addField("pdf-fields", "Comments", "One or two concise sentences summarizing the effects of the specific mutation.");
addField("pdf-fields", "strain_neutral", "Name of the strain or isolate carrying the wildtype (neutral) amino acid at this position, exactly as written in the article, e.g. A/Puerto Rico/8/1934.");
addField("pdf-fields", "strain_mutant", "Name of the strain or isolate explicitly stated in the article as carrying the mutant amino acid at the relevant position, exactly as written in the article, e.g. A/duck/Hong Kong/301/1978.");
addField("pdf-fields", "strain_neutral_year", "Year in which the reference strain carrying the neutral amino acid was collected. Digits only.");
addField("pdf-fields", "strain_mutant_year", "Year in which the mutant strain was collected. Digits only.");
addField("pdf-fields", "Evidence", "Verbatim sentence copied exactly from the paper supporting this record. Never paraphrase.");

addField("q-fields", "mutation", "Amino-acid substitution as [RefAA][Position][MutAA], e.g. E327G. No protein or gene prefix. Must match regex ^[A-Z]\\d+[A-Z]$.");
addField("q-fields", "protein", "Viral protein carrying the mutation. Must be exactly one of: HA, NA, M1, M2, NS1, NS2, NP, PA, PB1, PB2.");
addField("q-fields", "Subtype", "Virus subtype or serotype exactly as reported in the article, e.g. H3N2, H9N2, B/Victoria.");
addField("q-fields", "Host", "Natural host of the virus isolate in which the mutation was observed, selected, or experimentally tested, e.g. Human, Avian, Swine, Equine, Canine. Do not use laboratory cell lines or animal models. Multiple hosts must be separated with '/'.");
addField("q-fields", "Neutral_AA", "Single-letter amino acid corresponding to a neutral phenotypic effect according to the article. Must match regex ^[A-Z]$.");
addField("q-fields", "Negative_AA", "Single-letter amino acid corresponding to a negative phenotypic effect according to the article. Must match regex ^[A-Z]$.");
addField("q-fields", "Effects", "Effects explicitly stated or clearly demonstrated in the article. Must be exactly one of: Antigenic Drift, Virulence, Host Specificity Shift, Mild Drug Resistance, Strong Drug Resistance, Other.");
addField("q-fields", "Interaction", "Type of interaction involving the mutation studied or described in the article. Must be exactly one of: none, antibody, hostProtein, drug, nucleic_acids, other.");
addField("q-fields", "Comments", "One or two concise sentences summarizing the effects of the specific mutation.");
addField("q-fields", "strain_neutral", "Name of the strain or isolate carrying the wildtype (neutral) amino acid at this position, exactly as written in the article, e.g. A/Puerto Rico/8/1934.");
addField("q-fields", "strain_mutant", "Name of the strain or isolate explicitly stated in the article as carrying the mutant amino acid at the relevant position, exactly as written in the article, e.g. A/duck/Hong Kong/301/1978.");
addField("q-fields", "strain_neutral_year", "Year in which the reference strain carrying the neutral amino acid was collected. Digits only.");
addField("q-fields", "strain_mutant_year", "Year in which the mutant strain was collected. Digits only.");
addField("q-fields", "Evidence", "Verbatim sentence copied exactly from the paper supporting this record. Never paraphrase.");

checkHealth();
loadDatasets();

