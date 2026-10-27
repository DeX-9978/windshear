/* sequence alignment mapper runner page. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const datasetSelect = $("dataset");
  const limitInput = $("limit");
  const runButton = $("run");
  const refreshButton = $("refresh");
  const logBox = $("log");
  const resultsBody = $("results");
  const runError = $("runError");
  const configProblems = $("configProblems");
  const downloadJson = $("downloadJson");
  const downloadCsv = $("downloadCsv");
  const downloadLog = $("downloadLog");

  let source = null;
  let outputs = {};

  const FAILED_STATUSES = new Set([
    "strain_not_found",
    "alignment_failed",
    "no_reference",
    "unsupported_notation",
    "error",
  ]);

  const LOG_SKIP = new Set(["ts", "level", "logger", "message", "event", "config"]);

  function detailText(payload) {
    const parts = [];
    for (const [key, value] of Object.entries(payload)) {
      if (LOG_SKIP.has(key) || value == null || value === "") continue;
      if (Array.isArray(value)) {
        if (value.length) parts.push(`${key}=[${value.join(", ")}]`);
      } else if (typeof value === "object") {
        parts.push(`${key}=${JSON.stringify(value)}`);
      } else {
        parts.push(`${key}=${value}`);
      }
    }
    return parts.join(" ");
  }

  function appendLog(entry) {
    const line = document.createElement("div");
    line.className = "line";

    const ts = document.createElement("span");
    ts.className = "ts";
    ts.textContent = (entry.ts || "").replace("T", " ").replace("+00:00", "Z").slice(11, 19);

    const lvl = document.createElement("span");
    lvl.className = `lvl ${entry.level || "INFO"}`;
    lvl.textContent = entry.level || "INFO";

    const msg = document.createElement("span");
    msg.className = "msg";
    const detail = detailText(entry);
    msg.textContent = detail ? `${entry.message || ""}  ${detail}` : entry.message || "";

    line.append(ts, lvl, msg);
    logBox.appendChild(line);
    logBox.scrollTop = logBox.scrollHeight;
  }

  function appendProgress(text) {
    appendLog({ ts: new Date().toISOString(), level: "DEBUG", message: text });
  }

  function setStats(summary) {
    if (!summary) return;
    const counts = summary.counts || {};
    const total = summary.total || 0;
    const resolved = counts.resolved || 0;
    const fallback = counts.resolved_fallback || 0;
    const ambiguous = (counts.ambiguous || 0) + (counts.numbering_unresolved || 0);
    const failed = Object.entries(counts)
      .filter(([key]) => FAILED_STATUSES.has(key))
      .reduce((sum, [, value]) => sum + value, 0);

    $("statTotal").textContent = total;
    $("statResolved").textContent = resolved;
    $("statFallback").textContent = fallback;
    $("statAmbiguous").textContent = ambiguous;
    $("statFailed").textContent = failed;
    $("statDuration").textContent = summary.duration_s != null ? `${summary.duration_s}s` : "-";

    $("statusBreakdown").textContent = Object.entries(counts)
      .filter(([, value]) => value > 0)
      .map(([key, value]) => `${key}: ${value}`)
      .join("   Â·   ");
  }

  function cell(text, className) {
    const td = document.createElement("td");
    if (className) td.className = className;
    td.textContent = text == null || text === "" ? "â€”" : String(text);
    return td;
  }

  function numberingText(result) {
    const numbering = result.inferred_numbering;
    if (!numbering || !numbering.scheme) return "â€”";
    const offset = numbering.offset;
    const sign = offset > 0 ? `+${offset}` : String(offset);
    return `${numbering.scheme} (${sign})`;
  }

  function renderResults(results) {
    resultsBody.textContent = "";
    for (const result of results) {
      const tr = document.createElement("tr");

      const statusCell = document.createElement("td");
      const pill = document.createElement("span");
      pill.className = `pill ${result.status}`;
      pill.textContent = result.status;
      statusCell.appendChild(pill);

      const globalMutation = result.global_mutation_1letter
        ? `${result.global_mutation_1letter}${result.global_mutation_3letter ? ` / ${result.global_mutation_3letter}` : ""}`
        : "â€”";

      tr.append(
        cell(result.record_id, "mono"),
        cell(result.mutation, "mono"),
        cell(result.protein),
        cell(result.subtype),
        statusCell,
        cell(numberingText(result)),
        cell(result.paper_position),
        cell(result.global_position),
        cell(globalMutation, "mono"),
        cell(result.accession, "mono"),
        cell(result.identity != null ? result.identity.toFixed(3) : null),
        cell(result.coverage != null ? result.coverage.toFixed(3) : null),
        cell(result.error, "wrap"),
        cell((result.warnings || []).join("; "), "wrap"),
      );
      resultsBody.appendChild(tr);
    }
  }

  async function loadDatasets() {
    datasetSelect.disabled = true;
    try {
      const response = await fetch("/api/datasets");
      const payload = await response.json();
      datasetSelect.textContent = "";
      for (const entry of payload.datasets || []) {
        const option = document.createElement("option");
        option.value = entry.name;
        option.textContent = `${entry.name} (${entry.row_count} rows)`;
        datasetSelect.appendChild(option);
      }
      if (!datasetSelect.options.length) {
        const option = document.createElement("option");
        option.textContent = "no datasets found";
        option.value = "";
        datasetSelect.appendChild(option);
      }
    } catch (error) {
      appendLog({ ts: new Date().toISOString(), level: "ERROR", message: `could not load datasets: ${error}` });
    } finally {
      datasetSelect.disabled = false;
    }
  }

  async function loadConfig() {
    try {
      const response = await fetch("/api/config");
      const payload = await response.json();
      const problems = payload.problems || [];
      if (problems.length) {
        configProblems.textContent = `Configuration warnings:\nâ€¢ ${problems.join("\nâ€¢ ")}`;
        configProblems.classList.remove("hidden");
      } else {
        configProblems.classList.add("hidden");
      }
    } catch (error) {
      appendLog({ ts: new Date().toISOString(), level: "WARNING", message: `could not load config: ${error}` });
    }
  }

  function closeStream() {
    if (source) {
      source.close();
      source = null;
    }
  }

  function openStream() {
    closeStream();
    source = new EventSource("/api/events");

    source.onmessage = (event) => {
      let payload;
      try {
        payload = JSON.parse(event.data);
      } catch {
        return;
      }
      appendLog(payload);
    };

    source.addEventListener("done", async () => {
      closeStream();
      await finishRun();
    });

    source.onerror = () => {
      closeStream();
    };
  }

  async function finishRun() {
    runButton.disabled = false;
    try {
      const response = await fetch("/api/result");
      const payload = await response.json();
      if (payload.error) {
        runError.textContent = payload.error;
        runError.classList.remove("hidden");
      } else {
        runError.classList.add("hidden");
      }
      setStats(payload.summary);
      renderResults(payload.results || []);
      outputs = payload.outputs || {};
      downloadJson.classList.toggle("hidden", !outputs.json);
      downloadCsv.classList.toggle("hidden", !outputs.csv);
      downloadLog.classList.toggle("hidden", !outputs.log);
      appendProgress("run finished");
    } catch (error) {
      appendLog({ ts: new Date().toISOString(), level: "ERROR", message: `could not load results: ${error}` });
    }
  }

  async function startRun() {
    const dataset = datasetSelect.value;
    if (!dataset) return;

    runButton.disabled = true;
    runError.classList.add("hidden");
    logBox.textContent = "";
    resultsBody.textContent = "";
    outputs = {};
    downloadJson.classList.add("hidden");
    downloadCsv.classList.add("hidden");
    downloadLog.classList.add("hidden");

    openStream();

    try {
      const response = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset, limit: limitInput.value || null }),
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.error || `HTTP ${response.status}`);
      }
      appendProgress(`started ${dataset}`);
    } catch (error) {
      closeStream();
      runButton.disabled = false;
      runError.textContent = String(error);
      runError.classList.remove("hidden");
    }
  }

  runButton.addEventListener("click", startRun);
  refreshButton.addEventListener("click", loadDatasets);
  downloadJson.addEventListener("click", () => {
    if (outputs.json) window.location.href = "/api/download?kind=json";
  });
  downloadCsv.addEventListener("click", () => {
    if (outputs.csv) window.location.href = "/api/download?kind=csv";
  });
  downloadLog.addEventListener("click", () => {
    if (outputs.log) window.location.href = "/api/download?kind=log";
  });

  loadDatasets();
  loadConfig();
})();
