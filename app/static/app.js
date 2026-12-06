const SESSION_ID = "default";
let currentAnalysis = null;
let promptTemplates = [];
let evalModelsCache = [];

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------
function escapeHtml(val) {
    if (val === null || val === undefined) return "";
    return String(val)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function renderSimpleMarkdown(md) {
    const safe = escapeHtml(md || "");
    const lines = safe.split("\n");
    let html = "";
    let inList = false;

    for (const rawLine of lines) {
        const line = rawLine.trim();
        if (line.startsWith("### ")) {
            if (inList) { html += "</ul>"; inList = false; }
            html += `<h3>${line.slice(4)}</h3>`;
        } else if (line.startsWith("&gt; ")) {
            if (inList) { html += "</ul>"; inList = false; }
            html += `<blockquote>${formatInline(line.slice(5))}</blockquote>`;
        } else if (line.startsWith("- ") || line.startsWith("* ")) {
            if (!inList) { html += "<ul>"; inList = true; }
            html += `<li>${formatInline(line.slice(2))}</li>`;
        } else if (line === "") {
            if (inList) { html += "</ul>"; inList = false; }
        } else {
            if (inList) { html += "</ul>"; inList = false; }
            html += `<p style="margin-bottom:0.45rem;">${formatInline(line)}</p>`;
        }
    }
    if (inList) html += "</ul>";
    return html;
}

function formatInline(text) {
    return text
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");
}

function showLoader(text) {
    document.getElementById("global-loader-text").innerText = text || "Processing...";
    document.getElementById("global-loader").classList.remove("hidden");
    document.getElementById("global-error").classList.add("hidden");
}

function hideLoader() {
    document.getElementById("global-loader").classList.add("hidden");
}

function showError(msg) {
    const box = document.getElementById("global-error");
    box.innerText = msg;
    box.classList.remove("hidden");
}

function toggleSidebar() {
    document.getElementById("sidebar").classList.toggle("open");
}

function switchTab(tabId, btnEl) {
    document.querySelectorAll(".nav-item").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    if (btnEl) btnEl.classList.add("active");
    document.getElementById(`tab-${tabId}`).classList.add("active");
    document.getElementById("sidebar").classList.remove("open");
    if (tabId === "prompts") {
        loadPromptHistory();
    }
}

function getLlmConfigPayload() {
    return {
        llm_provider: document.getElementById("llm-provider").value,
        llm_api_key: document.getElementById("llm-api-key").value.trim() || null,
        llm_model: document.getElementById("llm-model").value.trim() || null,
    };
}

function updateLlmBadge() {
    const pill = document.getElementById("llm-status-pill");
    const prov = document.getElementById("llm-provider").value;
    const key = document.getElementById("llm-api-key").value.trim();
    if (prov === "fallback") {
        pill.className = "pill pill-warn";
        pill.innerText = "Local NLP Fallback Mode";
    } else if (key || prov === "ollama") {
        pill.className = "pill pill-ok";
        pill.innerText = `LLM Configured (${prov})`;
    } else {
        checkHealthBadge();
    }
}

async function checkHealthBadge() {
    try {
        const resp = await fetch("/api/health");
        const data = await resp.json();
        const pill = document.getElementById("llm-status-pill");
        if (data.llm_external_available) {
            pill.className = "pill pill-ok";
            pill.innerText = `LLM Active: ${data.llm_model}`;
        } else {
            pill.className = "pill pill-warn";
            pill.innerText = "Local NLP Fallback Mode";
        }
    } catch (_) {}
}

function sentimentBadge(sent) {
    const s = String(sent || "Neutral");
    return `<span class="badge badge-${escapeHtml(s.toLowerCase())}">${escapeHtml(s)}</span>`;
}

function priorityBadge(p) {
    const v = String(p || "Low");
    return `<span class="badge badge-${escapeHtml(v.toLowerCase())}">${escapeHtml(v)}</span>`;
}

function buildHtmlTable(columns, rows, formatters = {}) {
    if (!rows || rows.length === 0) {
        return `<div class="muted-text">No records available to display.</div>`;
    }
    let thead = "<tr>" + columns.map(c => `<th>${escapeHtml(c.label)}</th>`).join("") + "</tr>";
    let tbody = rows.map(row => {
        const tds = columns.map(c => {
            const raw = row[c.key];
            const content = formatters[c.key] ? formatters[c.key](raw, row) : escapeHtml(raw ?? "—");
            return `<td>${content}</td>`;
        }).join("");
        return `<tr>${tds}</tr>`;
    }).join("");
    return `<table><thead>${thead}</thead><tbody>${tbody}</tbody></table>`;
}

// ---------------------------------------------------------------------------
// Initialization & Dataset Inspection
// ---------------------------------------------------------------------------
window.addEventListener("DOMContentLoaded", async () => {
    await checkHealthBadge();
    await loadBootstrapMetadata();
    await inspectSelectedDataset();
    await runDatasetAnalysis();
});

async function loadBootstrapMetadata() {
    const resp = await fetch("/api/datasets/samples");
    const data = await resp.json();

    const sampleSel = document.getElementById("sample-select");
    sampleSel.innerHTML = (data.samples || []).map(s =>
        `<option value="${escapeHtml(s.key)}">${escapeHtml(s.key)}</option>`
    ).join("");

    promptTemplates = data.prompt_templates || [];
    const insightsSel = document.getElementById("insights-prompt-select");
    insightsSel.innerHTML = promptTemplates.map(p =>
        `<option value="${escapeHtml(p.key)}">${escapeHtml(p.key)} — ${escapeHtml(p.strategy)}</option>`
    ).join("");

    const promptCheckBox = document.getElementById("prompt-checkboxes");
    promptCheckBox.innerHTML = promptTemplates.map(p => `
        <label class="chip" style="display:inline-flex;align-items:center;gap:0.35rem;">
            <input type="checkbox" class="prompt-exp-chk" value="${escapeHtml(p.key)}" checked />
            ${escapeHtml(p.key)}
        </label>
    `).join("");

    document.getElementById("rubric-table").innerHTML = buildHtmlTable(
        [
            { key: "criterion", label: "Criterion" },
            { key: "scale", label: "Scale" },
            { key: "definition", label: "Scoring Definition" },
        ],
        data.rubric || []
    );
}

function onSourceModeChange() {
    const mode = document.querySelector('input[name="sourceMode"]:checked').value;
    document.getElementById("sample-picker-box").classList.toggle("hidden", mode !== "sample");
    document.getElementById("upload-picker-box").classList.toggle("hidden", mode !== "upload");
}

function buildDatasetFormData() {
    const fd = new FormData();
    const mode = document.querySelector('input[name="sourceMode"]:checked').value;
    const maxRows = document.getElementById("max-rows-select").value;
    fd.append("max_rows", maxRows);
    fd.append("session_id", SESSION_ID);

    if (mode === "upload") {
        const fileInput = document.getElementById("csv-upload");
        if (fileInput.files.length > 0) {
            fd.append("file", fileInput.files[0]);
        }
    } else {
        fd.append("sample_key", document.getElementById("sample-select").value);
    }
    return fd;
}

async function inspectSelectedDataset() {
    const mode = document.querySelector('input[name="sourceMode"]:checked').value;
    if (mode === "upload" && document.getElementById("csv-upload").files.length === 0) {
        return;
    }
    try {
        const resp = await fetch("/api/dataset/inspect", { method: "POST", body: buildDatasetFormData() });
        const data = await resp.json();
        if (!resp.ok) {
            showError(data.detail || "Failed to inspect CSV schema.");
            return;
        }
        populateColumnMappers(data.columns || [], data.detected_mapping || {});
    } catch (err) {
        showError("Could not inspect dataset: " + err.message);
    }
}

function populateColumnMappers(columns, detected) {
    const roles = ["review_text", "review_title", "rating", "product_name", "category", "date", "sentiment"];
    for (const role of roles) {
        const sel = document.getElementById(`map-${role}`);
        if (!sel) continue;
        const opts = [`<option value="">(None)</option>`].concat(
            columns.map(c => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
        );
        sel.innerHTML = opts.join("");
        if (detected[role]) {
            sel.value = detected[role];
        }
    }
}

function collectColumnMapping() {
    const roles = ["review_text", "review_title", "rating", "product_name", "category", "date", "sentiment"];
    const map = {};
    for (const role of roles) {
        const val = document.getElementById(`map-${role}`)?.value || "";
        map[role] = val || null;
    }
    return map;
}

// ---------------------------------------------------------------------------
// Main Dataset Analysis Pipeline
// ---------------------------------------------------------------------------
async function runDatasetAnalysis() {
    const mode = document.querySelector('input[name="sourceMode"]:checked').value;
    if (mode === "upload" && document.getElementById("csv-upload").files.length === 0) {
        showError("Please choose a CSV file to upload.");
        return;
    }

    showLoader("Running ingestion, sentiment classification, ABSA, and complaint/topic extraction...");
    try {
        const fd = buildDatasetFormData();
        fd.append("column_mapping_json", JSON.stringify(collectColumnMapping()));
        fd.append("drop_duplicates", document.getElementById("opt-dedup").checked ? "true" : "false");
        fd.append("include_transformer", document.getElementById("opt-transformer").checked ? "true" : "false");

        const resp = await fetch("/api/dataset/analyze", { method: "POST", body: fd });
        const data = await resp.json();
        if (!resp.ok) {
            showError(data.detail || "Dataset analysis failed.");
            return;
        }
        currentAnalysis = data;
        renderAllDatasetViews(data);

        // Reset downstream dataset-dependent panels
        document.getElementById("insights-markdown").innerHTML = "";
        document.getElementById("insights-meta").classList.add("hidden");
        document.getElementById("insights-eval-card").classList.add("hidden");
        document.getElementById("chat-history").innerHTML = `<div class="muted-text">Dataset updated. Ask a question about the newly loaded reviews.</div>`;
        document.getElementById("rag-stats-bar").innerText = "";
        document.getElementById("eval-results-container").innerHTML = "";
    } catch (err) {
        showError("Failed to analyze dataset: " + err.message);
    } finally {
        hideLoader();
    }
}

function renderAllDatasetViews(data) {
    const stats = data.ingestion.dataset_stats || {};
    const sent = data.sentiment.summary || {};

    document.getElementById("dataset-meta-bar").innerHTML =
        `Active dataset: <strong>${escapeHtml(data.source_name)}</strong> | ` +
        `Clean reviews: <strong>${data.ingestion.clean_rows}</strong> | ` +
        `Unique products: <strong>${stats.unique_products || 1}</strong> | ` +
        `Date range: <strong>${escapeHtml(stats.date_range || "Not available")}</strong>`;

    const dlBtn = document.getElementById("download-analyzed-btn");
    dlBtn.href = `/api/download/${encodeURIComponent(data.download_filename)}`;
    dlBtn.classList.remove("hidden");

    // Overview KPIs
    document.getElementById("kpi-total").innerText = sent.total_reviews ?? 0;
    document.getElementById("kpi-raw").innerText = `Raw: ${data.ingestion.raw_rows} (dedup: ${data.ingestion.duplicates_removed})`;
    document.getElementById("kpi-rating").innerText = stats.avg_rating != null ? `${stats.avg_rating} ★` : "N/A";
    document.getElementById("kpi-words").innerText = `Avg words: ${stats.avg_word_count ?? 0}`;
    document.getElementById("kpi-pos").innerText = `${sent.positive_pct ?? 0}%`;
    document.getElementById("kpi-pos-cnt").innerText = `${sent.positive_count ?? 0} reviews`;
    document.getElementById("kpi-neg").innerText = `${sent.negative_pct ?? 0}%`;
    document.getElementById("kpi-neg-cnt").innerText = `${sent.negative_count ?? 0} reviews`;
    document.getElementById("kpi-neu").innerText = `${sent.neutral_pct ?? 0}%`;
    document.getElementById("kpi-neu-cnt").innerText = `${sent.neutral_count ?? 0} reviews`;

    // Overview Charts & Tables
    renderAspectBars("overview-aspect-chart", (data.aspects.summary || []).slice(0, 7));
    renderComplaintBars("overview-complaint-chart", (data.complaints.summary || []).slice(0, 7));

    document.getElementById("preprocessing-log-table").innerHTML = buildHtmlTable(
        [
            { key: "step", label: "Operation" },
            { key: "rows_before", label: "Rows Before" },
            { key: "rows_after", label: "Rows After" },
            { key: "details", label: "Details" },
        ],
        data.ingestion.operations_log || []
    );

    document.getElementById("overview-preview-table").innerHTML = buildHtmlTable(
        [
            { key: "review_id", label: "ID" },
            { key: "product_name", label: "Product" },
            { key: "rating", label: "Rating" },
            { key: "predicted_sentiment", label: "Sentiment" },
            { key: "predicted_class_probability", label: "Class Prob %" },
            { key: "review_text", label: "Review Text" },
        ],
        (data.reviews_preview || []).slice(0, 25),
        {
            predicted_sentiment: v => sentimentBadge(v),
            review_text: v => escapeHtml(String(v || "").slice(0, 160)),
        }
    );

    // Tab 2: Sentiment Analysis
    renderSentimentDistChart("sentiment-dist-chart", sent);
    renderRatingStackedChart("sentiment-rating-chart", data.sentiment.by_rating || []);
    renderTrendSvgChart("sentiment-trend-chart", data.sentiment.trends || []);
    renderReviewsTable();

    // Tab 3: Aspect Analysis
    renderAspectBars("aspect-main-chart", data.aspects.summary || []);
    renderAspectHighlights(data.aspects);
    document.getElementById("aspect-stats-table").innerHTML = buildHtmlTable(
        [
            { key: "aspect", label: "Aspect" },
            { key: "total_mentions", label: "Mentions" },
            { key: "positive_count", label: "Positive" },
            { key: "neutral_count", label: "Neutral" },
            { key: "negative_count", label: "Negative" },
            { key: "positive_pct", label: "Pos %" },
            { key: "negative_pct", label: "Neg %" },
            { key: "net_sentiment_score", label: "Net Score" },
        ],
        data.aspects.summary || []
    );
    document.getElementById("subaspect-stats-table").innerHTML = buildHtmlTable(
        [
            { key: "sub_aspect", label: "Sub-Aspect" },
            { key: "total_mentions", label: "Mentions" },
            { key: "positive_count", label: "Positive" },
            { key: "negative_count", label: "Negative" },
            { key: "net_sentiment_score", label: "Net Score" },
        ],
        data.aspects.sub_aspects || []
    );

    // Tab 4: Customer Complaints
    renderComplaintBars("complaints-bar-chart", data.complaints.summary || []);
    document.getElementById("complaints-table").innerHTML = buildHtmlTable(
        [
            { key: "complaint", label: "Complaint Theme" },
            { key: "category", label: "Category" },
            { key: "count", label: "Count" },
            { key: "pct_of_reviews", label: "% Reviews" },
            { key: "negative_share_pct", label: "Neg Share %" },
            { key: "priority", label: "Priority" },
            { key: "sample_evidence", label: "Sample Evidence" },
        ],
        data.complaints.summary || [],
        { priority: v => priorityBadge(v) }
    );
    document.getElementById("complaints-ngrams-table").innerHTML = buildHtmlTable(
        [
            { key: "phrase", label: "Critical Phrase" },
            { key: "tfidf_weight", label: "TF-IDF Weight" },
        ],
        data.complaints.ngrams || []
    );
    document.getElementById("complaints-topics-table").innerHTML = buildHtmlTable(
        [
            { key: "topic_id", label: "Topic" },
            { key: "keywords", label: "Top Keywords" },
            { key: "review_count", label: "Reviews" },
            { key: "negative_count", label: "Neg Reviews" },
            { key: "sample_review", label: "Sample" },
        ],
        data.complaints.topics || []
    );

    // Tab 7: Evaluation label banner
    const gtSrc = stats.ground_truth_source || "none";
    const banner = document.getElementById("eval-label-banner");
    if (gtSrc === "explicit_label") {
        banner.className = "alert alert-ok";
        banner.innerHTML = `Explicit ground-truth labels detected (<strong>${stats.ground_truth_count}</strong> labeled reviews). Ready for supervised evaluation.`;
    } else if (gtSrc === "derived_from_rating") {
        banner.className = "alert alert-warn";
        banner.innerHTML = `Ground-truth labels are <strong>derived from star ratings</strong> (${stats.ground_truth_count} rows). For human-annotated out-of-domain testing, select <em>Unseen Multi-Domain Benchmark</em> in the sidebar.`;
    } else {
        banner.className = "alert alert-error";
        banner.innerHTML = "No ground-truth sentiment labels or ratings found. Supervised evaluation cannot be fabricated without a labeled dataset.";
    }
}

// ---------------------------------------------------------------------------
// Pure-SVG & HTML Charts (100% Offline, Responsive)
// ---------------------------------------------------------------------------
function renderSentimentDistChart(elId, summary) {
    const el = document.getElementById(elId);
    const items = [
        { label: "Positive", count: summary.positive_count || 0, pct: summary.positive_pct || 0, color: "#16A34A" },
        { label: "Neutral", count: summary.neutral_count || 0, pct: summary.neutral_pct || 0, color: "#D97706" },
        { label: "Negative", count: summary.negative_count || 0, pct: summary.negative_pct || 0, color: "#DC2626" },
    ];
    const maxVal = Math.max(1, ...items.map(i => i.count));
    const bars = items.map((item, idx) => {
        const barH = Math.round((item.count / maxVal) * 140);
        const x = 40 + idx * 120;
        const y = 165 - barH;
        return `
            <rect x="${x}" y="${y}" width="64" height="${barH}" rx="6" fill="${item.color}">
                <title>${item.label}: ${item.count} (${item.pct}%)</title>
            </rect>
            <text x="${x + 32}" y="${y - 6}" text-anchor="middle" font-size="12" font-weight="700" fill="#0F172A">${item.count}</text>
            <text x="${x + 32}" y="185" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">${item.label}</text>
            <text x="${x + 32}" y="200" text-anchor="middle" font-size="11" fill="#64748B">${item.pct}%</text>
        `;
    }).join("");
    el.innerHTML = `<svg viewBox="0 0 380 212" style="width:100%;max-width:420px;height:auto;">${bars}</svg>`;
}

function renderRatingStackedChart(elId, rows) {
    const el = document.getElementById(elId);
    if (!rows || rows.length === 0) {
        el.innerHTML = `<div class="muted-text">No numeric star ratings present in this dataset.</div>`;
        return;
    }
    el.innerHTML = rows.map(r => {
        const tot = Math.max(1, (r.Positive || 0) + (r.Neutral || 0) + (r.Negative || 0));
        const pW = ((r.Positive || 0) / tot * 100).toFixed(1);
        const uW = ((r.Neutral || 0) / tot * 100).toFixed(1);
        const nW = ((r.Negative || 0) / tot * 100).toFixed(1);
        return `
            <div class="bar-row">
                <strong>${escapeHtml(r.star_bucket)}</strong>
                <div class="bar-track" title="+${r.Positive || 0} / ~${r.Neutral || 0} / -${r.Negative || 0}">
                    <div class="bar-seg" style="width:${pW}%;background:#16A34A;"></div>
                    <div class="bar-seg" style="width:${uW}%;background:#D97706;"></div>
                    <div class="bar-seg" style="width:${nW}%;background:#DC2626;"></div>
                </div>
                <span class="muted-text">${tot} rev</span>
            </div>
        `;
    }).join("");
}

function renderTrendSvgChart(elId, rows) {
    const el = document.getElementById(elId);
    if (!rows || rows.length < 2) {
        el.innerHTML = `<div class="muted-text">Insufficient timestamped periods for a temporal trend chart.</div>`;
        return;
    }
    const w = 680, h = 210, padL = 42, padR = 20, padT = 18, padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxY = Math.max(1, ...rows.flatMap(r => [r.Positive || 0, r.Neutral || 0, r.Negative || 0]));

    const buildPath = (key) => rows.map((r, i) => {
        const x = padL + (i / Math.max(1, rows.length - 1)) * plotW;
        const y = padT + plotH - ((r[key] || 0) / maxY) * plotH;
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");

    const xLabels = [0, Math.floor((rows.length - 1) / 2), rows.length - 1]
        .filter((v, i, a) => a.indexOf(v) === i)
        .map(idx => {
            const x = padL + (idx / Math.max(1, rows.length - 1)) * plotW;
            return `<text x="${x}" y="${h - 8}" text-anchor="middle" font-size="11" fill="#64748B">${escapeHtml(rows[idx].period)}</text>`;
        }).join("");

    el.innerHTML = `
        <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;">
            <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#CBD5E1"/>
            <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="#CBD5E1"/>
            <text x="${padL - 6}" y="${padT + 8}" text-anchor="end" font-size="11" fill="#64748B">${maxY}</text>
            <text x="${padL - 6}" y="${padT + plotH}" text-anchor="end" font-size="11" fill="#64748B">0</text>
            <path d="${buildPath("Positive")}" fill="none" stroke="#16A34A" stroke-width="2.5"/>
            <path d="${buildPath("Neutral")}" fill="none" stroke="#D97706" stroke-width="2"/>
            <path d="${buildPath("Negative")}" fill="none" stroke="#DC2626" stroke-width="2.5"/>
            ${xLabels}
        </svg>
        <div class="muted-text" style="margin-top:0.3rem;">
            <span style="color:#16A34A;font-weight:700;">● Positive</span> &nbsp;
            <span style="color:#D97706;font-weight:700;">● Neutral</span> &nbsp;
            <span style="color:#DC2626;font-weight:700;">● Negative</span>
        </div>
    `;
}

function renderAspectBars(elId, rows) {
    const el = document.getElementById(elId);
    if (!rows || rows.length === 0) {
        el.innerHTML = `<div class="muted-text">No product aspects detected in this sample.</div>`;
        return;
    }
    const maxMentions = Math.max(1, ...rows.map(r => r.total_mentions || 0));
    el.innerHTML = rows.map(r => {
        const scale = (r.total_mentions / maxMentions) * 100;
        const tot = Math.max(1, r.total_mentions);
        const posW = ((r.positive_count / tot) * scale).toFixed(1);
        const neuW = ((r.neutral_count / tot) * scale).toFixed(1);
        const negW = ((r.negative_count / tot) * scale).toFixed(1);
        return `
            <div class="bar-row">
                <span>${escapeHtml(r.aspect)}</span>
                <div class="bar-track" title="+${r.positive_count} / ~${r.neutral_count} / -${r.negative_count}">
                    <div class="bar-seg" style="width:${posW}%;background:#16A34A;"></div>
                    <div class="bar-seg" style="width:${neuW}%;background:#D97706;"></div>
                    <div class="bar-seg" style="width:${negW}%;background:#DC2626;"></div>
                </div>
                <span class="muted-text">${r.total_mentions} (${r.positive_pct}%+)</span>
            </div>
        `;
    }).join("");
}

function renderComplaintBars(elId, rows) {
    const el = document.getElementById(elId);
    if (!rows || rows.length === 0) {
        el.innerHTML = `<div class="muted-text">No recurring complaints matched in this sample.</div>`;
        return;
    }
    const maxCnt = Math.max(1, ...rows.map(r => r.count || 0));
    el.innerHTML = rows.map(r => {
        const w = ((r.count / maxCnt) * 100).toFixed(1);
        const color = r.priority === "High" ? "#DC2626" : (r.priority === "Medium" ? "#D97706" : "#2563EB");
        return `
            <div class="bar-row">
                <span>${escapeHtml(r.complaint)}</span>
                <div class="bar-track">
                    <div class="bar-seg" style="width:${w}%;background:${color};"></div>
                </div>
                <span class="muted-text">${r.count} (${escapeHtml(r.priority)})</span>
            </div>
        `;
    }).join("");
}

function renderAspectHighlights(aspects) {
    const appEl = document.getElementById("aspect-appreciated-list");
    const critEl = document.getElementById("aspect-criticized-list");
    const app = aspects.top_appreciated || [];
    const crit = aspects.top_criticized || [];

    appEl.innerHTML = app.length
        ? app.map(i => `<div class="alert alert-ok"><strong>${escapeHtml(i.aspect)}</strong>: ${i.positive_count}/${i.total_mentions} positive (${i.positive_pct}%)</div>`).join("")
        : `<div class="muted-text">No positively rated aspects highlighted.</div>`;

    critEl.innerHTML = crit.length
        ? crit.map(i => `<div class="alert alert-error"><strong>${escapeHtml(i.aspect)}</strong>: ${i.negative_count}/${i.total_mentions} negative (${i.negative_pct}%)</div>`).join("")
        : `<div class="muted-text">No negatively rated aspects highlighted.</div>`;
}

// ---------------------------------------------------------------------------
// Tab 2: Single-Review Inspector & Table
// ---------------------------------------------------------------------------
function setSingleSample(txt) {
    document.getElementById("single-review-input").value = txt;
}

async function analyzeSingleReview() {
    const text = document.getElementById("single-review-input").value.trim();
    if (!text) {
        alert("Please enter a review text.");
        return;
    }
    const includeTr = document.getElementById("single-include-tr").checked;
    const outBox = document.getElementById("single-review-output");
    outBox.classList.remove("hidden");
    outBox.innerHTML = `<div class="muted-text">Analyzing review...</div>`;

    try {
        const resp = await fetch("/api/predict/single", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text, include_transformer: includeTr }),
        });
        const data = await resp.json();
        if (!resp.ok) {
            outBox.innerHTML = `<div class="alert alert-error">${escapeHtml(data.detail || "Error")}</div>`;
            return;
        }
        if (!data.is_valid_domain) {
            outBox.innerHTML = `<div class="alert alert-warn"><strong>${escapeHtml(data.domain_status)}:</strong> ${escapeHtml(data.domain_message)}</div>`;
            return;
        }
        const probs = data.probabilities || {};
        const lex = data.lexicon_baseline || {};
        const tr = data.transformer;
        outBox.innerHTML = `
            <div class="two-col">
                <div class="kpi-card">
                    <div class="kpi-label">TF-IDF + Logistic Regression</div>
                    <div style="margin:0.4rem 0;">${sentimentBadge(data.sentiment)} <strong>${data.predicted_class_probability}%</strong> <span class="muted-text">(Model Class Prob.)</span></div>
                    <div class="muted-text">Positive: ${probs.Positive || 0}%</div>
                    <div class="prob-bar-wrap"><div class="prob-bar bar-pos" style="width:${probs.Positive || 0}%"></div></div>
                    <div class="muted-text" style="margin-top:0.35rem;">Neutral: ${probs.Neutral || 0}%</div>
                    <div class="prob-bar-wrap"><div class="prob-bar bar-neu" style="width:${probs.Neutral || 0}%"></div></div>
                    <div class="muted-text" style="margin-top:0.35rem;">Negative: ${probs.Negative || 0}%</div>
                    <div class="prob-bar-wrap"><div class="prob-bar bar-neg" style="width:${probs.Negative || 0}%"></div></div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">${escapeHtml(lex.backend || "Lexicon Baseline")}</div>
                    <div style="margin:0.4rem 0;">${sentimentBadge(lex.sentiment)}</div>
                    <div class="muted-text">Compound Polarity Score: <code>${lex.compound_score}</code> <em>(heuristic, not probability)</em></div>
                    ${tr ? `<hr style="margin:0.7rem 0;border:none;border-top:1px solid #E2E8F0;"/><div class="kpi-label">${escapeHtml(tr.model_name)}</div><div style="margin-top:0.3rem;">${sentimentBadge(tr.sentiment)} ${tr.probability != null ? `(${tr.probability}%)` : ""}</div>` : ""}
                </div>
            </div>
        `;
    } catch (err) {
        outBox.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
    }
}

function renderReviewsTable() {
    if (!currentAnalysis) return;
    const filter = document.getElementById("sentiment-filter").value;
    let rows = currentAnalysis.reviews_preview || [];
    if (filter !== "ALL") {
        rows = rows.filter(r => r.predicted_sentiment === filter);
    }
    document.getElementById("reviews-sentiment-table").innerHTML = buildHtmlTable(
        [
            { key: "review_id", label: "ID" },
            { key: "rating", label: "Rating" },
            { key: "predicted_sentiment", label: "ML Sentiment" },
            { key: "predicted_class_probability", label: "Class Prob %" },
            { key: "vader_sentiment", label: "Lexicon" },
            { key: "vader_compound_score", label: "Compound" },
            { key: "review_text", label: "Review Text" },
        ],
        rows,
        {
            predicted_sentiment: v => sentimentBadge(v),
            vader_sentiment: v => sentimentBadge(v),
            review_text: v => escapeHtml(String(v || "").slice(0, 180)),
        }
    );
}

// ---------------------------------------------------------------------------
// Tab 3 & 4: ABSA Single & LLM Complaints
// ---------------------------------------------------------------------------
async function runSingleABSA() {
    const text = document.getElementById("absa-single-input").value.trim();
    if (!text) return;
    const outEl = document.getElementById("absa-single-output");
    outEl.innerHTML = `<div class="muted-text">Extracting aspects...</div>`;

    const resp = await fetch("/api/absa/single", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            text,
            use_llm: document.getElementById("absa-use-llm").checked,
            ...getLlmConfigPayload(),
        }),
    });
    const data = await resp.json();
    if (!resp.ok) {
        outEl.innerHTML = `<div class="alert alert-error">${escapeHtml(data.detail)}</div>`;
        return;
    }
    outEl.innerHTML =
        `<div class="muted-text" style="margin-bottom:0.4rem;">Mode: <strong>${escapeHtml(data.mode)}</strong></div>` +
        buildHtmlTable(
            [
                { key: "aspect", label: "Aspect Category" },
                { key: "sub_aspect", label: "Sub-Aspect" },
                { key: "sentiment", label: "Sentiment" },
                { key: "score", label: "Clause Score" },
                { key: "clause", label: "Evidence Clause" },
            ],
            data.aspects || [],
            { sentiment: v => sentimentBadge(v) }
        );
}

async function runLLMComplaints() {
    const outEl = document.getElementById("complaints-llm-output");
    outEl.innerHTML = `<div class="muted-text">Extracting structured complaints...</div>`;
    const resp = await fetch("/api/complaints/llm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: SESSION_ID, ...getLlmConfigPayload() }),
    });
    const data = await resp.json();
    if (!resp.ok) {
        outEl.innerHTML = `<div class="alert alert-error">${escapeHtml(data.detail)}</div>`;
        return;
    }
    if (data.complaints && data.complaints.length) {
        outEl.innerHTML = `<div class="muted-text" style="margin-bottom:0.4rem;">Mode: <strong>${escapeHtml(data.mode)}</strong></div>` +
            buildHtmlTable(
                [
                    { key: "complaint", label: "Complaint" },
                    { key: "category", label: "Category" },
                    { key: "priority", label: "Priority" },
                    { key: "count", label: "Count" },
                    { key: "sample_evidence", label: "Evidence" },
                ],
                data.complaints
            );
    } else {
        outEl.innerHTML = `<div class="muted-text">${escapeHtml(data.mode)}</div><pre class="code-block">${escapeHtml(data.raw_response || "")}</pre>`;
    }
}

// ---------------------------------------------------------------------------
// Tab 5: AI Insights & Evaluation
// ---------------------------------------------------------------------------
async function generateInsights() {
    showLoader("Generating grounded AI insights summary...");
    try {
        const resp = await fetch("/api/insights/summarize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session_id: SESSION_ID,
                prompt_key: document.getElementById("insights-prompt-select").value,
                ...getLlmConfigPayload(),
            }),
        });
        const data = await resp.json();
        if (!resp.ok) {
            showError(data.detail || "Could not generate insights.");
            return;
        }
        const sum = data.summary;
        const ev = data.evaluation;

        const meta = document.getElementById("insights-meta");
        meta.classList.remove("hidden");
        meta.innerHTML = `<strong>Mode:</strong> ${escapeHtml(sum.mode)} | <strong>Model:</strong> <code>${escapeHtml(sum.model_used)}</code> | <strong>Prompt:</strong> <code>${escapeHtml(sum.prompt_key)}</code> | <strong>Latency:</strong> ${sum.latency_sec}s`;

        document.getElementById("insights-markdown").innerHTML = renderSimpleMarkdown(sum.summary_markdown);
        document.getElementById("insights-prompt-text").innerText = sum.prompt_text || "";

        document.getElementById("insights-eval-card").classList.remove("hidden");
        const metrics = [
            ["Overall", `${ev.overall_score}/5`],
            ["Relevance", `${ev.relevance}/5`],
            ["Consistency", `${ev.factual_consistency}/5`],
            ["Evidence", `${ev.evidence_coverage}/5`],
            ["Safety (Hallucination)", `${ev.hallucination_risk}/5`],
            ["Completeness", `${ev.completeness}/5`],
        ];
        document.getElementById("insights-eval-scores").innerHTML = metrics.map(([lbl, val]) =>
            `<div class="kpi-card"><div class="kpi-label">${escapeHtml(lbl)}</div><div class="kpi-value" style="font-size:1.25rem;">${escapeHtml(val)}</div></div>`
        ).join("");
    } catch (err) {
        showError(err.message);
    } finally {
        hideLoader();
    }
}

async function runLLMJudge() {
    const outEl = document.getElementById("llm-judge-output");
    outEl.innerHTML = `<div class="muted-text">Running automated LLM-as-a-Judge...</div>`;
    const resp = await fetch("/api/insights/judge", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: SESSION_ID, ...getLlmConfigPayload() }),
    });
    const data = await resp.json();
    if (!resp.ok) {
        outEl.innerHTML = `<div class="alert alert-error">${escapeHtml(data.detail)}</div>`;
        return;
    }
    outEl.innerHTML = `<div class="alert alert-warn"><strong>${escapeHtml(data.evaluation_type)}</strong><br/>${escapeHtml(data.rationale || "")}</div>` +
        (data.scores ? `<pre class="code-block">${escapeHtml(JSON.stringify(data.scores, null, 2))}</pre>` : "");
}

async function saveManualEval() {
    const resp = await fetch("/api/insights/manual-eval", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            session_id: SESSION_ID,
            prompt_version: document.getElementById("insights-prompt-select").value,
            relevance: Number(document.getElementById("man-rel").value),
            factual_consistency: Number(document.getElementById("man-con").value),
            evidence_coverage: Number(document.getElementById("man-cov").value),
            notes: document.getElementById("man-notes").value,
        }),
    });
    const data = await resp.json();
    document.getElementById("man-eval-status").innerText = resp.ok
        ? `Saved manual review (Total evaluations logged: ${data.total_evaluations})`
        : (data.detail || "Save failed");
}

// ---------------------------------------------------------------------------
// Tab 6: RAG Chatbot
// ---------------------------------------------------------------------------
function askSampleQuestion(q) {
    document.getElementById("rag-question-input").value = q;
    askRagQuestion();
}

async function askRagQuestion() {
    const inp = document.getElementById("rag-question-input");
    const question = inp.value.trim();
    if (!question) return;
    inp.value = "";

    const chatBox = document.getElementById("chat-history");
    if (chatBox.querySelector(".muted-text") && chatBox.children.length === 1) {
        chatBox.innerHTML = "";
    }
    chatBox.innerHTML += `<div class="chat-msg chat-user"><strong>You:</strong> ${escapeHtml(question)}</div>`;
    const pendingId = "pending-" + Date.now();
    chatBox.innerHTML += `<div id="${pendingId}" class="chat-msg chat-assistant muted-text">Retrieving matching reviews & generating grounded answer...</div>`;
    chatBox.scrollTop = chatBox.scrollHeight;

    try {
        const resp = await fetch("/api/rag/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: SESSION_ID, question, top_k: 6, ...getLlmConfigPayload() }),
        });
        const data = await resp.json();
        const pendingEl = document.getElementById(pendingId);
        if (!resp.ok) {
            pendingEl.innerHTML = `<div class="alert alert-error">${escapeHtml(data.detail || "RAG error")}</div>`;
            return;
        }
        const st = data.index_stats || {};
        document.getElementById("rag-stats-bar").innerHTML =
            `Indexed Reviews: <strong>${st.indexed_reviews}</strong> | Chunks: <strong>${st.total_chunks}</strong> | Embedder: <strong>${escapeHtml(st.embedding_backend)}</strong> | Store: <strong>${escapeHtml(st.vector_store_backend)}</strong>`;

        const evHtml = (data.retrieved_evidence || []).map(ev => `
            <div class="evidence-card">
                <strong>[${escapeHtml(ev.review_id)}]</strong> ${sentimentBadge(ev.sentiment)}
                <span class="muted-text">Similarity: <code>${ev.similarity_score}</code> (dense=${ev.dense_score}, lexical=${ev.lexical_score})</span>
                <div style="margin-top:0.25rem;">${escapeHtml(ev.text)}</div>
            </div>
        `).join("");

        pendingEl.className = "chat-msg chat-assistant";
        pendingEl.innerHTML = `
            <div class="muted-text" style="margin-bottom:0.4rem;">Mode: <strong>${escapeHtml(data.mode)}</strong> | Latency: ${data.latency_sec}s</div>
            <div class="markdown-body">${renderSimpleMarkdown(data.answer)}</div>
            ${evHtml ? `<details style="margin-top:0.6rem;" open><summary class="section-summary">🔎 Retrieved Supporting Review Evidence (${data.retrieved_evidence.length})</summary>${evHtml}</details>` : ""}
        `;
        chatBox.scrollTop = chatBox.scrollHeight;
    } catch (err) {
        document.getElementById(pendingId).innerText = "Error: " + err.message;
    }
}

// ---------------------------------------------------------------------------
// Tab 7: Model Evaluation
// ---------------------------------------------------------------------------
async function runModelBenchmark() {
    showLoader("Running multi-model evaluation & computing confusion matrices...");
    try {
        const resp = await fetch("/api/evaluate/models", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session_id: SESSION_ID,
                include_transformer: document.getElementById("eval-include-tr").checked,
            }),
        });
        const data = await resp.json();
        if (!resp.ok) {
            showError(data.detail || "Evaluation failed.");
            return;
        }
        if (data.precomputed_reports) {
            document.getElementById("precomputed-eval-report").innerText =
                (data.precomputed_reports.model_evaluation || "") + "\n\n" +
                (data.precomputed_reports.domain_evaluation || "");
        }

        const outEl = document.getElementById("eval-results-container");
        if (!data.can_evaluate) {
            outEl.innerHTML = `<div class="alert alert-error">${escapeHtml(data.reason)}</div>`;
            return;
        }
        evalModelsCache = data.models || [];
        const tableHtml = buildHtmlTable(
            [
                { key: "Model", label: "Model" },
                { key: "Family", label: "Family" },
                { key: "Accuracy", label: "Accuracy" },
                { key: "Macro Precision", label: "Macro P" },
                { key: "Macro Recall", label: "Macro R" },
                { key: "Macro F1", label: "Macro F1" },
                { key: "Weighted F1", label: "Weighted F1" },
                { key: "ms / Review", label: "ms/Review" },
            ],
            data.comparison || []
        );

        const optionsHtml = evalModelsCache.map((m, i) =>
            `<option value="${i}">${escapeHtml(m.model_name)}</option>`
        ).join("");

        outEl.innerHTML = `
            <div class="alert alert-ok">Evaluated <strong>${data.evaluated_rows}</strong> labeled rows (source: <code>${escapeHtml(data.ground_truth_source)}</code>)</div>
            <div class="table-wrap">${tableHtml}</div>
            <div style="margin-top:1rem;">
                <label class="field-label" style="color:#334155;">Inspect Confusion Matrix & Per-Class Breakdown:</label>
                <select id="cm-model-select" class="input-ctrl" style="max-width:460px;" onchange="renderConfusionMatrixByIdx(this.value)">${optionsHtml}</select>
                <div id="cm-and-perclass" class="two-col" style="margin-top:0.8rem;"></div>
            </div>
        `;
        renderConfusionMatrixByIdx(0);
    } catch (err) {
        showError(err.message);
    } finally {
        hideLoader();
    }
}

function renderConfusionMatrixByIdx(idx) {
    const m = evalModelsCache[Number(idx)];
    if (!m) return;
    const cm = m.confusion_matrix || [];
    const labels = m.labels || ["Negative", "Neutral", "Positive"];
    const maxVal = Math.max(1, ...cm.flat());

    let cells = `<div class="cm-cell cm-hdr">Actual \\ Pred</div>` +
        labels.map(l => `<div class="cm-cell cm-hdr">${escapeHtml(l)}</div>`).join("");

    cm.forEach((row, i) => {
        cells += `<div class="cm-cell cm-hdr">${escapeHtml(labels[i])}</div>`;
        row.forEach(val => {
            const alpha = (0.12 + 0.78 * (val / maxVal)).toFixed(2);
            const txtColor = val / maxVal > 0.55 ? "#FFFFFF" : "#0F172A";
            cells += `<div class="cm-cell" style="background:rgba(37,99,235,${alpha});color:${txtColor};">${val}</div>`;
        });
    });

    const perRows = Object.entries(m.per_class || {}).map(([cls, vals]) => ({ class: cls, ...vals }));
    const perTable = buildHtmlTable(
        [
            { key: "class", label: "Class" },
            { key: "precision", label: "Precision" },
            { key: "recall", label: "Recall" },
            { key: "f1", label: "F1" },
            { key: "support", label: "Support" },
        ],
        perRows
    );

    document.getElementById("cm-and-perclass").innerHTML = `
        <div><strong>Confusion Matrix</strong><div class="cm-grid">${cells}</div></div>
        <div><strong>Per-Class Metrics</strong><div class="table-wrap">${perTable}</div></div>
    `;
}

// ---------------------------------------------------------------------------
// Tab 8: Prompt Experiments
// ---------------------------------------------------------------------------
async function runPromptExperimentUI() {
    const selected = Array.from(document.querySelectorAll(".prompt-exp-chk:checked")).map(el => el.value);
    if (selected.length === 0) {
        alert("Select at least one prompt strategy.");
        return;
    }
    showLoader("Running prompt strategy comparison & rubric scoring...");
    try {
        const resp = await fetch("/api/experiments/prompts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session_id: SESSION_ID,
                prompt_keys: selected,
                notes: document.getElementById("prompt-exp-notes").value,
                ...getLlmConfigPayload(),
            }),
        });
        const data = await resp.json();
        if (!resp.ok) {
            showError(data.detail || "Prompt experiment failed.");
            return;
        }
        const runs = data.runs || [];
        const rows = runs.map(r => ({
            prompt_version: r.prompt_version,
            strategy: r.strategy,
            model_used: r.model_used,
            time_sec: r.response_time_sec,
            overall: r.overall_score,
            relevance: r.eval_scores.relevance,
            consistency: r.eval_scores.factual_consistency,
            evidence: r.eval_scores.evidence_coverage,
            safety: r.eval_scores.hallucination_risk,
            completeness: r.eval_scores.completeness,
        }));

        const tableHtml = buildHtmlTable(
            [
                { key: "prompt_version", label: "Prompt Version" },
                { key: "strategy", label: "Strategy" },
                { key: "model_used", label: "Model" },
                { key: "time_sec", label: "Time (s)" },
                { key: "overall", label: "Overall (/5)" },
                { key: "relevance", label: "Rel" },
                { key: "consistency", label: "Cons" },
                { key: "evidence", label: "Evid" },
                { key: "safety", label: "Safety" },
                { key: "completeness", label: "Comp" },
            ],
            rows
        );

        const detailsHtml = runs.map(r => `
            <details style="margin-top:0.75rem;border:1px solid #E2E8F0;border-radius:8px;padding:0.7rem;">
                <summary class="section-summary">${escapeHtml(r.prompt_version)} (${escapeHtml(r.strategy)}) — Score ${r.overall_score}/5</summary>
                <div class="markdown-body" style="margin-top:0.6rem;">${renderSimpleMarkdown(r.response)}</div>
                <details style="margin-top:0.5rem;"><summary class="muted-text">View Rendered Prompt</summary><pre class="code-block">${escapeHtml(r.prompt_text)}</pre></details>
            </details>
        `).join("");

        document.getElementById("prompt-exp-results").innerHTML = `<div class="table-wrap">${tableHtml}</div>${detailsHtml}`;
        await loadPromptHistory();
    } catch (err) {
        showError(err.message);
    } finally {
        hideLoader();
    }
}

async function loadPromptHistory() {
    try {
        const resp = await fetch("/api/experiments/history");
        const data = await resp.json();
        const hist = (data.prompt_history || []).slice().reverse().slice(0, 20);
        document.getElementById("prompt-history-table").innerHTML = buildHtmlTable(
            [
                { key: "timestamp", label: "Timestamp" },
                { key: "prompt_version", label: "Prompt" },
                { key: "strategy", label: "Strategy" },
                { key: "model_used", label: "Model" },
                { key: "overall_score", label: "Score (/5)" },
                { key: "response_time_sec", label: "Latency (s)" },
                { key: "notes", label: "Notes" },
            ],
            hist
        );
    } catch (_) {}
}

