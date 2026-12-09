const docListEl = document.getElementById("doc-list");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const uploadStatus = document.getElementById("upload-status");
const syncWorkspaceBtn = document.getElementById("sync-workspace-btn");
const chatMessages = document.getElementById("chat-messages");
const emptyState = document.getElementById("empty-state");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const inspectorBody = document.getElementById("inspector-body");
const inspectorCount = document.getElementById("inspector-count");
const providerPill = document.getElementById("provider-pill");
const metricsPill = document.getElementById("metrics-pill");
const themeToggle = document.getElementById("theme-toggle");

const selectedDocIds = new Set();
const chatHistory = [];

function showStatus(msg, isError = false) {
  uploadStatus.textContent = msg;
  uploadStatus.classList.remove("hidden", "error");
  if (isError) uploadStatus.classList.add("error");
  setTimeout(() => uploadStatus.classList.add("hidden"), 4000);
}

async function refreshMetricsAndHealth() {
  try {
    const res = await fetch("/api/metrics");
    const m = await res.json();
    providerPill.textContent = `${m.active_llm_provider} · ${m.active_embedding_provider}`;
    metricsPill.textContent = `${m.document_count} docs · ${m.chunk_count} chunks · ${m.total_queries} queries`;
  } catch {
    providerPill.textContent = "Disconnected";
  }
}

async function refreshDocuments() {
  const res = await fetch("/api/documents");
  const docs = await res.json();
  docListEl.innerHTML = "";

  if (docs.length === 0) {
    docListEl.innerHTML = `<li class="doc-meta" style="padding:8px;">No documents indexed yet.</li>`;
    await refreshMetricsAndHealth();
    return;
  }

  for (const doc of docs) {
    const li = document.createElement("li");
    li.className = "doc-item";

    const checked = selectedDocIds.has(doc.doc_id) ? "checked" : "";
    li.innerHTML = `
      <label class="doc-main">
        <input type="checkbox" data-doc-id="${doc.doc_id}" ${checked} />
        <div>
          <div class="doc-name">${escapeHtml(doc.filename)}</div>
          <div class="doc-meta">${doc.file_type.toUpperCase()} · ${doc.chunk_count} chunks</div>
        </div>
      </label>
      <button class="btn-icon" data-delete-id="${doc.doc_id}" title="Delete document">✕</button>
    `;

    li.querySelector("input").addEventListener("change", (e) => {
      if (e.target.checked) selectedDocIds.add(doc.doc_id);
      else selectedDocIds.delete(doc.doc_id);
    });

    li.querySelector("[data-delete-id]").addEventListener("click", async () => {
      await fetch(`/api/documents/${doc.doc_id}`, { method: "DELETE" });
      selectedDocIds.delete(doc.doc_id);
      await refreshDocuments();
    });

    docListEl.appendChild(li);
  }
  await refreshMetricsAndHealth();
}

async function uploadFiles(files) {
  for (const file of files) {
    const form = new FormData();
    form.append("file", file);
    showStatus(`Indexing ${file.name}...`);
    const res = await fetch("/api/documents", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      showStatus(data.detail || `Failed to upload ${file.name}`, true);
    } else {
      showStatus(data.message);
    }
  }
  await refreshDocuments();
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderCitations(citations, activeIndex = null, answerText = "") {
  inspectorCount.textContent = `${citations.length} chunks`;
  inspectorBody.innerHTML = "";
  if (!citations.length) {
    inspectorBody.innerHTML = `<div class="inspector-empty">No citations returned for this response.</div>`;
    return;
  }

  const citedNums = new Set(
    Array.from(answerText.matchAll(/\[(\d+)\]/g), (m) => Number(m[1]))
  );

  for (const c of citations) {
    const card = document.createElement("div");
    card.className = "chunk-card" + (activeIndex === c.index ? " active" : "");
    card.id = `chunk-card-${c.index}`;
    const pageStr = c.page !== null ? ` · p. ${c.page}` : "";
    const citedBadge = citedNums.has(c.index) ? `<span class="badge">Cited</span>` : "";
    card.innerHTML = `
      <div class="chunk-header">
        <span>[${c.index}] ${escapeHtml(c.filename)}${pageStr}</span>
        <span style="display:flex;gap:4px;">${citedBadge}<span class="badge">RRF ${c.score}</span></span>
      </div>
      <div class="chunk-scores">
        <span>vec: ${c.vector_score}</span>
        <span>bm25: ${c.bm25_score}</span>
        <span>chunk #${c.chunk_index}</span>
      </div>
      <div class="chunk-text">${escapeHtml(c.text)}</div>
    `;
    inspectorBody.appendChild(card);
  }

  if (activeIndex !== null) {
    const target = document.getElementById(`chunk-card-${activeIndex}`);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function appendMessage(role, content, data = null) {
  if (emptyState) emptyState.classList.add("hidden");

  const div = document.createElement("div");
  div.className = `msg ${role}`;

  if (role === "user") {
    div.textContent = content;
  } else {
    const escaped = escapeHtml(content);
    const withButtons = escaped.replace(
      /\[(\d+)\]/g,
      (_, num) => `<button type="button" class="cite-btn" data-cite="${num}">[${num}]</button>`
    );
    const bodyEl = document.createElement("div");
    bodyEl.innerHTML = withButtons;
    div.appendChild(bodyEl);

    if (data && data.telemetry) {
      const t = data.telemetry;
      const flags = t.guardrail_flags.length ? ` · flags: ${t.guardrail_flags.join(",")}` : "";
      const telEl = document.createElement("div");
      telEl.className = "msg-telemetry";
      telEl.textContent =
        `retrieval ${t.retrieval_ms}ms · llm ${t.llm_ms}ms · total ${t.total_ms}ms · ` +
        `~${t.context_tokens_est} ctx tokens · ${t.grounded ? "grounded" : "refused"}${flags}`;
      div.appendChild(telEl);
    }

    if (data && data.citations) {
      div.querySelectorAll(".cite-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.dataset.cite);
          renderCitations(data.citations, idx, data.answer);
        });
      });
    }
  }

  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function sendQuery(query) {
  if (!query.trim()) return;
  appendMessage("user", query);
  chatHistory.push({ role: "user", content: query });

  sendBtn.disabled = true;
  sendBtn.textContent = "...";

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        doc_ids: selectedDocIds.size ? Array.from(selectedDocIds) : null,
        history: chatHistory.slice(-8),
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      appendMessage("assistant", `Error: ${data.detail || "Request failed"}`);
    } else {
      appendMessage("assistant", data.answer, data);
      chatHistory.push({ role: "assistant", content: data.answer });
      renderCitations(data.citations, null, data.answer);
    }
  } catch (err) {
    appendMessage("assistant", `Network error: ${err.message}`);
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Ask";
    await refreshMetricsAndHealth();
  }
}

// Event Listeners
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) uploadFiles(fileInput.files);
  fileInput.value = "";
});

syncWorkspaceBtn.addEventListener("click", async () => {
  showStatus("Syncing workspace documents...");
  const res = await fetch("/api/documents/sync-workspace", { method: "POST" });
  const loaded = await res.json();
  showStatus(loaded.length ? `Indexed ${loaded.length} workspace docs.` : "Workspace docs already indexed.");
  await refreshDocuments();
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = chatInput.value.trim();
  if (!q) return;
  chatInput.value = "";
  sendQuery(q);
});

chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => sendQuery(chip.dataset.q));
});

themeToggle.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
});

refreshDocuments();
