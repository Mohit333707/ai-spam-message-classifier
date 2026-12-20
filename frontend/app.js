const API = "";

async function loadStats() {
  try {
    const res = await fetch(`${API}/api/stats`);
    const s = await res.json();
    document.getElementById("stats").textContent =
      `${s.model} · trained on ${s.training_messages} messages ` +
      `(${s.spam_examples} spam / ${s.ham_examples} ham) · ` +
      `hold-out accuracy ${(s.holdout_accuracy * 100).toFixed(1)}%`;
  } catch (e) {
    document.getElementById("stats").textContent = "Could not load model info.";
  }
}

const EXAMPLES = {
  spam: "Congratulations! You have won a FREE iPhone 15. Click here to claim your prize now before it expires!",
  ham: "Hey, are we still meeting for coffee tomorrow at 4? Let me know if the time still works for you.",
};

function tryExample(kind) {
  document.getElementById("message").value = EXAMPLES[kind];
  classify();
}

function showResult(data) {
  const section = document.getElementById("result");
  const verdict = document.getElementById("verdict");
  const fill = document.getElementById("meterFill");
  section.classList.remove("hidden");
  const isSpam = data.label === "spam";
  verdict.textContent = isSpam ? "🚨 SPAM" : "✅ Not spam (ham)";
  verdict.className = isSpam ? "spam" : "ham";
  fill.style.width = `${(data.spam_probability * 100).toFixed(1)}%`;
  fill.style.background = isSpam ? "#ef4444" : "#22c55e";
  document.getElementById("prob").textContent =
    `Spam probability: ${(data.spam_probability * 100).toFixed(1)}%`;
  document.getElementById("confidence").textContent =
    `Model confidence: ${(data.confidence * 100).toFixed(1)}%`;
  const wordsDiv = document.getElementById("words");
  if (data.top_spam_words && data.top_spam_words.length) {
    wordsDiv.innerHTML = "<p>Words that pushed it towards spam:</p>" +
      data.top_spam_words.map(w =>
        `<span class="chip">${w.word} (+${w.score})</span>`).join("");
  } else {
    wordsDiv.innerHTML = "<p class='muted'>No strong spam-indicative words found.</p>";
  }
  section.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function classify() {
  const text = document.getElementById("message").value.trim();
  if (text.length < 3) { alert("Please paste a message first."); return; }
  const res = await fetch(`${API}/api/classify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) { alert("Error: " + (await res.text())); return; }
  showResult(await res.json());
}

async function classifyBatch() {
  const lines = document.getElementById("batch").value
    .split("\n").map(l => l.trim()).filter(Boolean);
  if (!lines.length) { alert("Paste at least one message."); return; }
  const res = await fetch(`${API}/api/classify-batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ texts: lines.slice(0, 20) }),
  });
  if (!res.ok) { alert("Error: " + (await res.text())); return; }
  const data = await res.json();
  document.getElementById("batchResults").innerHTML = data.results.map(r =>
    `<li><strong class="${r.label}">${r.label.toUpperCase()}</strong> ` +
    `(${(r.spam_probability * 100).toFixed(0)}% spam) — ${r.text}</li>`).join("");
}

loadStats();
