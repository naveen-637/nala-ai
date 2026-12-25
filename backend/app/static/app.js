"use strict";
const $ = (id) => document.getElementById(id);
const translations = {
  en: {
    stage: "LOCAL DEVELOPMENT · PHASE 10",
    heading: "Government scheme information, in your language.",
    subtitle: "A bilingual assistant for exploring welfare schemes in Tamil Nadu and across India.",
    "chat-title": "Ask the assistant",
    "language-label": "Response language",
    notice: "Offline by default. Online responses use source-constrained Gemini composition.",
    empty: "Try sending a question to test the local API.",
    "question-label": "Your question",
    placeholder: "Example: What scholarships are available for students?",
    send: "Send question ↗",
    sending: "Sending?",
    disclaimer: "Independent development project. Not an official government service. Do not enter sensitive personal information.",
    ready: "Local API ready",
    unavailable: "Local API unavailable",
    error: "Could not reach the local API. Check the server and try again."
  },
  ta: {
    stage: "??????? ?????????? ? ?????? 7",
    heading: "?????? ??????? ????????, ?????? ????????.",
    subtitle: "????????? ??????? ?????? ?????? ?????????????? ???? ??? ??????? ?????????.",
    "chat-title": "???????????? ?????????",
    "language-label": "????? ????",
    notice: "??????? ??????? ?????. ?????? ???????? ??????????????? ?????????????????????.",
    empty: "??????? API-? ??????? ??? ???????? ????????????.",
    "question-label": "?????? ??????",
    placeholder: "???????: ?????????????? ????????????? ?????",
    send: "???????? ?????????? ?",
    sending: "?????????????????",
    disclaimer: "??????? ?????????? ???????. ????????????? ?????? ???? ????. ????????? ??????? ???????? ?????? ????????.",
    ready: "??????? API ?????",
    unavailable: "??????? API ?????????????",
    error: "??????? API-? ???? ???????????. ???????????? ??????????? ???????? ????????."
  }
};
let healthy = false;
let busy = false;
function preference() { return $("language").value; }
function language() { return preference() === "ta" ? "ta" : "en"; }
function inputLanguage(q) { return preference() === "auto" ? (/[^\u0000-\u007f]/.test(q) && /[\u0b80-\u0bff]/.test(q) ? "ta" : "en") : preference(); }
let onlineAvailable = false;
function translate() {
  const lang = language(), t = translations[lang];
  document.documentElement.lang = lang;
  for (const key of ["stage","heading","subtitle","chat-title","language-label","notice","empty","question-label","disclaimer"]) {
    if ($(key)) $(key).textContent = t[key];
  }
  $("question").placeholder = t.placeholder;
  $("online-label").textContent = lang === "ta" ? "?????? ?????????? Gemini ?????????????? (?????????? ???? ??????????? Google-???? ?????????????)" : "Use Gemini for this question (sends question and public evidence to Google)";
  $("online-status").textContent = onlineAvailable ? (lang === "ta" ? "???? ??????? ?????; ??????? ???????????? ?????? ?????????." : "Online configured; opt in for each question.") : (lang === "ta" ? "??????? ???? ???????." : "Offline mode only.");
  $("send").textContent = busy ? t.sending : t.send;
  $("connection").textContent = healthy ? t.ready : t.unavailable;
  $("connection").parentElement.classList.toggle("ready", healthy);
}
function collectProfile() {
  const profile = {};
  const ageVal = $("prof-age")?.value;
  if (ageVal !== "" && ageVal !== undefined) profile.age = Number(ageVal);
  const genderVal = $("prof-gender")?.value;
  if (genderVal) profile.gender = genderVal;
  if ($("prof-student")?.checked) profile.higher_education_student = true;
  if ($("prof-farmer")?.checked) profile.landholding_farmer = true;
  if ($("prof-taxpayer")?.checked) profile.income_taxpayer = true;
  if ($("prof-account")?.checked) profile.has_bank_or_post_account = true;
  return Object.keys(profile).length ? profile : null;
}
$("language").addEventListener("change", () => { translate(); renderSchemes(); });
$("question").addEventListener("input", () => $("count").textContent = $("question").value.length + " / 1000");
function addMessage(text, role, lang) {
  $("empty")?.remove();
  const p = document.createElement("p");
  p.className = "message " + role;
  p.lang = lang;
  p.textContent = text;
  $("messages").append(p);
  $("messages").scrollTop = $("messages").scrollHeight;
}
$("chat").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  const lang = inputLanguage(question);
  if (!question || busy) return;
  busy = true;
  $("send").disabled = true;
  $("question").disabled = true;
  $("language").disabled = true;
  $("error").textContent = "";
  translate();
  addMessage(question, "user", lang);
  try {
    const profile = collectProfile();
    const endpoint = profile ? "/api/assess" : "/api/chat";
    const payload = profile
      ? {question, language: preference(), use_online: $("use-online").checked && onlineAvailable, profile}
      : {question, language: preference(), use_online: $("use-online").checked && onlineAvailable};
    const response = await fetch(endpoint, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
    if (!response.ok) throw new Error("API error");
    const data = await response.json();
    healthy = true;
    const mode = {gemini_grounded:"Gemini ? grounded evidence",offline:"Offline · local evidence",offline_fallback:"Offline fallback ? "+(data.fallback_reason || "unavailable"),refusal:"Insufficient evidence"};
    const tag = document.createElement("p"); tag.className="source-date"; tag.textContent=mode[data.mode] || ""; $("messages").append(tag);
    addMessage(data.answer, "assistant", data.language);
    for (const url of (data.citations || [])) {
      const a = document.createElement("a"); a.href = url; a.target = "_blank"; a.rel = "noopener noreferrer"; a.textContent = "Official source ↗"; $("messages").append(a);
    }
    $("question").value = "";
    $("count").textContent = "0 / 1000";
  } catch {
    healthy = false;
    $("error").textContent = translations[language()].error;
  } finally {
    busy = false;
    $("send").disabled = false;
    $("question").disabled = false;
    $("language").disabled = false;
    $("use-online").checked = false;
    refreshHealth();
    translate();
  }
});
function refreshHealth() { fetch("/health").then(r => {if (!r.ok) throw new Error(); return r.json();})
  .then(data => {healthy = data.status === "ok"; onlineAvailable = data.generation_ready; $("use-online").disabled = !onlineAvailable; translate();})
  .catch(() => {healthy = false; onlineAvailable = false; $("use-online").disabled = true; translate();}); }
refreshHealth();

let schemeRecords = [];
function renderSchemes() {
  const list = $("scheme-list");
  if (!list) return;
  const lang = language();
  list.textContent = "";
  if ($("scheme-count")) $("scheme-count").textContent = schemeRecords.length ? String(schemeRecords.length) : "";
  for (const s of schemeRecords) {
    const div = document.createElement("div");
    div.className = "scheme-item";
    div.textContent = (lang === "ta" && s.name_ta ? s.name_ta : s.name_en) + " (" + s.category + ")";
    list.append(div);
  }
}
async function fetchSchemes() {
  try {
    const response = await fetch("/api/schemes");
    if (!response.ok) throw new Error();
    schemeRecords = await response.json();
    renderSchemes();
  } catch {
    if ($("scheme-list")) $("scheme-list").textContent = translations[language()].error;
  }
}
fetchSchemes();
