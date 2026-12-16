"""CSS theme for SmartEstate AI (dark navy / black, gradients, responsive)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

:root {
  --bg: #050A16;
  --surface: rgba(16, 27, 54, 0.72);
  --surface-solid: #0C172F;
  --border: rgba(125, 155, 225, 0.17);
  --text: #E8EEFB;
  --muted: #93A4C7;
  --blue: #4F8CFF;
  --cyan: #22D3EE;
  --gold: #F5C26B;
  --good: #34D399;
  --radius: 16px;
}

html, body, .stApp, [data-testid="stMarkdownContainer"], label, input, textarea, select, button {
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}
h1, h2, h3, h4, .se-display {
  font-family: 'Sora', 'Inter', 'Segoe UI', system-ui, sans-serif !important;
  letter-spacing: -0.015em;
}

.stApp {
  background:
    radial-gradient(1100px 560px at 8% -8%, rgba(79,140,255,0.20), transparent 60%),
    radial-gradient(900px 520px at 100% 0%, rgba(34,211,238,0.10), transparent 55%),
    linear-gradient(180deg, #050A16 0%, #02050C 100%);
  color: var(--text);
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #07112B 0%, #03060F 100%);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] [role="radiogroup"] { gap: 0.15rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: 0.55rem 0.8rem; border-radius: 12px; width: 100%;
  transition: background 0.2s ease, transform 0.2s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(79,140,255,0.12); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg, rgba(79,140,255,0.28), rgba(34,211,238,0.10));
  box-shadow: inset 2px 0 0 var(--cyan);
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
.se-brand { display: flex; align-items: center; gap: 0.65rem; padding: 0.3rem 0.4rem 1rem; }
.se-brand-mark {
  width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; font-size: 1.2rem;
  background: linear-gradient(135deg, var(--blue), var(--cyan)); box-shadow: 0 6px 22px rgba(79,140,255,0.45);
}
.se-brand-name { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.15rem; line-height: 1.1; }
.se-brand-sub { color: var(--muted); font-size: 0.74rem; }

/* ---------- Hero (the one orchestrated entrance) ---------- */
.se-hero {
  position: relative; overflow: hidden; border-radius: 24px; padding: 3rem 2.4rem;
  border: 1px solid var(--border);
  background: linear-gradient(135deg, rgba(14,28,64,0.95) 0%, rgba(5,10,22,0.95) 60%);
  animation: se-rise 0.8s ease both;
}
.se-hero::before {
  content: ""; position: absolute; inset: -40% -10% auto auto; width: 70%; height: 140%;
  background: radial-gradient(closest-side, rgba(34,211,238,0.22), transparent 70%); pointer-events: none;
}
.se-hero h1 {
  font-size: clamp(2rem, 4.6vw, 3.4rem); line-height: 1.08; margin: 0 0 0.9rem 0; max-width: 16ch;
  background: linear-gradient(95deg, #FFFFFF 10%, #9CC2FF 55%, #5EE3F5 100%);
  background-size: 200% auto; -webkit-background-clip: text; background-clip: text; color: transparent;
  animation: se-shimmer 7s linear infinite;
}
.se-hero p { color: var(--muted); font-size: 1.05rem; max-width: 52ch; line-height: 1.6; margin-bottom: 0; }
.se-skyline { position: absolute; right: 0; bottom: 0; width: min(48%, 520px); opacity: 0.9; pointer-events: none; }
@keyframes se-rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes se-shimmer { to { background-position: 200% center; } }

/* ---------- Cards ---------- */
.se-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 1.25rem 1.3rem; backdrop-filter: blur(8px); height: 100%;
}
.se-card h4 { margin: 0 0 0.35rem 0; font-size: 1.02rem; }
.se-card p { margin: 0; color: var(--muted); font-size: 0.92rem; line-height: 1.55; }
.se-card-icon { font-size: 1.5rem; margin-bottom: 0.5rem; }
.se-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin: 0.8rem 0 1.6rem; }
.se-kpi { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 1.05rem 1.2rem; }
.se-kpi-label { color: var(--muted); font-size: 0.82rem; }
.se-kpi-value { font-family: 'Sora', sans-serif; font-size: 1.65rem; font-weight: 700; margin-top: 0.15rem; }
.se-kpi-sub { color: var(--muted); font-size: 0.78rem; margin-top: 0.1rem; }
.se-step { display: flex; gap: 0.9rem; align-items: flex-start; }
.se-step-n {
  flex: 0 0 34px; height: 34px; border-radius: 50%; display: grid; place-items: center; font-weight: 700;
  background: linear-gradient(135deg, var(--blue), var(--cyan)); color: #03101f;
}
.se-section-title { margin: 2.2rem 0 0.2rem; font-size: 1.5rem; }
.se-section-sub { color: var(--muted); margin-bottom: 0.6rem; max-width: 70ch; }

/* ---------- Result ---------- */
.se-result {
  border-radius: 22px; padding: 1.8rem 2rem; border: 1px solid rgba(245,194,107,0.35);
  background: linear-gradient(135deg, rgba(79,140,255,0.20), rgba(34,211,238,0.07) 55%, rgba(245,194,107,0.10));
  animation: se-rise 0.5s ease both;
}
.se-result-label { color: var(--muted); font-size: 0.9rem; }
.se-result-price {
  font-family: 'Sora', sans-serif; font-weight: 700; font-size: clamp(2rem, 5vw, 3.1rem); color: var(--gold);
  line-height: 1.1; margin: 0.2rem 0;
}
.se-result-sub { color: var(--text); font-size: 1rem; }
.se-pill {
  display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px; font-size: 0.78rem;
  background: rgba(52,211,153,0.14); color: var(--good); border: 1px solid rgba(52,211,153,0.35);
}
.se-note { color: var(--muted); font-size: 0.85rem; }

/* ---------- Streamlit widgets ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius: 12px; border: 1px solid var(--border); transition: transform 0.15s ease, box-shadow 0.2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  transform: translateY(-1px); box-shadow: 0 8px 24px rgba(79,140,255,0.28);
}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"],
.stButton > button[data-testid="stBaseButton-primary"], [data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(95deg, var(--blue), #2AB6F0); border: none; color: #04101f; font-weight: 600;
}
[data-testid="stForm"] { border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface); }
[data-testid="stTabs"] button[role="tab"] { font-weight: 500; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
[data-testid="stSpinner"] i, [data-testid="stSpinner"] svg { border-top-color: var(--cyan) !important; }

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
  .se-skyline { opacity: 0.25; width: 80%; }
  .se-hero { padding: 2rem 1.3rem; }
}
@media (max-width: 640px) {
  .block-container { padding-left: 0.9rem; padding-right: 0.9rem; padding-top: 1.2rem; }
  .se-hero h1 { max-width: none; }
  .se-result { padding: 1.3rem 1.2rem; }
  .se-grid { grid-template-columns: 1fr 1fr; gap: 0.7rem; }
  .se-kpi-value { font-size: 1.3rem; }
}
@media (prefers-reduced-motion: reduce) {
  .se-hero, .se-result, .se-hero h1 { animation: none !important; }
}
</style>
"""

SKYLINE_SVG = """
<svg class="se-skyline" viewBox="0 0 520 220" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<defs>
<linearGradient id="g1" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#4F8CFF" stop-opacity="0.85"/><stop offset="1" stop-color="#0B1630" stop-opacity="0.9"/></linearGradient>
<linearGradient id="g2" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#22D3EE" stop-opacity="0.7"/><stop offset="1" stop-color="#0B1630" stop-opacity="0.9"/></linearGradient>
</defs>
<rect x="10" y="120" width="52" height="100" rx="3" fill="url(#g1)"/>
<rect x="72" y="70" width="64" height="150" rx="3" fill="url(#g2)"/>
<rect x="146" y="105" width="48" height="115" rx="3" fill="url(#g1)"/>
<rect x="204" y="30" width="70" height="190" rx="3" fill="url(#g1)"/>
<rect x="284" y="85" width="56" height="135" rx="3" fill="url(#g2)"/>
<rect x="350" y="55" width="62" height="165" rx="3" fill="url(#g1)"/>
<rect x="422" y="110" width="46" height="110" rx="3" fill="url(#g2)"/>
<rect x="478" y="140" width="34" height="80" rx="3" fill="url(#g1)"/>
<g fill="#F5C26B" fill-opacity="0.85">
<rect x="216" y="50" width="8" height="10"/><rect x="232" y="50" width="8" height="10"/><rect x="248" y="70" width="8" height="10"/>
<rect x="216" y="90" width="8" height="10"/><rect x="248" y="110" width="8" height="10"/><rect x="232" y="130" width="8" height="10"/>
<rect x="364" y="80" width="8" height="10"/><rect x="380" y="100" width="8" height="10"/><rect x="364" y="120" width="8" height="10"/>
<rect x="86" y="95" width="8" height="10"/><rect x="104" y="125" width="8" height="10"/><rect x="298" y="110" width="8" height="10"/>
</g>
</svg>
"""
