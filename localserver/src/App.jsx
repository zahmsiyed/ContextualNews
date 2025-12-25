import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";

const PRESETS = [
  {
    id: "geo",
    label: "Geopolitics & Conflict",
    text: "Geopolitics, conflicts, alliances, sanctions, diplomacy, and great-power competition.",
  },
  {
    id: "uspol",
    label: "US Politics & Institutions",
    text: "US politics: elections, Congress, courts, federal agencies, and policy decisions (focus on what changed and why).",
  },
  {
    id: "ai",
    label: "AI & Tech Policy",
    text: "AI/ML developments, regulation, safety policy, major labs, hardware supply chains, and tech industry governance.",
  },
  {
    id: "health",
    label: "Global Health",
    text: "Global health systems, infectious disease, public health funding, and health policy impacts.",
  },
];

export default function App() {
  const [interest, setInterest] = useState("");
  const [selectedPresetId, setSelectedPresetId] = useState("custom");
  const [resultMarkdown, setResultMarkdown] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [genError, setGenError] = useState("");

  useEffect(() => {
    const saved = localStorage.getItem("interestProfile");
    if (saved) setInterest(saved);

    const savedPreset = localStorage.getItem("interestPresetId");
    if (savedPreset) setSelectedPresetId(savedPreset);
  }, []);

  function choosePreset(preset) {
    setSelectedPresetId(preset.id);
    setInterest(preset.text);
    generateBrief(preset.text);
  }

  function saveInterest() {
    localStorage.setItem("interestProfile", interest.trim());
    localStorage.setItem("interestPresetId", selectedPresetId);
    alert("Saved");
  }

  async function generateBrief(overrideInterest) {
    const overrideText = typeof overrideInterest === "string" ? overrideInterest : "";
    const interestProfile = (
      overrideText ||
      interest ||
      localStorage.getItem("interestProfile") ||
      ""
    ).trim();
    if (!interestProfile) return;

    setIsGenerating(true);
    setGenError("");

    try {
      const resp = await fetch("http://localhost:8000/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          interest_profile: interestProfile,
          num_top_articles: 5,
          num_wiki_passages: 3,
        }),
      });

      if (!resp.ok) {
        const text = await resp.text();
        throw new Error(`Backend error (${resp.status}): ${text}`);
      }

      const data = await resp.json();
      setResultMarkdown(data?.markdown || "");
    } catch (e) {
      setResultMarkdown("");
      setGenError(e instanceof Error ? e.message : String(e));
    } finally {
      setIsGenerating(false);
    }
  }

  return (
    <div
      style={{
        minHeight: "100vh",
        display: "flex",
        justifyContent: "center",
        fontFamily: "system-ui",
      }}
    >
      <div
        style={{
          width: "100%",
          maxWidth: 720,
          padding: 24,
        }}
      >
        <h1>Contextual News</h1>

        <div style={{ marginBottom: 12 }}>
          <div style={{ fontWeight: 600, marginBottom: 8 }}>Quick picks</div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {PRESETS.map((p) => (
              <button
                key={p.id}
                onClick={() => choosePreset(p)}
                style={{
                  padding: "8px 10px",
                  borderRadius: 999,
                  border: "1px solid #111",
                  background: selectedPresetId === p.id ? "#fff" : "#111",
                  color: selectedPresetId === p.id ? "#111" : "#fff",
                  cursor: "pointer",
                }}
              >
                {p.label}
              </button>
            ))}

            <button
              onClick={() => {
                setSelectedPresetId("custom");
                setInterest("");
              }}
              style={{
                padding: "8px 10px",
                borderRadius: 999,
                border: "1px solid #111",
                background: selectedPresetId === "custom" ? "#fff" : "#111",
                color: selectedPresetId === "custom" ? "#111" : "#fff",
                cursor: "pointer",
              }}
            >
              Custom
            </button>
          </div>
        </div>

        <label
          htmlFor="interest"
          style={{ display: "block", fontWeight: 600, marginBottom: 8 }}
        >
          Interest Profile
        </label>
        <textarea
          id="interest"
          value={interest}
          onChange={(e) => {
            setInterest(e.target.value);
            setSelectedPresetId("custom");
          }}
          rows={8}
          placeholder="Describe what you want to understand…"
          style={{
            width: "100%",
            padding: 12,
            fontSize: 15,
            lineHeight: 1.5,
            borderRadius: 8,
            border: "1px solid #ccc",
          }}
        />

        <div style={{ marginTop: 14, display: "flex", gap: 10 }}>
          <button
            onClick={saveInterest}
            disabled={!interest.trim()}
            style={{
              padding: "10px 16px",
              borderRadius: 8,
              border: "none",
              background: "#111",
              color: "#fff",
              cursor: "pointer",
              opacity: interest.trim() ? 1 : 0.5,
            }}
          >
            Save
          </button>

          <button
            onClick={() => generateBrief()}
            disabled={!interest.trim() || isGenerating}
            style={{
              padding: "10px 16px",
              borderRadius: 8,
              border: "1px solid #111",
              background: "#fff",
              color: "#111",
              cursor: "pointer",
              opacity: !interest.trim() || isGenerating ? 0.5 : 1,
            }}
          >
            {isGenerating ? "Generating…" : "Generate"}
          </button>
        </div>

        {genError ? (
          <div style={{ marginTop: 14, color: "#b00020" }}>
            {genError}
          </div>
        ) : null}

        {resultMarkdown ? (
          <div style={{ marginTop: 28, paddingTop: 16, borderTop: "1px solid #eee" }}>
            <ReactMarkdown>{resultMarkdown}</ReactMarkdown>
          </div>
        ) : null}
      </div>
    </div>
  );
}
