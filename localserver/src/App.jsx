import { useEffect, useState } from "react";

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

  useEffect(() => {
    const saved = localStorage.getItem("interestProfile");
    if (saved) setInterest(saved);

    const savedPreset = localStorage.getItem("interestPresetId");
    if (savedPreset) setSelectedPresetId(savedPreset);
  }, []);

  function choosePreset(preset) {
    setSelectedPresetId(preset.id);
    setInterest(preset.text);
  }

  function saveInterest() {
    localStorage.setItem("interestProfile", interest.trim());
    localStorage.setItem("interestPresetId", selectedPresetId);
    alert("Saved");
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
            onClick={() => setSelectedPresetId("custom")}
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

      <label htmlFor="interest" style={{ display: "block", fontWeight: 600, marginBottom: 8 }}>
        Interest Profile
      </label>
      <textarea
        id="interest"
        value={interest}
        onChange={(e) => {
          setInterest(e.target.value);
          setSelectedPresetId("custom"); // if they type, treat as custom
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

      <button
        onClick={saveInterest}
        disabled={!interest.trim()}
        style={{
          marginTop: 14,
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
      </div>
    </div>
  );
}