import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";

import "./App.css";

const DEFAULT_API_BASE_URL = "http://localhost:8000";
const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE_URL
).replace(/\/$/, "");

const CUSTOM_PRESET_ID = "custom";
const STORAGE_KEYS = {
  interestProfile: "interestProfile",
  presetId: "interestPresetId",
};
const GENERATION_OPTIONS = {
  numTopArticles: 5,
  numWikiPassages: 3,
};

const INTEREST_PRESETS = [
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
  const [interestProfile, setInterestProfile] = useState("");
  const [selectedPresetId, setSelectedPresetId] = useState(CUSTOM_PRESET_ID);
  const [generatedMarkdown, setGeneratedMarkdown] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [generationError, setGenerationError] = useState("");

  useEffect(() => {
    // Restore the reader's last saved profile without sending it anywhere.
    const savedInterestProfile = localStorage.getItem(
      STORAGE_KEYS.interestProfile,
    );
    if (savedInterestProfile) {
      setInterestProfile(savedInterestProfile);
    }

    const savedPresetId = localStorage.getItem(STORAGE_KEYS.presetId);
    if (savedPresetId) {
      setSelectedPresetId(savedPresetId);
    }
  }, []);

  function selectPreset(preset) {
    setSelectedPresetId(preset.id);
    setInterestProfile(preset.text);
  }

  function selectCustomProfile() {
    setSelectedPresetId(CUSTOM_PRESET_ID);
    setInterestProfile("");
  }

  function updateInterestProfile(event) {
    setInterestProfile(event.target.value);
    setSelectedPresetId(CUSTOM_PRESET_ID);
  }

  function saveInterestProfile() {
    localStorage.setItem(
      STORAGE_KEYS.interestProfile,
      interestProfile.trim(),
    );
    localStorage.setItem(STORAGE_KEYS.presetId, selectedPresetId);
    alert("Saved");
  }

  async function generateBrief(interestOverride) {
    const overrideText =
      typeof interestOverride === "string" ? interestOverride : "";
    const requestedInterestProfile = (
      overrideText ||
      interestProfile ||
      localStorage.getItem(STORAGE_KEYS.interestProfile) ||
      ""
    ).trim();

    if (!requestedInterestProfile) {
      return;
    }

    setIsGenerating(true);
    setGenerationError("");

    try {
      // Keep this payload aligned with the FastAPI GenerateRequest model.
      const response = await fetch(`${API_BASE_URL}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          interest_profile: requestedInterestProfile,
          num_top_articles: GENERATION_OPTIONS.numTopArticles,
          num_wiki_passages: GENERATION_OPTIONS.numWikiPassages,
        }),
      });

      if (!response.ok) {
        const responseText = await response.text();
        throw new Error(
          `Backend error (${response.status}): ${responseText}`,
        );
      }

      const responseBody = await response.json();
      setGeneratedMarkdown(responseBody?.markdown || "");
    } catch (error) {
      setGeneratedMarkdown("");
      setGenerationError(
        error instanceof Error ? error.message : String(error),
      );
    } finally {
      setIsGenerating(false);
    }
  }

  const hasInterestProfile = Boolean(interestProfile.trim());
  const generationStatus = isGenerating
    ? "Generating newsletter."
    : generatedMarkdown
      ? "Newsletter generated."
      : "";

  return (
    <main className="app-shell" aria-busy={isGenerating}>
      <div className="app-content">
        <h1 className="app-title">Contextual News</h1>

        <section
          className="preset-section"
          aria-labelledby="quick-picks-heading"
        >
          <h2 id="quick-picks-heading" className="section-label">
            Quick picks
          </h2>
          <div className="preset-list">
            {INTEREST_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className="preset-button"
                aria-pressed={selectedPresetId === preset.id}
                onClick={() => selectPreset(preset)}
              >
                {preset.label}
              </button>
            ))}

            <button
              type="button"
              className="preset-button"
              aria-pressed={selectedPresetId === CUSTOM_PRESET_ID}
              onClick={selectCustomProfile}
            >
              Custom
            </button>
          </div>
        </section>

        <section aria-labelledby="interest-profile-label">
          <label
            id="interest-profile-label"
            className="interest-label"
            htmlFor="interest"
          >
            Interest Profile
          </label>
          <textarea
            id="interest"
            className="interest-input"
            value={interestProfile}
            onChange={updateInterestProfile}
            rows={8}
            placeholder="Describe what you want to understand…"
          />

          <div className="action-list">
            <button
              type="button"
              className="action-button action-button--primary"
              onClick={saveInterestProfile}
              disabled={!hasInterestProfile}
            >
              Save
            </button>

            <button
              type="button"
              className="action-button action-button--secondary"
              onClick={() => generateBrief()}
              disabled={!hasInterestProfile || isGenerating}
            >
              {isGenerating ? "Generating…" : "Generate"}
            </button>
          </div>
        </section>

        {generationError ? (
          <p className="generation-error" role="alert">
            {generationError}
          </p>
        ) : null}

        <p className="visually-hidden" aria-live="polite">
          {generationStatus}
        </p>

        {generatedMarkdown ? (
          <article className="newsletter" aria-label="Generated newsletter">
            <ReactMarkdown>{generatedMarkdown}</ReactMarkdown>
          </article>
        ) : null}
      </div>
    </main>
  );
}
