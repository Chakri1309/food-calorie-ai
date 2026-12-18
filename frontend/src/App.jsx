import { useEffect, useMemo, useRef, useState } from "react";

import { analyzeMeal, getConfig, getSamples, sampleAsFile } from "./api.js";

const DEFAULTS = {
  confidence: 0.25,
  tta: false,
  sam_enabled: true,
  gemini_available: false,
  max_upload_mb: 15,
};

function formatNumber(value, digits = 0) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return number.toFixed(digits);
}

function confidenceLabel(value) {
  if (value >= 0.75) return "high confidence";
  if (value >= 0.45) return "medium confidence";
  return "low confidence";
}

function elapsedLabel(seconds) {
  if (seconds < 60) return `${seconds}s`;
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

function fileStem(name) {
  return String(name || "meal").replace(/\.[^.]+$/, "");
}

function downloadJson(payload, name) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `${fileStem(name)}_result.json`;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function App() {
  const [config, setConfig] = useState(null);
  const [samples, setSamples] = useState([]);
  const [bootError, setBootError] = useState("");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [dragging, setDragging] = useState(false);
  const [confidence, setConfidence] = useState(DEFAULTS.confidence);
  const [tta, setTta] = useState(DEFAULTS.tta);
  const [useSam, setUseSam] = useState(DEFAULTS.sam_enabled);
  const [useGemini, setUseGemini] = useState(false);
  const [servingScale, setServingScale] = useState(1);
  const [result, setResult] = useState(null);
  const [resultKey, setResultKey] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [sampleLoading, setSampleLoading] = useState("");
  const inputRef = useRef(null);

  const geminiAvailable = Boolean(config?.gemini_available);
  const maxUploadMb = Number(config?.max_upload_mb ?? DEFAULTS.max_upload_mb);

  useEffect(() => {
    let cancelled = false;
    Promise.all([getConfig(), getSamples()])
      .then(([nextConfig, samplePayload]) => {
        if (cancelled) return;
        setConfig(nextConfig);
        setConfidence(Number(nextConfig.confidence ?? DEFAULTS.confidence));
        setTta(Boolean(nextConfig.tta));
        setUseSam(Boolean(nextConfig.sam_enabled));
        setUseGemini(Boolean(nextConfig.gemini_available));
        setSamples(samplePayload.samples || []);
      })
      .catch((reason) => {
        if (!cancelled) {
          setBootError(
            `${reason.message} Make sure the FastAPI server is running on port 8000.`,
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!loading) {
      setElapsed(0);
      return undefined;
    }
    const started = Date.now();
    const timer = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [loading]);

  const analysisKey = useMemo(
    () =>
      JSON.stringify({
        name: file?.name,
        size: file?.size,
        modified: file?.lastModified,
        confidence,
        tta,
        useSam,
        useGemini,
        servingScale,
      }),
    [file, confidence, tta, useSam, useGemini, servingScale],
  );
  const stale = Boolean(result && resultKey && resultKey !== analysisKey);

  function chooseFile(nextFile) {
    if (!nextFile || loading) return;
    if (!nextFile.type.startsWith("image/")) {
      setError("Choose a JPEG, PNG, or WebP image.");
      return;
    }
    if (nextFile.size > maxUploadMb * 1024 * 1024) {
      setError(`Image is larger than ${maxUploadMb} MB.`);
      return;
    }
    setFile(nextFile);
    setError("");
    setResult(null);
    setResultKey("");
  }

  function onInputChange(event) {
    chooseFile(event.target.files?.[0]);
    event.target.value = "";
  }

  function onDrop(event) {
    event.preventDefault();
    setDragging(false);
    chooseFile(event.dataTransfer.files?.[0]);
  }

  async function useSample(sample) {
    if (loading) return;
    setSampleLoading(sample.name);
    setError("");
    try {
      const nextFile = await sampleAsFile(sample);
      chooseFile(nextFile);
    } catch (reason) {
      setError(reason.message);
    } finally {
      setSampleLoading("");
    }
  }

  async function runAnalysis() {
    if (!file || loading) return;
    setLoading(true);
    setError("");
    try {
      const payload = await analyzeMeal({
        file,
        confidence,
        tta,
        useSam,
        useGemini,
        servingScale,
      });
      setResult(payload);
      setResultKey(analysisKey);
    } catch (reason) {
      setError(reason.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="shell">
      <header className="site-head">
        <a className="brand" href="/" aria-label="FoodLens AI home">
          <span className="brand-mark" aria-hidden="true" />
          FoodLens <span>AI</span>
        </a>
        <div className="head-meta">
          <span
            className={`status-pill ${geminiAvailable ? "status-ready" : ""}`}
          >
            <span className="status-dot" aria-hidden="true" />
            {!config
              ? "Connecting"
              : geminiAvailable
                ? "Gemini ready"
                : "Serving priors"}
          </span>
          <a className="docs-link" href="/docs" target="_blank" rel="noreferrer">
            API docs <span aria-hidden="true">↗</span>
          </a>
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <div className="pill-row">
              <span className="pill">YOLOv8 detection</span>
              <span className="pill">SAM2 masks</span>
              <span className="pill">Gemini optional</span>
              <span className="pill">Local nutrition</span>
            </div>
            <h1>
              See what&apos;s on your plate.
              <span> Know what it adds up to.</span>
            </h1>
            <p>
              Upload a meal photo. FoodLens finds each food, segments it,
              estimates the portion, and turns grams into calories and macros —
              with every number traceable.
            </p>
          </div>
          <div className="hero-art" aria-hidden="true">
            <div className="plate-ring plate-ring-one" />
            <div className="plate-ring plate-ring-two" />
            <div className="plate-core">
              <span>532</span>
              <small>kcal demo</small>
            </div>
          </div>
        </section>

        {bootError && (
          <div className="alert alert-warn" role="alert">
            <strong>API unavailable.</strong> {bootError}
          </div>
        )}
        {error && (
          <div className="alert alert-error" role="alert">
            <strong>Something went wrong.</strong> {error}
          </div>
        )}

        <div className="workspace">
          <section className="card controls-card">
            <div className="card-heading">
              <span className="step">01</span>
              <h2>Choose a meal photo</h2>
            </div>

            <div
              className={`dropzone ${dragging ? "is-dragging" : ""} ${
                preview ? "has-image" : ""
              }`}
              role="button"
              tabIndex={0}
              onClick={() => inputRef.current?.click()}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  inputRef.current?.click();
                }
              }}
              onDragEnter={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragOver={(event) => event.preventDefault()}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
              aria-label="Upload a meal photo"
            >
              {preview ? (
                <>
                  <img src={preview} alt="Selected meal preview" />
                  <span className="dropzone-overlay">Click to replace</span>
                </>
              ) : (
                <div className="dropzone-empty">
                  <span className="dropzone-icon" aria-hidden="true">
                    ↑
                  </span>
                  <strong>Drop a photo here</strong>
                  <span>or click to browse · JPEG, PNG, WebP · max {maxUploadMb} MB</span>
                </div>
              )}
              <input
                ref={inputRef}
                className="visually-hidden"
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={onInputChange}
                tabIndex={-1}
              />
            </div>

            {file && (
              <div className="file-row">
                <span className="file-name" title={file.name}>
                  {file.name}
                </span>
                <button
                  className="text-button"
                  type="button"
                  onClick={() => {
                    setFile(null);
                    setResult(null);
                    setResultKey("");
                    setError("");
                  }}
                  disabled={loading}
                >
                  Remove
                </button>
              </div>
            )}

            {samples.length > 0 && (
              <div className="samples">
                <div className="section-label">No photo handy? Try the demo</div>
                <div className="sample-grid">
                  {samples.map((sample) => (
                    <button
                      className="sample-card"
                      key={sample.name}
                      type="button"
                      onClick={() => useSample(sample)}
                      disabled={loading || Boolean(sampleLoading)}
                    >
                      <img src={sample.url} alt={sample.label} />
                      <span>
                        <strong>{sample.label}</strong>
                        <small>
                          {sampleLoading === sample.name
                            ? "Loading…"
                            : sample.credit || "Demo image"}
                        </small>
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="divider" />

            <div className="card-heading">
              <span className="step">02</span>
              <h2>Analysis settings</h2>
            </div>

            <label className="range-row">
              <span>
                Detection confidence
                <strong>{Number(confidence).toFixed(2)}</strong>
              </span>
              <input
                type="range"
                min="0.05"
                max="0.9"
                step="0.05"
                value={confidence}
                onChange={(event) => setConfidence(Number(event.target.value))}
                disabled={loading}
              />
              <small>Lower finds more food; higher reduces false positives.</small>
            </label>

            <label className="range-row">
              <span>
                Portion adjustment
                <strong>{Number(servingScale).toFixed(2)}×</strong>
              </span>
              <input
                type="range"
                min="0.5"
                max="2"
                step="0.05"
                value={servingScale}
                onChange={(event) => setServingScale(Number(event.target.value))}
                disabled={loading}
              />
              <small>Use if the plate is larger or smaller than it looks.</small>
            </label>

            <div className="toggle-list">
              <Toggle
                checked={useSam}
                onChange={setUseSam}
                disabled={loading}
                title="SAM2 segmentation"
                description="Turn detector boxes into clean food masks."
              />
              <Toggle
                checked={tta}
                onChange={setTta}
                disabled={loading}
                title="Test-time augmentation"
                description="Often helps recall, but analysis is slower."
              />
              <Toggle
                checked={useGemini}
                onChange={setUseGemini}
                disabled={loading || !geminiAvailable}
                title="Gemini portion estimation"
                description={
                  geminiAvailable
                    ? `Image-specific grams and food-label checks with ${config?.gemini_model || "Gemini"}. Uses API credits.`
                    : "Add GEMINI_API_KEY to .env to enable image-specific grams and label checks."
                }
              />
            </div>

            <button
              className="primary-button"
              type="button"
              onClick={runAnalysis}
              disabled={!file || loading}
            >
              {loading ? (
                <>
                  <span className="button-spinner" aria-hidden="true" />
                  Analyzing… {elapsedLabel(elapsed)}
                </>
              ) : (
                "Analyze meal"
              )}
            </button>
            <p className="button-note">
              The first analysis can take a minute on CPU while models load.
            </p>
          </section>

          <section className="card result-card" aria-live="polite">
            <div className="card-heading">
              <span className="step">03</span>
              <h2>Meal breakdown</h2>
              {result && (
                <span className="timestamp">
                  {new Date(result.analyzed_at).toLocaleTimeString([], {
                    hour: "2-digit",
                    minute: "2-digit",
                  })}
                </span>
              )}
            </div>

            {loading ? (
              <LoadingState elapsed={elapsed} />
            ) : result ? (
              <ResultView payload={result} stale={stale} />
            ) : (
              <EmptyState />
            )}
          </section>
        </div>

        <section className="how-strip" aria-label="How FoodLens works">
          <div>
            <span>Detect</span>
            <strong>YOLOv8 finds food regions</strong>
            <small>Non-food detections are dropped before nutrition lookup.</small>
          </div>
          <div>
            <span>Segment</span>
            <strong>SAM2 refines each ROI</strong>
            <small>Box prompts keep masks focused on actual food.</small>
          </div>
          <div>
            <span>Estimate</span>
            <strong>Gemini + serving prior</strong>
            <small>Bounded fusion keeps portions plausible.</small>
          </div>
          <div>
            <span>Count</span>
            <strong>Local nutrition table</strong>
            <small>Grams become kcal and macros, fully traceable.</small>
          </div>
        </section>
      </main>

      <footer className="site-foot">
        <p>
          FoodLens AI is a computer-vision demo, not a dietary or medical tool.
          Portions and calories are estimates. Use the evaluation scripts to
          measure accuracy on your own labeled data.
        </p>
        <span>YOLOv8 · SAM2 · Gemini · React + FastAPI</span>
      </footer>
    </div>
  );
}

function Toggle({ checked, onChange, disabled, title, description }) {
  return (
    <label className={`toggle-row ${disabled ? "is-disabled" : ""}`}>
      <span className="toggle-copy">
        <strong>{title}</strong>
        <small>{description}</small>
      </span>
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
        disabled={disabled}
      />
      <span className="switch" aria-hidden="true" />
    </label>
  );
}

function Metric({ label, value, unit, note, tone = "" }) {
  return (
    <div className={`metric ${tone}`}>
      <span>{label}</span>
      <strong>
        {value}
        {unit && <small>{unit}</small>}
      </strong>
      <small>{note}</small>
    </div>
  );
}

function LoadingState({ elapsed }) {
  return (
    <div className="loading-state">
      <span className="spinner" aria-hidden="true" />
      <h3>Running the vision pipeline</h3>
      <p>
        Detecting food, building masks, and estimating portions.{" "}
        {elapsed > 0 && <strong>{elapsedLabel(elapsed)} elapsed.</strong>}
      </p>
      <div className="loading-steps">
        <span>YOLOv8</span>
        <span>SAM2</span>
        <span>Nutrition</span>
      </div>
    </div>
  );
}

function EmptyState() {
  return (
    <div className="empty-state">
      <div className="empty-mark" aria-hidden="true">
        ◎
      </div>
      <h3>Your meal breakdown appears here</h3>
      <p>
        Start with a clear, top-down photo with the whole plate visible. The
        annotated image, portions, calories, and confidence will show up in
        this panel.
      </p>
      <ol>
        <li>Choose a photo or use the demo image.</li>
        <li>Adjust settings if you want more or fewer detections.</li>
        <li>Run the analysis and inspect every item.</li>
      </ol>
    </div>
  );
}

function ResultView({ payload, stale }) {
  const result = payload.result;
  const summary = result.totals;
  const items = result.items || [];
  const warnings = [...new Set(result.warnings || [])];
  const meta = result.meta || {};
  const timings = result.timings_seconds || {};
  const stem = fileStem(payload.source_image);
  const overall = Number(result.confidence) || 0;

  return (
    <div className="result-view">
      {stale && (
        <div className="stale-note">
          Settings changed since this result. Run the analysis again to refresh.
        </div>
      )}

      <div className="metric-grid">
        <Metric
          label="Calories"
          value={formatNumber(summary.calories)}
          unit="kcal"
          note="estimated per meal"
        />
        <Metric
          label="Portion"
          value={formatNumber(summary.grams)}
          unit="g"
          note="total edible weight"
        />
        <Metric
          label="Protein"
          value={formatNumber(summary.protein_g)}
          unit="g"
          note={`carbs ${formatNumber(summary.carbs_g)} g · fat ${formatNumber(summary.fat_g)} g`}
        />
        <Metric
          label="Confidence"
          value={formatNumber(overall * 100)}
          unit="%"
          note={confidenceLabel(overall)}
          tone={overall >= 0.45 ? "" : "is-low"}
        />
      </div>

      <div className="result-toolbar">
        <span>
          {items.length} food {items.length === 1 ? "item" : "items"} ·{" "}
          {payload.source_image}
        </span>
        <div className="download-row">
          <a
            className="button subtle"
            href={payload.annotated_image}
            download={`${stem}_annotated.jpg`}
          >
            Download image
          </a>
          <button
            className="button subtle"
            type="button"
            onClick={() => downloadJson(payload, payload.source_image)}
          >
            Download JSON
          </button>
        </div>
      </div>

      <div className="result-grid">
        <figure className="annotated">
          <img
            src={payload.annotated_image}
            alt="Meal photo with detected foods, masks, portions, and calories"
          />
          <figcaption>Annotated by FoodLens AI</figcaption>
        </figure>

        <div className="items-panel">
          {items.length === 0 ? (
            <div className="no-items">
              <strong>No mapped food detected.</strong>
              <p>
                Try a clearer photo, lower the confidence threshold, or use
                food-specific weights. Non-food detections are intentionally
                ignored.
              </p>
            </div>
          ) : (
            items.map((item, index) => (
              <FoodItemCard item={item} index={index + 1} key={`${item.label}-${index}`} />
            ))
          )}
        </div>
      </div>

      {warnings.length > 0 && (
        <div className="notes">
          <h3>Notes &amp; warnings</h3>
          <ul>
            {warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      <details className="details">
        <summary>Model details &amp; timings</summary>
        <div className="detail-grid">
          <Detail label="Detector" value={meta.detector || "yolov8"} />
          <Detail label="Detector weights" value={meta.detector_weights || "—"} />
          <Detail label="Segmentation" value={meta.segmentation || "—"} />
          <Detail
            label="Gemini"
            value={
              meta.gemini_used
                ? meta.gemini_model || "used"
                : "not used · serving prior"
            }
          />
          {Object.entries(timings).map(([key, value]) => (
            <Detail
              key={key}
              label={`${key.charAt(0).toUpperCase()}${key.slice(1)} time`}
              value={`${formatNumber(value, 1)} s`}
            />
          ))}
        </div>
      </details>

      <p className="disclaimer">{result.disclaimer}</p>
    </div>
  );
}

function Detail({ label, value }) {
  return (
    <div className="detail">
      <span>{label}</span>
      <strong title={String(value)}>{value}</strong>
    </div>
  );
}

function FoodItemCard({ item, index }) {
  const method = String(item.portion_method || "estimate")
    .replaceAll("_", " ")
    .replaceAll("+", " + ");
  return (
    <article className="food-card">
      <div className="food-top">
        <span className="food-index">{index}</span>
        <h3>{item.display_name}</h3>
        <strong className="food-kcal">
          {formatNumber(item.calories)} <small>kcal</small>
        </strong>
      </div>
      <div className="macro-row">
        <span>{formatNumber(item.grams)} g</span>
        <span>P {formatNumber(item.protein_g)} g</span>
        <span>C {formatNumber(item.carbs_g)} g</span>
        <span>F {formatNumber(item.fat_g)} g</span>
        <span>Fiber {formatNumber(item.fiber_g)} g</span>
      </div>
      <div className="chip-row">
        <span className="chip">{method}</span>
        <span className="chip">
          {formatNumber(Number(item.confidence) * 100)}% confidence
        </span>
        {item.detected_label && (
          <span className="chip chip-raw" title="Raw detector class">
            detected: {String(item.detected_label).replaceAll("_", " ")}
          </span>
        )}
        {item.label_source === "gemini" && (
          <span
            className="chip chip-verified"
            title="Gemini corrected the detector label using the image"
          >
            label: Gemini
          </span>
        )}
      </div>
      {item.notes && <p className="food-note">{item.notes}</p>}
    </article>
  );
}

export default App;
