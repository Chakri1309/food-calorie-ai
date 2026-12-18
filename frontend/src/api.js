async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const payload = await response.json();
      if (typeof payload.detail === "string") {
        message = payload.detail;
      } else if (payload.detail) {
        message = JSON.stringify(payload.detail);
      }
    } catch {
      // Keep the status-based message when the body is not JSON.
    }
    throw new Error(message);
  }
  return response.json();
}

export function getConfig() {
  return request("/api/config");
}

export function getSamples() {
  return request("/api/samples");
}

export function analyzeMeal({
  file,
  confidence,
  tta,
  useSam,
  useGemini,
  servingScale,
}) {
  const form = new FormData();
  form.append("image", file, file.name || "meal.jpg");
  form.append("confidence", String(confidence));
  form.append("tta", String(tta));
  form.append("use_sam", String(useSam));
  form.append("use_gemini", String(useGemini));
  form.append("serving_scale", String(servingScale));
  return request("/api/analyze", { method: "POST", body: form });
}

export async function sampleAsFile(sample) {
  const response = await fetch(sample.url);
  if (!response.ok) {
    throw new Error("Could not load the demo image.");
  }
  const blob = await response.blob();
  return new File([blob], sample.name, {
    type: blob.type || "image/jpeg",
  });
}
