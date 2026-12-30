async function parse(resp) {
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const err = data && data.error;
    throw new Error((err && err.message) || `请求失败（HTTP ${resp.status}）`);
  }
  return data;
}

export const api = {
  health: () => fetch("/health").then(parse),
  models: () => fetch("/models").then(parse),
  predict: (file, { model } = {}) => {
    const fd = new FormData();
    fd.append("file", file);
    if (model) fd.append("model", model);
    return fetch("/predict", { method: "POST", body: fd }).then(parse);
  },
  history: (limit = 12) => fetch(`/history?limit=${limit}`).then(parse),
  feedback: (payload) =>
    fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then(parse),
  metrics: () => fetch("/metrics").then(parse),
  advice: (payload) =>
    fetch("/advice", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then(parse),
};
