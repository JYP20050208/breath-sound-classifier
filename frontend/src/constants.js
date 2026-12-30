export const CLASS_META = {
  breath_normal: { label: "正常呼吸", color: "#0f9d8a" },
  cough: { label: "咳嗽", color: "#d97706" },
  snore: { label: "打鼾", color: "#6d5bd0" },
};

export const MODEL_LABELS = {
  rf: "随机森林（基线）",
  svm: "SVM（基线）",
  cnn: "小 CNN（log-mel）",
};

export function classLabel(name) {
  return (CLASS_META[name] && CLASS_META[name].label) || name;
}

export function classColor(name) {
  return (CLASS_META[name] && CLASS_META[name].color) || "#94a3b8";
}

export function modelLabel(name) {
  return MODEL_LABELS[name] || name;
}

export function fmtPct(v) {
  return `${Math.round((v || 0) * 100)}%`;
}

export function fmtTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("zh-CN", { hour12: false, month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}
