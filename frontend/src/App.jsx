import { useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { classLabel, classColor, modelLabel, fmtPct, fmtTime, CLASS_META } from "./constants.js";

async function decodePeaks(file, buckets = 160) {
  const buf = await file.arrayBuffer();
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  try {
    const audioBuf = await ctx.decodeAudioData(buf);
    const data = audioBuf.getChannelData(0);
    const step = Math.max(1, Math.floor(data.length / buckets));
    const peaks = [];
    for (let i = 0; i < buckets; i++) {
      let m = 0;
      const end = Math.min((i + 1) * step, data.length);
      for (let j = i * step; j < end; j++) {
        const v = Math.abs(data[j]);
        if (v > m) m = v;
      }
      peaks.push(m);
    }
    const max = Math.max(...peaks, 1e-6);
    return { peaks: peaks.map((p) => p / max), duration: audioBuf.duration };
  } finally {
    if (ctx.close) ctx.close();
  }
}

function Waveform({ peaks, duration, windows }) {
  if (!peaks.length) return null;
  const n = peaks.length;
  return (
    <div className="waveform" aria-label="音频波形">
      {peaks.map((p, i) => {
        const t = duration ? ((i + 0.5) / n) * duration : 0;
        const w = (windows || []).find((w) => t >= w.start_sec && t <= w.end_sec);
        return (
          <span
            key={i}
            title={w ? `${w.start_sec.toFixed(1)}s–${w.end_sec.toFixed(1)}s · ${classLabel(w.prediction)}` : ""}
            style={{ height: `${Math.max(4, p * 100)}%`, background: w ? classColor(w.prediction) : "#cbd5e1" }}
          />
        );
      })}
    </div>
  );
}

function ProgressBars({ probabilities }) {
  const entries = Object.entries(probabilities || {}).sort((a, b) => b[1] - a[1]);
  return (
    <div className="bars">
      {entries.map(([name, value]) => (
        <div className="bar-row" key={name}>
          <span className="bar-label">{classLabel(name)}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${Math.max(2, value * 100)}%`, background: classColor(name) }} />
          </div>
          <span className="bar-value">{fmtPct(value)}</span>
        </div>
      ))}
    </div>
  );
}

function ResultPanel({ result, advice, adviceBusy, adviceError, onAdvice }) {
  if (!result) {
    return (
      <div className="empty">
        <div className="empty-icon">◉</div>
        <p>上传一段睡眠呼吸录音后，这里会显示分类结果、逐窗时间轴与各类别概率。</p>
      </div>
    );
  }
  const windows = result.windows || [];
  const total = windows.reduce((s, w) => s + (w.end_sec - w.start_sec), 0) || 1;
  return (
    <div className="result">
      <div className="verdict">
        <div>
          <span className="eyebrow">分类结果</span>
          <div className="verdict-label" style={{ color: classColor(result.prediction) }}>
            {classLabel(result.prediction)}
          </div>
          <div className="verdict-sub">
            {modelLabel(result.model.name)} · v{result.model.version} · {Number(result.duration_sec || 0).toFixed(1)}s ·{" "}
            {Math.round(result.latency_ms || 0)}ms
          </div>
        </div>
        <div className="score">
          <span>{fmtPct(result.confidence)}</span>
          <small>置信度</small>
        </div>
      </div>

      {result.low_confidence && (
        <div className="alert warn">{result.message || "置信度偏低，建议人工复核或上传更长、更清晰的录音。"}</div>
      )}

      <h3>类别概率</h3>
      <ProgressBars probabilities={result.probabilities} />

      <h3>
        逐窗时间轴
        {windows.length > 1 && <span className="hint"> 共 {windows.length} 窗 · 均值聚合</span>}
      </h3>
      {windows.length > 1 ? (
        <>
          <div className="timeline">
            {windows.map((w) => (
              <div
                key={w.index}
                className="timeline-seg"
                style={{ flexGrow: (w.end_sec - w.start_sec) / total, background: classColor(w.prediction) }}
                title={`${w.start_sec.toFixed(1)}s–${w.end_sec.toFixed(1)}s · ${classLabel(w.prediction)} ${fmtPct(w.confidence)}`}
              />
            ))}
          </div>
          <div className="chips">
            {windows.map((w) => (
              <span className="chip" key={w.index}>
                <i style={{ background: classColor(w.prediction) }} />
                {w.start_sec.toFixed(1)}–{w.end_sec.toFixed(1)}s {classLabel(w.prediction)} {fmtPct(w.confidence)}
              </span>
            ))}
          </div>
        </>
      ) : (
        <p className="hint">短音频按整段单窗分析。</p>
      )}

      <div className="advice-block">
        <div className="advice-head">
          <h3>健康调护建议</h3>
          {result.record_id && (
            <button className="ghost accent" onClick={() => onAdvice(result.record_id)} disabled={adviceBusy}>
              {adviceBusy ? "生成中…" : advice ? "重新生成" : "生成调护建议"}
            </button>
          )}
        </div>
        {adviceError && <div className="alert error">{adviceError}</div>}
        {advice && (
          <div className="advice-box">
            <p className="advice-text">{advice.advice}</p>
            <div className="advice-meta">
              <span className="src-tag">
                {advice.source === "llm" ? "大模型生成 · 已过护栏" : "规则模板（未配置大模型 key 或调用失败）"}
              </span>
              {advice.references && advice.references.length > 0 && (
                <span className="ref-list">
                  检索来源：
                  {advice.references.map((r) => (
                    <span className="ref-chip" key={r.id} title={`${r.source}（相关度 ${r.score}）`}>
                      [{r.id}] {r.title}
                    </span>
                  ))}
                </span>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [apiError, setApiError] = useState("");
  const [model, setModel] = useState("");
  const [file, setFile] = useState(null);
  const [audioUrl, setAudioUrl] = useState("");
  const [wave, setWave] = useState({ peaks: [], duration: 0 });
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [correcting, setCorrecting] = useState(null);
  const [advice, setAdvice] = useState(null);
  const [adviceBusy, setAdviceBusy] = useState(false);
  const [adviceError, setAdviceError] = useState("");
  const dragRef = useRef(false);

  const models = health?.models || [];
  const classes = health?.classes || Object.keys(CLASS_META);

  async function refresh() {
    const [h, m] = await Promise.all([api.history(12), api.metrics()]);
    setHistory(h.items);
    setMetrics(m);
  }

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const h = await api.health();
        if (!alive) return;
        setHealth(h);
        setModel(h.default_model);
        await refresh();
      } catch (e) {
        if (alive) setApiError(e.message);
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  function pickFile(f) {
    if (!f) return;
    setFile(f);
    setResult(null);
    setError("");
    setAdvice(null);
    setAdviceError("");
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setAudioUrl(URL.createObjectURL(f));
    decodePeaks(f)
      .then(setWave)
      .catch(() => setWave({ peaks: [], duration: 0 }));
  }

  async function analyze() {
    if (!file) return;
    setBusy(true);
    setError("");
    setAdvice(null);
    setAdviceError("");
    try {
      const res = await api.predict(file, { model });
      setResult(res);
      await refresh();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function generateAdvice(recordId) {
    setAdviceBusy(true);
    setAdviceError("");
    setAdvice(null);
    try {
      const res = await api.advice({ record_id: recordId });
      setAdvice(res);
    } catch (e) {
      setAdviceError(e.message);
    } finally {
      setAdviceBusy(false);
    }
  }

  function selectHistory(item) {
    setResult(item);
    setAdvice(null);
    setAdviceError("");
  }

  async function submitFeedback(recordId, correct, correctedLabel) {
    try {
      const updated = await api.feedback({
        record_id: recordId,
        correct,
        ...(correct ? {} : { corrected_label: correctedLabel }),
      });
      setCorrecting(null);
      setResult((prev) => (prev && prev.record_id === recordId ? { ...prev, feedback: updated.feedback } : prev));
      await refresh();
    } catch (e) {
      setError(e.message);
    }
  }

  const statusText = apiError ? "API 未连接" : health ? `API 在线 · ${health.queue === "redis" ? "Redis 队列" : "同步推理"}` : "连接中…";

  return (
    <div className="page">
      <header className="topbar">
        <div className="brand">
          <div className="logo" aria-hidden="true">🫁</div>
          <div>
            <h1>儿童睡眠呼吸音监测</h1>
            <p>咳嗽 / 打鼾 / 正常呼吸 三分类 · 滑窗推理 · 基线模型与 log-mel CNN 可切换</p>
          </div>
        </div>
        <div className={`status ${apiError ? "offline" : ""}`}>
          <span className="status-dot" />
          {statusText}
        </div>
      </header>

      {apiError && (
        <div className="alert error">
          无法连接后端：{apiError}。请先启动 <code>python app.py</code>（默认 http://127.0.0.1:5000）。
        </div>
      )}

      <section className="metrics">
        <div className="metric">
          <span>累计分析</span>
          <strong>{metrics ? metrics.total_predictions : "—"}</strong>
        </div>
        <div className="metric">
          <span>低置信度占比</span>
          <strong>{metrics ? fmtPct(metrics.low_confidence_rate) : "—"}</strong>
        </div>
        <div className="metric">
          <span>平均推理耗时</span>
          <strong>{metrics ? `${Math.round(metrics.avg_latency_ms)} ms` : "—"}</strong>
        </div>
        <div className="metric">
          <span>人工反馈准确率</span>
          <strong>{metrics && metrics.feedback.accuracy != null ? fmtPct(metrics.feedback.accuracy) : "—"}</strong>
        </div>
      </section>

      <main className="grid">
        <section className="card">
          <div className="card-head">
            <h2>1. 上传录音</h2>
            <span className="hint">wav / mp3 / flac / ogg / m4a / aac</span>
          </div>
          <label
            className={`dropzone ${file ? "has-file" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              dragRef.current = true;
            }}
            onDrop={(e) => {
              e.preventDefault();
              dragRef.current = false;
              pickFile(e.dataTransfer.files[0]);
            }}
          >
            <input
              type="file"
              accept=".wav,.mp3,.flac,.ogg,.m4a,.aac,audio/*"
              onChange={(e) => pickFile(e.target.files[0])}
              hidden
            />
            {file ? (
              <>
                <strong>{file.name}</strong>
                <span>{(file.size / 1024).toFixed(1)} KB · 点击或拖拽更换</span>
              </>
            ) : (
              <>
                <strong>点击选择或拖拽音频到这里</strong>
                <span>建议 5 秒以上清晰录音，最长 5 分钟</span>
              </>
            )}
          </label>
          {audioUrl && <audio controls src={audioUrl} />}
          <Waveform peaks={wave.peaks} duration={wave.duration} windows={result?.windows} />

          <div className="controls">
            <label className="select-label">
              推理模型
              <select value={model} onChange={(e) => setModel(e.target.value)} disabled={!models.length}>
                {models.map((m) => (
                  <option key={m.name} value={m.name}>
                    {modelLabel(m.name)} · v{m.version}
                  </option>
                ))}
              </select>
            </label>
            <button className="primary" onClick={analyze} disabled={!file || busy || !!apiError}>
              {busy ? "分析中…" : "开始分析"}
            </button>
          </div>
          {error && <div className="alert error">{error}</div>}
          <p className="tip">音频仅用于本次推理，上传后即分析即删除，不保存原始录音。</p>
        </section>

        <section className="card">
          <div className="card-head">
            <h2>2. 分析结果</h2>
            {result?.record_id && <span className="hint">记录 {result.record_id.slice(0, 8)}</span>}
          </div>
          <ResultPanel
            result={result}
            advice={advice}
            adviceBusy={adviceBusy}
            adviceError={adviceError}
            onAdvice={generateAdvice}
          />
        </section>
      </main>

      <section className="card history-card">
        <div className="card-head">
          <h2>分析历史</h2>
          <span className="hint">点击记录可回看结果；人工反馈用于评估与后续数据回流</span>
        </div>
        {history.length === 0 ? (
          <p className="hint">暂无记录。</p>
        ) : (
          <div className="history">
            {history.map((item) => (
              <div className="hist-row" key={item.record_id}>
                <button className="hist-main" onClick={() => selectHistory(item)}>
                  <span className="dot" style={{ background: classColor(item.prediction) }} />
                  <span className="hist-name">{item.filename || "未命名录音"}</span>
                  <span className="hist-tag" style={{ color: classColor(item.prediction) }}>
                    {classLabel(item.prediction)} {fmtPct(item.confidence)}
                  </span>
                  {item.low_confidence && <span className="badge">低置信度</span>}
                  <span className="hist-meta">
                    {modelLabel(item.model.name)} · {fmtTime(item.created_at)}
                  </span>
                </button>
                <div className="hist-actions">
                  {item.feedback?.correct === true && <span className="fb ok">已确认准确</span>}
                  {item.feedback?.correct === false && (
                    <span className="fb bad">
                      已纠正{item.feedback.corrected_label ? ` → ${classLabel(item.feedback.corrected_label)}` : ""}
                    </span>
                  )}
                  {item.feedback?.correct == null && correcting !== item.record_id && (
                    <>
                      <button className="ghost" onClick={() => submitFeedback(item.record_id, true)}>
                        准确
                      </button>
                      <button className="ghost" onClick={() => setCorrecting(item.record_id)}>
                        不准确
                      </button>
                    </>
                  )}
                  {correcting === item.record_id && (
                    <span className="correct-box">
                      <select
                        defaultValue=""
                        onChange={(e) => e.target.value && submitFeedback(item.record_id, false, e.target.value)}
                      >
                        <option value="" disabled>
                          选择正确类别
                        </option>
                        {classes.map((c) => (
                          <option key={c} value={c}>
                            {classLabel(c)}
                          </option>
                        ))}
                      </select>
                      <button className="ghost" onClick={() => setCorrecting(null)}>
                        取消
                      </button>
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      <footer className="footer">
        本系统仅用于技术演示与健康科普，输出结果不构成医疗诊断；如孩子长期咳嗽、打鼾或呼吸异常，请及时就医。
      </footer>
    </div>
  );
}
