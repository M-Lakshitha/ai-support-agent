import { useState, useRef, useEffect } from "react";

const API_URL = "http://localhost:8000";

// ── Helpers ───────────────────────────────────────────────────────────────────

function generateUserId() {
  return "user_" + Math.random().toString(36).slice(2, 10);
}

const INTENT_COLORS = {
  ORDER_TRACKING:  "#3B82F6",
  CANCEL_ORDER:    "#EF4444",
  RETURN_REQUEST:  "#F59E0B",
  REFUND_INQUIRY:  "#8B5CF6",
  PAYMENT_ISSUE:   "#EC4899",
  POLICY_INQUIRY:  "#10B981",
  PRODUCT_INQUIRY: "#06B6D4",
  ACCOUNT_ISSUE:   "#6366F1",
  OUT_OF_SCOPE:    "#9CA3AF",
};

const ROUTE_LABELS = {
  TOOL_EXECUTION: "⚙️ Tool",
  RAG:            "📚 RAG",
  CLARIFY:        "❓ Clarify",
  ESCALATE:       "🔺 Escalate",
  BLOCKED:        "🚫 Blocked",
};

// ── Message bubble ────────────────────────────────────────────────────────────

function Message({ msg }) {
  const isUser = msg.role === "user";
  return (
    <div style={{
      display: "flex",
      justifyContent: isUser ? "flex-end" : "flex-start",
      marginBottom: 12,
      gap: 8,
      alignItems: "flex-end",
    }}>
      {!isUser && (
        <div style={{
          width: 32, height: 32, borderRadius: "50%",
          background: "linear-gradient(135deg, #1F4E79, #2E75B6)",
          display: "flex", alignItems: "center", justifyContent: "center",
          fontSize: 14, flexShrink: 0,
        }}>🤖</div>
      )}

      <div style={{ maxWidth: "70%" }}>
        <div style={{
          background:   isUser ? "linear-gradient(135deg, #1F4E79, #2E75B6)" : "#F1F5F9",
          color:        isUser ? "#fff" : "#1E293B",
          padding:      "12px 16px",
          borderRadius: isUser ? "18px 18px 4px 18px" : "18px 18px 18px 4px",
          fontSize:     14,
          lineHeight:   1.5,
          boxShadow:    "0 1px 3px rgba(0,0,0,0.1)",
          whiteSpace:   "pre-wrap",
        }}>
          {msg.text}
        </div>

        {/* Meta tags — only on assistant messages with intent info */}
        {!isUser && msg.intent && (
          <div style={{ display: "flex", gap: 6, marginTop: 4, flexWrap: "wrap" }}>
            <Tag color={INTENT_COLORS[msg.intent] || "#9CA3AF"} label={msg.intent} />
            {msg.route && <Tag color="#64748B" label={ROUTE_LABELS[msg.route] || msg.route} />}
            {msg.confidence && (
              <Tag color="#64748B" label={`${Math.round(msg.confidence * 100)}%`} />
            )}
            {msg.ticketId && <Tag color="#EF4444" label={`🎫 ${msg.ticketId}`} />}
            {msg.resolved && <Tag color="#10B981" label="✓ Resolved" />}
          </div>
        )}

        <div style={{ fontSize: 11, color: "#94A3B8", marginTop: 3, textAlign: isUser ? "right" : "left" }}>
          {msg.time}
        </div>
      </div>

      {isUser && (
        <div style={{
          width: 32, height: 32, borderRadius: "50%",
          background: "#E2E8F0",
          display: "flex", alignItems: "center", justifyContent: "center",
          fontSize: 14, flexShrink: 0,
        }}>👤</div>
      )}
    </div>
  );
}

function Tag({ color, label }) {
  return (
    <span style={{
      background: color + "20",
      color,
      border: `1px solid ${color}40`,
      borderRadius: 12,
      padding: "2px 8px",
      fontSize: 11,
      fontWeight: 600,
    }}>{label}</span>
  );
}

// ── Typing indicator ──────────────────────────────────────────────────────────

function TypingIndicator() {
  return (
    <div style={{ display: "flex", alignItems: "flex-end", gap: 8, marginBottom: 12 }}>
      <div style={{
        width: 32, height: 32, borderRadius: "50%",
        background: "linear-gradient(135deg, #1F4E79, #2E75B6)",
        display: "flex", alignItems: "center", justifyContent: "center",
        fontSize: 14,
      }}>🤖</div>
      <div style={{
        background: "#F1F5F9", padding: "12px 16px",
        borderRadius: "18px 18px 18px 4px",
        display: "flex", gap: 4, alignItems: "center",
      }}>
        {[0, 1, 2].map(i => (
          <span key={i} style={{
            width: 6, height: 6, borderRadius: "50%",
            background: "#94A3B8",
            animation: `bounce 1.2s ${i * 0.2}s infinite`,
          }} />
        ))}
      </div>
    </div>
  );
}

// ── Confirmation prompt ───────────────────────────────────────────────────────

function ConfirmationBar({ prompt, onYes, onNo }) {
  return (
    <div style={{
      background: "#FEF3C7",
      border: "1px solid #F59E0B",
      borderRadius: 8,
      padding: "12px 16px",
      marginBottom: 8,
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      gap: 12,
    }}>
      <span style={{ fontSize: 13, color: "#92400E", flex: 1 }}>{prompt}</span>
      <div style={{ display: "flex", gap: 8, flexShrink: 0 }}>
        <button onClick={onYes} style={{
          background: "#10B981", color: "#fff", border: "none",
          borderRadius: 6, padding: "6px 16px", cursor: "pointer",
          fontWeight: 600, fontSize: 13,
        }}>Yes, proceed</button>
        <button onClick={onNo} style={{
          background: "#EF4444", color: "#fff", border: "none",
          borderRadius: 6, padding: "6px 16px", cursor: "pointer",
          fontWeight: 600, fontSize: 13,
        }}>No, cancel</button>
      </div>
    </div>
  );
}

// ── Metrics panel ─────────────────────────────────────────────────────────────

function MetricsPanel({ metrics }) {
  if (!metrics) return null;

  const items = [
    { label: "Completion Rate", value: metrics.task_completion_rate != null ? `${(metrics.task_completion_rate * 100).toFixed(0)}%` : "—" },
    { label: "Escalation Rate", value: metrics.escalation_rate != null ? `${(metrics.escalation_rate * 100).toFixed(0)}%` : "—" },
    { label: "RAG Hit Rate",    value: metrics.rag_hit_rate != null ? `${(metrics.rag_hit_rate * 100).toFixed(0)}%` : "—" },
    { label: "Avg Latency",     value: metrics.avg_latency_ms != null ? `${metrics.avg_latency_ms.toFixed(0)}ms` : "—" },
    { label: "P95 Latency",     value: metrics.p95_latency_ms != null ? `${metrics.p95_latency_ms.toFixed(0)}ms` : "—" },
    { label: "LLM Calls/Turn",  value: metrics.avg_llm_calls_per_turn != null ? metrics.avg_llm_calls_per_turn.toFixed(1) : "—" },
  ];

  return (
    <div style={{
      background: "#F8FAFC",
      borderLeft: "1px solid #E2E8F0",
      padding: 16,
      width: 220,
      flexShrink: 0,
      overflowY: "auto",
    }}>
      <div style={{ fontWeight: 700, fontSize: 13, color: "#1E293B", marginBottom: 12 }}>
        📊 Live Metrics
      </div>
      <div style={{ fontSize: 11, color: "#64748B", marginBottom: 12 }}>
        {metrics.total_conversations || 0} conversations logged
      </div>
      {items.map(({ label, value }) => (
        <div key={label} style={{
          marginBottom: 10,
          background: "#fff",
          borderRadius: 8,
          padding: "8px 12px",
          border: "1px solid #E2E8F0",
        }}>
          <div style={{ fontSize: 10, color: "#94A3B8", marginBottom: 2 }}>{label}</div>
          <div style={{ fontSize: 16, fontWeight: 700, color: "#1F4E79" }}>{value}</div>
        </div>
      ))}
    </div>
  );
}

// ── Suggested queries ─────────────────────────────────────────────────────────

const SUGGESTIONS = [
  "Where is my order 48291?",
  "Cancel order 93821",
  "What is your return policy?",
  "I want a refund for order 55123",
  "How long does shipping take?",
];

// ── Main App ──────────────────────────────────────────────────────────────────

export default function App() {
  const [messages, setMessages]   = useState([
    {
      id: 0, role: "assistant",
      text: "Hi! I'm your support agent. I can help with order tracking, cancellations, returns, refunds, and policy questions.\n\nHow can I help you today?",
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    }
  ]);
  const [input, setInput]         = useState("");
  const [loading, setLoading]     = useState(false);
  const [sessionId, setSessionId] = useState(null);
  const [userId]                  = useState(generateUserId);
  const [pendingConfirm, setPendingConfirm] = useState(null);
  const [pendingStepIdx, setPendingStepIdx] = useState(-1);
  const [metrics, setMetrics]     = useState(null);
  const [showMetrics, setShowMetrics] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  // Poll metrics every 10s when panel is open
  useEffect(() => {
    if (!showMetrics) return;
    fetchMetrics();
    const interval = setInterval(fetchMetrics, 10000);
    return () => clearInterval(interval);
  }, [showMetrics]);

  async function fetchMetrics() {
    try {
      const res = await fetch(`${API_URL}/dashboard`);
      const data = await res.json();
      setMetrics(data);
    } catch (e) {
      console.error("Metrics fetch failed:", e);
    }
  }

  function addMessage(msg) {
    setMessages(prev => [...prev, { id: Date.now() + Math.random(), ...msg }]);
  }

  async function sendMessage(text, confirmed = false, stepIdx = -1) {
    if (!text.trim() || loading) return;

    const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    if (!confirmed) {
      addMessage({ role: "user", text: text.trim(), time });
    }
    setInput("");
    setLoading(true);
    setPendingConfirm(null);

    try {
      const res = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message:            confirmed ? "__confirm__" : text.trim(),
          session_id:         sessionId,
          user_id:            userId,
          confirmed,
          pending_step_index: stepIdx,
        }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Request failed");
      }

      const data = await res.json();
      if (!sessionId) setSessionId(data.session_id);

      addMessage({
        role:       "assistant",
        text:       data.response,
        intent:     data.intent,
        route:      data.route,
        confidence: null,
        ticketId:   data.ticket_id,
        resolved:   data.resolved,
        time,
      });

      // Confirmation pending — show confirmation bar
      if (data.needs_confirmation) {
        setPendingConfirm(data.confirmation_prompt);
        setPendingStepIdx(data.pending_step_index);
      }

    } catch (err) {
      addMessage({
        role: "assistant",
        text: "Sorry, I'm having trouble connecting right now. Please try again in a moment.",
        time,
      });
    } finally {
      setLoading(false);
    }
  }

  function handleConfirm() {
    addMessage({
      role: "user",
      text: "Yes, please proceed.",
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    });
    sendMessage("yes", true, pendingStepIdx);
  }

  function handleDecline() {
    setPendingConfirm(null);
    addMessage({
      role: "assistant",
      text: "No problem — I've cancelled that action. Is there anything else I can help you with?",
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    });
  }

  return (
    <div style={{
      fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
      height: "100vh",
      display: "flex",
      flexDirection: "column",
      background: "#F8FAFC",
    }}>
      {/* Header */}
      <div style={{
        background: "linear-gradient(135deg, #1F4E79, #2E75B6)",
        color: "#fff",
        padding: "16px 24px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        boxShadow: "0 2px 8px rgba(0,0,0,0.15)",
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{
            width: 40, height: 40, borderRadius: "50%",
            background: "rgba(255,255,255,0.2)",
            display: "flex", alignItems: "center", justifyContent: "center",
            fontSize: 20,
          }}>🤖</div>
          <div>
            <div style={{ fontWeight: 700, fontSize: 16 }}>AI Support Agent</div>
            <div style={{ fontSize: 12, opacity: 0.8 }}>● Online — typically replies instantly</div>
          </div>
        </div>
        <button
          onClick={() => setShowMetrics(v => !v)}
          style={{
            background: "rgba(255,255,255,0.15)",
            color: "#fff", border: "1px solid rgba(255,255,255,0.3)",
            borderRadius: 8, padding: "6px 14px",
            cursor: "pointer", fontSize: 13, fontWeight: 600,
          }}
        >
          {showMetrics ? "Hide" : "📊"} Metrics
        </button>
      </div>

      {/* Body */}
      <div style={{ flex: 1, display: "flex", overflow: "hidden" }}>

        {/* Chat area */}
        <div style={{ flex: 1, display: "flex", flexDirection: "column", overflow: "hidden" }}>

          {/* Messages */}
          <div style={{ flex: 1, overflowY: "auto", padding: "16px 20px" }}>
            {messages.map(msg => <Message key={msg.id} msg={msg} />)}
            {loading && <TypingIndicator />}
            <div ref={bottomRef} />
          </div>

          {/* Confirmation bar */}
          {pendingConfirm && (
            <div style={{ padding: "0 20px" }}>
              <ConfirmationBar
                prompt={pendingConfirm}
                onYes={handleConfirm}
                onNo={handleDecline}
              />
            </div>
          )}

          {/* Suggestions (only at start) */}
          {messages.length <= 1 && (
            <div style={{ padding: "0 20px 8px", display: "flex", gap: 8, flexWrap: "wrap" }}>
              {SUGGESTIONS.map(s => (
                <button key={s} onClick={() => sendMessage(s)} style={{
                  background: "#EFF6FF", color: "#1D4ED8",
                  border: "1px solid #BFDBFE", borderRadius: 20,
                  padding: "6px 14px", cursor: "pointer",
                  fontSize: 12, fontWeight: 500,
                }}>{s}</button>
              ))}
            </div>
          )}

          {/* Input bar */}
          <div style={{
            padding: "12px 20px",
            borderTop: "1px solid #E2E8F0",
            background: "#fff",
            display: "flex",
            gap: 10,
          }}>
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={e => e.key === "Enter" && !e.shiftKey && sendMessage(input)}
              placeholder="Type your message..."
              disabled={loading}
              style={{
                flex: 1,
                border: "1px solid #CBD5E1",
                borderRadius: 24,
                padding: "10px 16px",
                fontSize: 14,
                outline: "none",
                background: loading ? "#F8FAFC" : "#fff",
              }}
            />
            <button
              onClick={() => sendMessage(input)}
              disabled={loading || !input.trim()}
              style={{
                background: loading || !input.trim()
                  ? "#94A3B8"
                  : "linear-gradient(135deg, #1F4E79, #2E75B6)",
                color: "#fff", border: "none",
                borderRadius: "50%", width: 44, height: 44,
                cursor: loading || !input.trim() ? "not-allowed" : "pointer",
                fontSize: 18, display: "flex",
                alignItems: "center", justifyContent: "center",
              }}
            >→</button>
          </div>
        </div>

        {/* Metrics panel */}
        {showMetrics && <MetricsPanel metrics={metrics} />}
      </div>

      <style>{`
        @keyframes bounce {
          0%, 80%, 100% { transform: translateY(0); }
          40% { transform: translateY(-6px); }
        }
        * { box-sizing: border-box; }
        body { margin: 0; }
      `}</style>
    </div>
  );
}
