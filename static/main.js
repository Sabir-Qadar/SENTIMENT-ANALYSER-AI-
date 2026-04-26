document.addEventListener("DOMContentLoaded", () => {

  console.log("✦ Sentient loaded");

  const form         = document.getElementById("reviewForm");
  const textarea     = document.getElementById("review");
  const resultBox    = document.getElementById("resultBox");
  const verdictBadge = document.getElementById("verdictBadge");
  const verdictLabel = document.getElementById("verdictLabel");
  const scoreNumber  = document.getElementById("scoreNumber");
  const probPosEl    = document.getElementById("probPos");
  const probNegEl    = document.getElementById("probNeg");
  const probBarPos   = document.getElementById("probBarPos");
  const probBarNeg   = document.getElementById("probBarNeg");
  const gaugeFill    = document.getElementById("gaugeFill");
  const gaugeThumb   = document.getElementById("gaugeThumb");
  const cleanedText  = document.getElementById("cleanedText");
  const charCount    = document.getElementById("charCount");
  const analyzeBtn   = document.getElementById("analyzeBtn");
  const chartCenterPct = document.getElementById("chartCenterPct");

  let chartInstance = null;

  // ── Character count
  textarea.addEventListener("input", () => {
    const len = textarea.value.length;
    charCount.textContent = len === 1 ? "1 character" : `${len} characters`;
  });

  // ── Enter to submit (shift+enter = newline)
  textarea.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      form.dispatchEvent(new Event("submit"));
    }
  });

  // ── Form submit
  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const text = textarea.value.trim();
    if (!text) {
      shakeTextarea();
      return;
    }

    setLoading(true);
    resultBox.classList.remove("show");

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ review: text })
      });

      const data = await response.json();
      setLoading(false);

      if (data.error) {
        showToast(data.error);
        return;
      }

      // Small delay so section hides before re-showing
      setTimeout(() => updateUI(data), 80);

    } catch (err) {
      setLoading(false);
      showToast("Server error. Make sure Flask is running.");
    }
  });

  // ── Update UI with result
  function updateUI(data) {
    const isPositive = data.prediction === 1;
    const confidence = (data.confidence * 100).toFixed(1);
    const pPos = (data.prob_pos * 100).toFixed(1);
    const pNeg = (data.prob_neg * 100).toFixed(1);

    // Verdict badge
    verdictBadge.className = "verdict-badge " + (isPositive ? "positive" : "negative");
    verdictLabel.textContent = isPositive ? "Positive" : "Negative";

    // Score number (animated count-up)
    animateNumber(scoreNumber, parseFloat(confidence), 1, "%");

    // Gauge
    const gaugePos = isPositive ? data.prob_pos * 100 : (100 - data.prob_pos * 100);
    const fillPct = isPositive ? data.prob_pos * 100 : data.prob_neg * 100;
    // Position gauge thumb at prob_pos position (0 = left/neg, 100 = right/pos)
    const thumbPos = data.prob_pos * 100;
    gaugeFill.style.width = thumbPos + "%";
    gaugeFill.style.background = isPositive
      ? "linear-gradient(90deg, rgba(95,206,138,0.3), #5fce8a)"
      : "linear-gradient(90deg, #e05c5c, rgba(224,92,92,0.3))";
    gaugeThumb.style.left = thumbPos + "%";

    // Prob cards
    setTimeout(() => {
      probPosEl.textContent = pPos + "%";
      probNegEl.textContent = pNeg + "%";
      probBarPos.style.width = pPos + "%";
      probBarNeg.style.width = pNeg + "%";
    }, 200);

    // Chart center
    chartCenterPct.textContent = (isPositive ? pPos : pNeg) + "%";

    // Chart
    renderChart(data);

    // Cleaned text
    if (data.cleaned_text) {
      const tokens = data.cleaned_text.split(" ");
      cleanedText.textContent = tokens.join(" · ");
    }

    // Show
    resultBox.classList.add("show");
  }

  // ── Render doughnut chart
  function renderChart(data) {
    const ctx = document.getElementById("chart").getContext("2d");
    if (chartInstance) chartInstance.destroy();

    chartInstance = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: ["Positive", "Negative"],
        datasets: [{
          data: [data.prob_pos, data.prob_neg],
          backgroundColor: [
            "rgba(95,206,138,0.85)",
            "rgba(224,92,92,0.85)"
          ],
          borderColor: ["#0b0c0f", "#0b0c0f"],
          borderWidth: 3,
          hoverOffset: 6
        }]
      },
      options: {
        cutout: "70%",
        animation: { duration: 900, easing: "easeInOutQuart" },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "#181c23",
            borderColor: "rgba(255,255,255,0.08)",
            borderWidth: 1,
            titleColor: "#f0ece4",
            bodyColor: "#8d8c8a",
            titleFont: { family: "'DM Mono', monospace", size: 11 },
            bodyFont: { family: "'DM Mono', monospace", size: 11 },
            padding: 12,
            callbacks: {
              label: (ctx) => ` ${ctx.label}: ${(ctx.parsed * 100).toFixed(1)}%`
            }
          }
        }
      }
    });
  }

  // ── Animate a number counting up
  function animateNumber(el, target, decimals, suffix = "") {
    const start = 0;
    const duration = 900;
    const startTime = performance.now();
    const step = (now) => {
      const elapsed = now - startTime;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 4);
      el.textContent = (start + (target - start) * eased).toFixed(decimals) + suffix;
      if (progress < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  // ── Loading state
  function setLoading(state) {
    analyzeBtn.classList.toggle("loading", state);
    analyzeBtn.disabled = state;
  }

  // ── Shake textarea on empty submit
  function shakeTextarea() {
    const wrap = document.getElementById("textareaWrap");
    wrap.style.animation = "none";
    wrap.offsetHeight; // reflow
    wrap.style.animation = "shake 0.4s ease";
    setTimeout(() => { wrap.style.animation = ""; }, 400);
  }

  // ── Toast notification
  function showToast(message) {
    const existing = document.querySelector(".toast");
    if (existing) existing.remove();

    const toast = document.createElement("div");
    toast.className = "toast";
    toast.textContent = message;

    const style = `
      position: fixed; bottom: 28px; left: 50%; transform: translateX(-50%) translateY(8px);
      background: #181c23; color: #f0ece4; border: 1px solid rgba(255,255,255,0.1);
      padding: 12px 22px; border-radius: 8px;
      font-family: 'DM Sans', sans-serif; font-size: 13px;
      box-shadow: 0 8px 32px rgba(0,0,0,0.5);
      opacity: 0; transition: all 0.3s; z-index: 9999; white-space: nowrap;
    `;
    toast.style.cssText = style;
    document.body.appendChild(toast);

    requestAnimationFrame(() => {
      toast.style.opacity = "1";
      toast.style.transform = "translateX(-50%) translateY(0)";
    });

    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(-50%) translateY(8px)";
      setTimeout(() => toast.remove(), 300);
    }, 3500);
  }

});

// Shake keyframe injected via JS
const shakeStyle = document.createElement("style");
shakeStyle.textContent = `
  @keyframes shake {
    0%,100% { transform: translateX(0); }
    20%      { transform: translateX(-6px); }
    40%      { transform: translateX(6px); }
    60%      { transform: translateX(-4px); }
    80%      { transform: translateX(4px); }
  }
`;
document.head.appendChild(shakeStyle);
