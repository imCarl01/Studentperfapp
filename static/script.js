// Sync each slider <-> number input pair
const pairs = [
  ["study_range", "weekly_self_study_hours"],
  ["attendance_range", "attendance_percentage"],
  ["participation_range", "class_participation"],
  ["score_range", "total_score"],
];

pairs.forEach(([rangeId, numberId]) => {
  const range = document.getElementById(rangeId);
  const number = document.getElementById(numberId);
  range.addEventListener("input", () => (number.value = range.value));
  number.addEventListener("input", () => {
    if (number.value !== "") range.value = number.value;
  });
});

const RING_CIRCUMFERENCE = 2 * Math.PI * 88; // r=88

function gradeClass(grade) {
  if (grade === "A" || grade === "B") return "grade-good";
  if (grade === "C") return "grade-mid";
  return "grade-risk";
}

function ringColor(grade) {
  if (grade === "A" || grade === "B") return "#2F6F4E";
  if (grade === "C") return "#C08A2E";
  return "#B54B3A";
}

const form = document.getElementById("predict-form");
const errorEl = document.getElementById("form-error");
const resultEmpty = document.getElementById("result-empty");
const resultFilled = document.getElementById("result-filled");
const gradeSeal = document.getElementById("grade-seal");
const gradeLetter = document.getElementById("grade-letter");
const confidenceValue = document.getElementById("confidence-value");
const meaningText = document.getElementById("meaning-text");
const ringProgress = document.getElementById("ring-progress");
const breakdownBars = document.getElementById("breakdown-bars");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorEl.textContent = "";

  const payload = {};
  pairs.forEach(([, numberId]) => {
    payload[numberId] = document.getElementById(numberId).value;
  });

  const btn = form.querySelector(".predict-btn");
  btn.disabled = true;
  btn.querySelector("span").textContent = "Predicting…";

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!data.success) {
      errorEl.textContent = data.errors.join(" ");
      return;
    }

    // Reveal result panel
    resultEmpty.hidden = true;
    resultFilled.hidden = false;

    // Seal
    gradeSeal.className = "seal " + gradeClass(data.predicted_grade);
    gradeLetter.textContent = data.predicted_grade;

    // Ring
    ringProgress.style.stroke = ringColor(data.predicted_grade);
    const offset = RING_CIRCUMFERENCE * (1 - data.confidence / 100);
    // reset then animate
    ringProgress.style.transition = "none";
    ringProgress.style.strokeDashoffset = RING_CIRCUMFERENCE;
    void ringProgress.offsetWidth; // force reflow
    ringProgress.style.transition = "";
    requestAnimationFrame(() => {
      ringProgress.style.strokeDashoffset = offset;
    });

    confidenceValue.textContent = data.confidence;
    meaningText.textContent = data.meaning;

    // Breakdown bars
    breakdownBars.innerHTML = "";
    Object.entries(data.grade_probabilities).forEach(([grade, pct]) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <span>${grade}</span>
        <span class="bar-track"><span class="bar-fill" style="width:${pct}%"></span></span>
        <span class="bar-value">${pct}%</span>
      `;
      breakdownBars.appendChild(row);
    });
  } catch (err) {
    errorEl.textContent = "Something went wrong reaching the prediction server. Please try again.";
  } finally {
    btn.disabled = false;
    btn.querySelector("span").textContent = "Predict grade";
  }
});
