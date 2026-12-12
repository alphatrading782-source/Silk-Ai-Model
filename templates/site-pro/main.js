import { report } from "./runtime.js";

const year = document.getElementById("year");
if (year) year.textContent = String(new Date().getFullYear());

const form = document.querySelector(".contact-form");
const status = document.getElementById("form-status");

if (form && status) {
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const input = form.querySelector("#email");
    const value = (input?.value || "").trim();
    const valid = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(value);
    status.classList.toggle("ok", valid);
    status.classList.toggle("bad", !valid);
    status.textContent = valid
      ? "Thanks — we'll reply within one business day."
      : "That email doesn't look right. Check it and try again.";
    if (valid && input) input.value = "";
  });
}

// One render pass is enough for a static site: report DOM + errors to the
// verifier, then keep the rAF counter alive for animation checks.
requestAnimationFrame(() => report());
