// Theme toggle, persisted across visits.
(function () {
  var toggle = document.getElementById("theme-toggle");
  function label() {
    if (toggle) {
      toggle.textContent = document.documentElement.dataset.theme === "dark" ? "Light" : "Dark";
    }
  }
  if (toggle) {
    label();
    toggle.addEventListener("click", function () {
      var next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      localStorage.setItem("ragqa-theme", next);
      label();
    });
  }
})();
