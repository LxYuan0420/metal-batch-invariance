(() => {
  const controls = document.querySelector("#run-filters");
  const table = document.querySelector("#runs");
  const body = table.tBodies[0];
  const ranked = Array.from(body.rows);
  const fastest = [...ranked].sort((a, b) => a.dataset.seconds - b.dataset.seconds);
  const order = controls.querySelector("[name=order]");
  const filters = Array.from(controls.querySelectorAll("select:not([name=order])"));

  for (const select of filters) {
    const choices = new Set(ranked.map(row => row.dataset[select.name]));
    for (const value of [...choices].sort()) select.add(new Option(value, value));
  }

  function update() {
    const byTime = order.value === "time";
    const rows = (byTime ? fastest : ranked).filter(row =>
      filters.every(s => !s.value || row.dataset[s.name] === s.value)
    );
    body.replaceChildren(...rows);
    const headings = table.tHead.rows[0].cells;
    headings[byTime ? 1 : 2].removeAttribute("aria-sort");
    headings[byTime ? 2 : 1].setAttribute("aria-sort", byTime ? "ascending" : "descending");
    controls.querySelector("[role=status]").textContent = rows.length
      ? `${rows.length} of ${ranked.length} runs`
      : "No matching runs";
  }

  controls.addEventListener("change", update);
  update();
  controls.hidden = false;
})();
