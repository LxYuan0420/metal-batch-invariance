---
quadrant: reference
---

# Batch invariance leaderboard

How often does a prompt keep its solo answer in a batch of 32?
Each run uses the same 100 prompts from `data/prompts.jsonl`, slot zero
and 64 greedy tokens per answer. Runs with more matches come first.
For ties, the faster run comes first.

<style>
#run-filters:not([hidden]) { display: flex; flex-wrap: wrap; gap: .6rem; align-items: end; }
#run-filters label { display: grid; max-width: 100%; font-size: .7rem; font-weight: 600; }
#run-filters select {
  min-width: 0; max-width: 100%; padding: .35rem; font: inherit; font-weight: normal;
  border: 1px solid var(--md-default-fg-color--lighter); border-radius: .2rem;
}
#run-filters [role=status] { font-size: .7rem; }
#runs { font-variant-numeric: tabular-nums; }
#runs td:first-child { overflow-wrap: anywhere; }
@media (max-width: 38rem) {
  #run-filters:not([hidden]) { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
  #run-filters label:nth-child(2) { grid-column: 1 / -1; grid-row: 1; }
  #runs, #runs tbody { display: block; min-width: 0; width: 100%; }
  #runs thead { position: absolute; clip-path: inset(50%); width: 1px; overflow: hidden; }
  #runs tbody tr { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); }
  #runs td { min-width: 0; padding: .55rem; }
  #runs td:first-child { grid-column: 1 / -1; }
  #runs td[data-label]::before { content: attr(data-label); display: block; font-weight: 600; }
}
</style>

<div id="run-filters" hidden>
  <label>Engine <select name="engine"><option value="">All engines</option></select></label>
  <label>Model <select name="model"><option value="">All models</option></select></label>
  <label>Chip <select name="chip"><option value="">All chips</option></select></label>
  <label>Sort by <select name="order">
    <option value="matches">Most matches</option>
    <option value="time">Shortest time</option>
  </select></label>
  <span role="status"></span>
</div>

<!-- leaderboard -->

<script src="./filter.js"></script>

**Matches** counts complete token sequences equal to that run's own solo
answers. **Solo changes** counts solo answers that differ from stock.
A run can match all 100 of its own answers and still change the original
answers.

**Batch time** sums 100 generation calls, excluding engine startup.
The ratio compares that total with stock. A value of 1.3× means 30%
more time. Compare timings within the same model and hardware.

Stock comparisons show `n/a` unless one stock run matches the model,
quantization, chip, engine settings and recorded software environment.
Each JSON download contains only the match flag and batch time per prompt.

[Submit a run](../how-to/submit-a-run.md) · [Performance history](../dashboard/index.md)
