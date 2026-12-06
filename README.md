# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
"Vibration Trend Classification and Onset Estimation"
(`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`).

`main.py` (Python 3.13, standard library only) reads one UTF-8 JSON line
`{"timestamps": [...], "values": [...]}` from each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR`.

## Labels

- `sustained_rise` — the baseline keeps rising to the end of the series
  (linear, accelerating, two-stage, or slowing).
- `step_stable` — a persistent shift to a higher plateau (abrupt, across
  an inactive period, or over a finite ramp; a brief overshoot is fine).
- `spike_recovery` — a genuine multi-reading, multi-day elevation that
  then recovers fully or mostly.
- `no_change` — essentially unchanged, including negligible drift;
  temporary effects alone do not count.
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, or a clear upward departure only at the very end with
  2–5 elevated readings and under 7 days of follow-up.

For a change, `onset_time` is the estimated start of the change,
inside the input time range; otherwise it is `null`.

## Method (all in log10 amplitude space)

1. **Inactive floor.** Low floor readings (logged during inactive
   periods) are separated from active readings by the largest gaps in
   the sorted log values, with tightness checks and up to three
   peeling passes. A pure time prefix of low readings is accepted
   only when the separation is very clean.
2. **Rules A/B.** Fewer than 15 active readings, or an active span
   under 14 days, gives `insufficient_data` outright.
3. **Deglitching.** A reading far from both neighbours while the
   neighbours agree is a glitch: it stays active for counting but is
   excluded from level estimation.
4. **Binned changepoint scan.** Cleaned readings are grouped into
   time bins (2.5–7 days wide). A prefix-sum scan fits step, rise,
   and spike models to the bin medians, with gates on the shift
   size (≥ 0.07 dex) and significance (z ≥ 6 against the noise
   level).
5. **Onset refinement.** The onset is the midpoint between the two
   readings bracketing the first sustained crossing of the mid-level
   (step/spike) or the departure threshold (rise). For a rise, a
   continuity-constrained fit (flat baseline meeting a rising line,
   in log or in value space, whichever fits the risen bins better)
   locates the knee, shifted by half a bin width; a departure
   crossing shortly before the knee (a first ramp of a two-stage
   rise) wins instead.
6. **Confirmation.** A change needs ≥ 6 active readings spanning
   ≥ 10 days before the onset and ≥ 7 spanning ≥ 14 days after it.
   Rule C handles a tail-only departure (too few elevated readings
   or too little follow-up) as `insufficient_data`; a decaying
   restart transient or a return to an earlier high regime is
   `no_change`.

The program is deterministic (no randomness, no wall-clock use, no
network) and runs in ~50 ms on a typical case and ~0.4 s on a
30,000-reading case, well inside the 1.2 s cap.

## License

MIT — see `LICENSE`.
