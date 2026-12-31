-- Nsight Systems 2024.5 SQLite export for the 30-layer SmolLM2 decode test.
-- Mark calls by the embedding launch. Exclude the three five-token prompts.
-- Each single-token call has 30 blocks of 17 kernels, then RMSNorm and logits.
WITH trace AS (
    SELECT k.start, k.end, k.gridX, s.value AS name,
           sum(s.value = 'embedding') OVER (ORDER BY k.start) AS step
    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
), ordered AS (
    SELECT *, row_number() OVER (PARTITION BY step ORDER BY start) - 1 AS i,
           count(*) OVER (PARTITION BY step) AS launches,
           first_value(gridX) OVER (PARTITION BY step ORDER BY start) AS first_grid
    FROM trace
), decode AS (
    SELECT step, start, end,
           CASE
             WHEN i = 512 AND name = 'project' THEN 'logits'
             WHEN name = 'project' AND (i - 1) % 17 IN (1,2,3,9) THEN 'attention projections'
             WHEN name = 'project' THEN 'FFN projections'
             ELSE name
           END AS op
    FROM ordered WHERE first_grid = 5 AND launches = 513
), totals AS (
    SELECT step, max(end) - min(start) AS span_ns, sum(end - start) AS busy_ns
    FROM decode GROUP BY step
)
SELECT op, (SELECT count(*) FROM totals) AS steps,
       count(*) / (SELECT count(*) FROM totals) AS launches_per_step,
       round(sum(end - start) / (1000.0 * (SELECT count(*) FROM totals)), 2) AS us_per_step,
       round(100.0 * sum(end - start) / (SELECT sum(busy_ns) FROM totals), 2) AS active_pct,
       round(100.0 * sum(end - start) / (SELECT sum(span_ns) FROM totals), 2) AS span_pct
FROM decode GROUP BY op ORDER BY us_per_step DESC;
