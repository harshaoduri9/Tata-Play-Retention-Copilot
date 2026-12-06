-- Compatibility copy; canonical query file is part_a/queries.sql.
-- Q1: successful recharge revenue by plan
SELECT p.plan_name, ROUND(SUM(r.amount_inr), 0) AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
       COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges r INNER JOIN subscribers s USING (subscriber_id)
INNER JOIN plans p USING (plan_id)
WHERE r.status='success'
GROUP BY p.plan_name ORDER BY revenue_inr DESC;

-- Q2: subscribers with no successful recharge
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s LEFT JOIN recharges r
  ON s.subscriber_id=r.subscriber_id AND r.status='success'
WHERE r.recharge_id IS NULL;

-- Q3: ranks per city (ROW_NUMBER tie-break is deterministic)
WITH totals AS (
 SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total_inr
 FROM subscribers s JOIN recharges r USING(subscriber_id)
 WHERE r.status='success' GROUP BY s.subscriber_id, s.city
)
SELECT subscriber_id, city, total_inr,
 RANK() OVER(PARTITION BY city ORDER BY total_inr DESC) AS rank_n,
 DENSE_RANK() OVER(PARTITION BY city ORDER BY total_inr DESC) AS dense_rank_n,
 ROW_NUMBER() OVER(PARTITION BY city ORDER BY total_inr DESC, subscriber_id) AS row_number_n
FROM totals ORDER BY city, row_number_n;

-- Q4: running successful recharge total for TP00010
SELECT recharge_id, recharge_date, amount_inr,
 SUM(amount_inr) OVER(ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges WHERE subscriber_id='TP00010' AND status='success'
ORDER BY recharge_date, recharge_id;

