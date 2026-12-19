-- Q2. Which models dominate the luxury used market (models with >= 20 listings)?
SELECT brand, model, COUNT(*) AS listings,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct,
       ROUND(MEDIAN(selling_price) / 1e5, 2) AS median_price_lakh
FROM luxury
GROUP BY brand, model
HAVING COUNT(*) >= 20
ORDER BY listings DESC;
