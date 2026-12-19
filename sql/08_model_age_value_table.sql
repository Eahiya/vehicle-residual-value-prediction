-- Q8. Price ladder for popular models: median asking price for young (<=4 yrs) vs older (>=8 yrs) listings.
WITH m AS (SELECT brand, model FROM luxury GROUP BY 1, 2 HAVING COUNT(*) >= 20)
SELECT l.brand, l.model,
       COUNT(*) FILTER (WHERE vehicle_age <= 4) AS young_n,
       ROUND(MEDIAN(selling_price) FILTER (WHERE vehicle_age <= 4) / 1e5, 2) AS young_median_lakh,
       COUNT(*) FILTER (WHERE vehicle_age >= 8) AS old_n,
       ROUND(MEDIAN(selling_price) FILTER (WHERE vehicle_age >= 8) / 1e5, 2) AS old_median_lakh
FROM luxury l JOIN m USING (brand, model)
GROUP BY l.brand, l.model
ORDER BY young_median_lakh DESC NULLS LAST;
