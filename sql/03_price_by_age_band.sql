-- Q3. How does the median asking price change across age bands (brands with >= 20 listings)?
WITH b AS (
  SELECT *, CASE WHEN vehicle_age <= 3 THEN '0-3 yrs'
                 WHEN vehicle_age <= 6 THEN '4-6 yrs'
                 WHEN vehicle_age <= 9 THEN '7-9 yrs'
                 ELSE '10+ yrs' END AS age_band
  FROM luxury
  WHERE brand IN (SELECT brand FROM luxury GROUP BY brand HAVING COUNT(*) >= 20)
)
SELECT brand, age_band, COUNT(*) AS listings,
       ROUND(MEDIAN(selling_price) / 1e5, 2) AS median_price_lakh
FROM b
GROUP BY brand, age_band
HAVING COUNT(*) >= 20
ORDER BY brand, MIN(vehicle_age);
