-- Q6. What is the fuel and transmission mix of luxury listings, and their median prices?
SELECT fuel_type, transmission_type, COUNT(*) AS listings,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct,
       ROUND(MEDIAN(selling_price) / 1e5, 2) AS median_price_lakh
FROM luxury
GROUP BY fuel_type, transmission_type
ORDER BY listings DESC;
