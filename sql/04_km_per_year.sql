-- Q4. How intensively are luxury cars driven? Distribution of km per year of age.
WITH k AS (SELECT *, km_driven / GREATEST(vehicle_age, 1) AS km_per_year FROM luxury)
SELECT brand, COUNT(*) AS listings,
       ROUND(QUANTILE_CONT(km_per_year, 0.25), 0) AS p25_km_per_year,
       ROUND(MEDIAN(km_per_year), 0)              AS median_km_per_year,
       ROUND(QUANTILE_CONT(km_per_year, 0.75), 0) AS p75_km_per_year
FROM k
GROUP BY brand
HAVING COUNT(*) >= 20
ORDER BY median_km_per_year DESC;
