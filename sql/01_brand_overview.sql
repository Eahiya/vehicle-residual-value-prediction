-- Q1. Which luxury brands have the most listings, and what do they typically ask?
SELECT brand,
       COUNT(*)                                   AS listings,
       ROUND(MEDIAN(selling_price) / 1e5, 2)      AS median_price_lakh,
       ROUND(MEDIAN(vehicle_age), 1)              AS median_age_years,
       ROUND(MEDIAN(km_driven), 0)                AS median_km
FROM luxury
GROUP BY brand
ORDER BY listings DESC;
