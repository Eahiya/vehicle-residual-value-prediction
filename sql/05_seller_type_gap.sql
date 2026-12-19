-- Q5. Do dealers ask more than individuals for the same model and age? (matched cells)
WITH cell AS (
  SELECT model, vehicle_age, seller_type, MEDIAN(selling_price) AS med, COUNT(*) AS n
  FROM luxury GROUP BY model, vehicle_age, seller_type
),
paired AS (
  SELECT d.model, d.vehicle_age, d.med AS dealer_med, i.med AS indiv_med, d.n AS dealer_n, i.n AS indiv_n
  FROM cell d JOIN cell i USING (model, vehicle_age)
  WHERE d.seller_type = 'Dealer' AND i.seller_type = 'Individual'
)
SELECT COUNT(*) AS matched_model_age_cells,
       SUM(dealer_n) AS dealer_listings, SUM(indiv_n) AS individual_listings,
       ROUND(100 * (MEDIAN(dealer_med / indiv_med) - 1), 1) AS median_dealer_premium_pct
FROM paired;
