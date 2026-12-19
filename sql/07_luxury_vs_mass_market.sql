-- Q7. Raw (unadjusted) price retention: luxury vs mass-market, median price by age, ages with >=20 listings in both.
WITH t AS (
  SELECT CASE WHEN brand IN ('BMW','Mercedes-Benz','Audi','Jaguar','Land Rover','Porsche','Volvo',
                             'Mini','Lexus','Bentley','Maserati','Ferrari','Rolls-Royce')
              THEN 'luxury' ELSE 'mass_market' END AS segment, *
  FROM all_cars
),
a AS (SELECT segment, vehicle_age, COUNT(*) AS n, MEDIAN(selling_price) AS med FROM t GROUP BY 1, 2)
SELECT l.vehicle_age, l.n AS luxury_listings, m.n AS mass_listings,
       ROUND(l.med / 1e5, 2) AS luxury_median_lakh, ROUND(m.med / 1e5, 2) AS mass_median_lakh,
       ROUND(l.med / m.med, 2) AS luxury_to_mass_ratio
FROM a l JOIN a m ON l.vehicle_age = m.vehicle_age AND l.segment = 'luxury' AND m.segment = 'mass_market'
WHERE l.n >= 20 AND m.n >= 20
ORDER BY l.vehicle_age;
