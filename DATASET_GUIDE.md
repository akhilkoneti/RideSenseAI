# RideSense AI — Dataset Guide

## Required Uber Fares Dataset columns

Upload a CSV containing these seven fields (additional fields are ignored):

- `fare_amount`
- `pickup_datetime`
- `pickup_longitude`
- `pickup_latitude`
- `dropoff_longitude`
- `dropoff_latitude`
- `passenger_count`

The project brief calls for 200,000+ rides. The application accepts CSV files up to 100 MB and 300,000 input rows. After cleaning, the Data Lab reports the number of retained rides and whether the 200,000-row target has been reached. A small demo dataset is only for testing the interface and must not be used as academic findings.

## Cleaning rules

The API removes rows with missing or unparseable required fields, fares at or below $0, fares above $200, passenger counts outside 1–8, invalid latitude/longitude, trips at or below 0.05 km, and trips above 100 km. The quality report shows the total rows removed and counts by rule. Rule counts can overlap when a row violates multiple rules.

## Calculated features and analysis

- Trip distance using the Haversine formula (kilometres)
- Pickup hour, weekday and month
- Night flag: before 06:00 or from 22:00 onward
- Fare histogram, distance/fare scatter sample, hourly average fare, passenger-count distribution
- Weekday-by-hour average-fare heatmap
- Day/night fare distribution (five-number summary), mean fare per kilometre
- 18:00–19:59 fare comparison against all other hours
- Linear Regression vs degree-2 Polynomial Regression, evaluated on a held-out test split

Expected findings in the project brief (18% evening premium, 72% solo rides, $2.1 day and $2.8 night per km, and R² 0.75–0.85) are comparison targets only. RideSense calculates actual values from the uploaded data; it never inserts those targets as results. Model scores depend on the dataset and are not guaranteed.

If your source CSV uses different column names, make a copy and normalize its headers before upload. Keep your original dataset unchanged.
