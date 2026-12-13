# RideSense AI — Complete project update

## Preserved
- React + Vite application and existing navigation
- Registration, login and SQLite-backed account storage
- CSV upload and validation flow
- Linear and degree-2 Polynomial Regression training and fare prediction
- Existing procedural 3D city preview and Route Explorer

## Analytics and data quality additions
- Detailed CSV cleaning report with input, retained and removed rows plus per-rule removal counts
- Configured fare filtering ($0 or below and above $200) and trip-distance ceiling (100 km)
- Fare quartiles/five-number summary for day and night distributions
- Average fare per kilometre by day/night
- Measured 18:00–19:59 fare change compared with other hours
- Explicit 200,000-clean-ride target status
- Expanded Insights page with fare histogram, day/night comparison, distance/fare scatter, fare-per-km comparison, weekday/hour heatmap, evening comparison and three evidence-led recommendations

## Important data and interpretation notes
- The built-in 1,800-row demo is synthetic and is only for interface testing.
- Expected percentages/prices in the assignment are not hard-coded; all findings are calculated from the uploaded CSV.
- The requested R² range is a target, not a promise. Actual held-out model metrics are displayed.
- The 3D city is a visual simulation, not live GPS, road routing or traffic data.
- Uploaded data and trained models are held in backend process memory for the current server session. Restarting the backend clears them; upload the CSV and train again.

## Run
Start the backend and frontend in separate terminals. See `README.md` for Windows and general setup commands.
