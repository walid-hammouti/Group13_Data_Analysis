# Spatial group decision (Step 2)

FERKIOUI Akram, branch `analysis/step02-spatial`, notebook `notebooks/05_sensors_and_zones.ipynb`.

## Evidence

- Every sensor appears in **all 5 zones** (5-5 zones per sensor, about 80-120 records per sensor x zone cell). A sensor is not located in one zone.
- Latitude/longitude are **not constant per sensor**: 28 of 30 sensors have a different latitude on (almost) every record. Each sensor covers almost the whole map (median latitude width 2.39 degrees, longitude width 1.79).
- The 5 zones fill the **same coordinate rectangle** (latitude ~10.80-13.20, longitude ~78.50-80.30 for every zone, means within ~0.03 degrees of each other).
- Rounding the coordinates does not create places either: a typical rounded (0.1 degree) cell contains records from all 5 zones and many sensors.

## Decision

**Spatial GroupKFold by sensor, by zone, or by rounded coordinates is not reliable in this dataset.** The groups would be random subsets of the rows, not disjoint places, so such a split would not test generalization to new locations - it would just look like a random split with a spatial label.

For Step 8 this means: do not present sensor/zone GroupKFold as a spatial evaluation. If a group split is run at all, it must be labelled honestly as a random-like group split, with this file as the reason.

## Step 8 update (FERKIOUI Akram, `split/step08-group`)

Re-verified on the Step 5 development rows (11952 rows): zones per sensor = 5-5, sensors per zone = 30-30, median distinct-latitudes/records per sensor = 1.000. The Step 2 conclusion stands.

**No 5-fold GroupKFold splits by sensor or by zone were created** - the groups are not places, so such folds would not be a spatial evaluation. `Data/splits_spatial.csv` therefore lists the development rows with fold = -1 and `status = not_created_invalid_groups`, and `Data/spatial_cv_config.json` records the reason. Step 11 (spatial) must report this instead of spatial scores.
