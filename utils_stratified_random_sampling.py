#!/usr/bin/env python
# coding: utf-8

## Modules
from osgeo import gdal, osr
import numpy as np
import csv
import pandas as pd
from shapely.geometry import Point
import geopandas as gpd


gdal.UseExceptions()

def compute_pixel_counts(input_map, strata=None, output_csv=None):
    """
    Compute pixel counts (in hectares) for each stratum in a raster map,
    and include stratum weights (Wi). Optionally save as CSV using pandas.

    Parameters
    ----------
    input_map : str
        Path to raster file.
    strata : list, optional
        List of strata (class values) to compute pixel counts for.
        If None, all unique values in the raster will be used.
    output_csv : str, optional
        Path to save results as CSV.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ['Stratum', 'Area_ha', 'Wi']
    """

    # Open raster
    ds = gdal.Open(input_map)
    if ds is None:
        raise FileNotFoundError(f"Could not open raster: {input_map}")

    arr = ds.GetRasterBand(1).ReadAsArray().astype('uint8')

    # Determine strata if not provided
    if strata is None:
        strata = np.unique(arr)

    # Pixel area in hectares
    gt = ds.GetGeoTransform()
    pixel_area_ha = (gt[1] * abs(gt[5])) / 10000  # convert m² to ha

    # Compute areas
    areas = []
    for s in strata:
        count = np.count_nonzero(arr == s)
        areas.append(count * pixel_area_ha)

    # Compute stratum weights
    total_area = sum(areas)
    weights = [area / total_area for area in areas]

    # Create pandas DataFrame
    df = pd.DataFrame({
        'Stratum': strata,
        'Area_ha': areas,
        'Wi': weights
    })

    # Save CSV if requested
    if output_csv:
        df.to_csv(output_csv, index=False)

    return df



def allocate_samples(pixel_counts, min_allocation, Ni, output_allocation_csv=None):
    """
    Allocate samples to strata proportionally to their pixel counts,
    ensuring at least `min_allocation` per stratum.

    pixel_counts : dict or pd.DataFrame
        If dict: {stratum: pixel_count}.
        If DataFrame: must have columns ['Stratum', 'Area_ha'].
    """
    import pandas as pd

    # Convert DataFrame to dict if needed
    if isinstance(pixel_counts, pd.DataFrame):
        if 'Area_ha' not in pixel_counts.columns or 'Stratum' not in pixel_counts.columns:
            raise ValueError("DataFrame must have columns ['Stratum', 'Area_ha']")
        pixel_counts = dict(zip(pixel_counts['Stratum'], pixel_counts['Area_ha']))

    # Step 1: compute stratum weights
    total_pixels = sum(pixel_counts.values())
    Wi = {k: v / total_pixels for k, v in pixel_counts.items()}

    # Step 2: allocate minimum to each stratum
    sample_allocation = {k: min_allocation for k in pixel_counts}

    # Step 3: compute remaining samples to distribute proportionally
    remaining = Ni - sum(sample_allocation.values())
    if remaining > 0:
        for k in Wi:
            sample_allocation[k] += int(remaining * Wi[k])

        # Step 4: fix rounding issues to ensure total sums to Ni
        allocated = sum(sample_allocation.values())
        diff = Ni - allocated
        if diff > 0:
            # add leftover samples to strata with largest weights
            for k, _ in sorted(Wi.items(), key=lambda x: -x[1]):
                if diff <= 0:
                    break
                sample_allocation[k] += 1
                diff -= 1

    # Optionally save allocation to CSV
    if output_allocation_csv:
        df = pd.DataFrame(list(sample_allocation.items()), columns=["Stratum", "Sample units"])
        df.to_csv(output_allocation_csv, index=False)

    return sample_allocation



def draw_samples(map_path, sample_allocation, out_gpkg, seed=0, v=False):
    """
    Samples points from a categorical raster by stratum and saves results as a GeoPackage.

    map_path: path to categorical raster
    sample_allocation: dict {stratum_value: n_samples}
    out_gpkg: output GeoPackage path
    seed: random seed
    v: verbose
    """

    # Open raster
    ds = gdal.Open(map_path)
    band = ds.GetRasterBand(1)
    width = ds.RasterXSize
    height = ds.RasterYSize
    gt = ds.GetGeoTransform()
    proj = ds.GetProjection()

    samples = {"stratum_pred": [], "row": [], "col": [], "geometry": []}

    np.random.seed(seed)  # reproducibility

    # Loop over strata
    for stratum, n_samples in sample_allocation.items():
        if v:
            print(f"Stratum {stratum}, sampling {n_samples} points...")
        sampled = 0

        while sampled < n_samples:
            col = np.random.randint(0, width)
            row = np.random.randint(0, height)

            val = band.ReadAsArray(col, row, 1, 1)[0, 0]

            if val == stratum:
                # Convert pixel to coordinates (pixel center)
                x = gt[0] + (col + 0.5) * gt[1] + (row + 0.5) * gt[2]
                y = gt[3] + (col + 0.5) * gt[4] + (row + 0.5) * gt[5]

                samples["stratum_pred"].append(val)
                samples["row"].append(row)
                samples["col"].append(col)
                samples["geometry"].append(Point(x, y))

                sampled += 1

        if v:
            print(f"  Sampled {sampled}/{n_samples}")

    # Create GeoDataFrame and save as GPKG
    gdf = gpd.GeoDataFrame(samples, geometry="geometry", crs=proj)
    gdf.to_file(out_gpkg, driver="GPKG")

    if v:
        print(f"Saved {len(gdf)} samples to {out_gpkg}")

    return gdf

def extract_true_class_values(samples_gpkg, crop_map_true, out_gpkg,
                              nodata_class, v=False):
    """
    Extract raster values at points stored in a GeoPackage and save as a new GeoPackage.
    If sampled value equals raster NoData, assign nodata_class.

    samples_gpkg: path to GeoPackage with sampled points
    crop_map_true: path to raster from which to extract values
    out_gpkg: path to save the new GeoPackage
    nodata_class: value to assign when "true" value is NoData or out of bounds
    v: verbose
    """

    gdf = gpd.read_file(samples_gpkg)

    ds = gdal.Open(crop_map_true)
    band = ds.GetRasterBand(1)
    gt = ds.GetGeoTransform()
    nodata = band.GetNoDataValue()

    if v:
        print(f"Raster NoData value: {nodata}")

    true_values = []

    for idx, row in gdf.iterrows():
        x, y = row.geometry.x, row.geometry.y
        col = int((x - gt[0]) / gt[1])
        row_idx = int((y - gt[3]) / gt[5])  # gt[5] negative

        if 0 <= col < ds.RasterXSize and 0 <= row_idx < ds.RasterYSize:
            val = band.ReadAsArray(col, row_idx, 1, 1)[0, 0]

            if nodata is not None and val == nodata:
                true_values.append(nodata_class)
            else:
                true_values.append(val)
        else:
            true_values.append(nodata_class)
            if v:
                print(f"Point {idx} out of bounds, assigning {nodata_class}")

    gdf["true_class"] = true_values
    gdf.to_file(out_gpkg, driver="GPKG")

    if v:
        print(f"Saved {len(gdf)} points with true_class to {out_gpkg}")

    return gdf




def compute_stratified_random_sampling_metrics(pixel_counts, pred, true, output_csv=None, v=False):
    """
    Compute stratified area estimates and uncertainty metrics.

    Parameters
    ----------
    pixel_counts : df
        Has columns Stratum and Area_ha
    pred : array-like
        Predicted class labels.
    true : array-like
        True/reference class labels.
    output_csv : str or None
        If provided, saves the results DataFrame to this CSV path.
    v: bool
        If true, verbose

    Returns
    -------
    df : pd.DataFrame
        DataFrame with per-class area estimates, SE, CI, and percentages.
    """
    import numpy as np
    import pandas as pd
    from sklearn.metrics import confusion_matrix

    # COnvert to dict for formula
    pixel_counts = pixel_counts.set_index('Stratum')['Area_ha'].to_dict()

    # Compute confusion matrix (rows=predicted, cols=true)
    cm = confusion_matrix(pred, true)
    numberOfClasses = len(cm[0])
    total_pixels = sum(pixel_counts.values())
    W = [pixel_counts[value] / total_pixels for value in pixel_counts]

    # Proportional confusion matrix
    Pij = np.zeros((numberOfClasses, numberOfClasses))
    for i in range(numberOfClasses):
        ni = sum(cm[i])
        for j in range(numberOfClasses):
            Pij[i, j] = W[i] * cm[i, j] / ni if ni > 0 else 0

    # Compute areas
    Areas = [sum(Pij[:, i]) * total_pixels for i in range(numberOfClasses)]

    # Compute standard errors for areas
    AreasSTDERR = []
    for k in range(numberOfClasses):
        AreasSTDERR.append(
            np.sqrt(sum(
                ((W[i] * Pij[i, k]) - (Pij[i, k] ** 2)) / (sum(cm[i]) - 1) if sum(cm[i]) > 1 else 0
                for i in range(numberOfClasses)
            ))
        )

    AreasSE_total = [total_pixels * AreasSTDERR[i] for i in range(numberOfClasses)]

    # Prepare DataFrame
    df = pd.DataFrame({
        'Area_ha': Areas,
        'SE_Ha': AreasSE_total,
        'CI_Ha': [se * 1.96 for se in AreasSE_total],
        'SE%': [se / area if area != 0 else np.nan for se, area in zip(AreasSE_total, Areas)],
        'CI%': [(se * 1.96) / area if area != 0 else np.nan for se, area in zip(AreasSE_total, Areas)]
    }, index=range(numberOfClasses))
    df.index.name = "class"

    if output_csv:
        df.to_csv(output_csv)
        if v:
            print(f"Saved stratified sampling metrics to {output_csv}")

    if v:
        print(df)

    return df



