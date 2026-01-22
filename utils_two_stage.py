#!/usr/bin/env python
# coding: utf-8

import numpy as np
from osgeo import gdal
import multiprocessing as mp
import csv
import geopandas as gpd
from shapely.geometry import box, Point
import os
import pandas as pd

gdal.UseExceptions()


def process_block_array(params):
    block, orig_nodata, classes_to_process, block_full_size = params
    nodata_mask = (block == orig_nodata) if orig_nodata is not None else np.zeros(block.shape, dtype=bool)
    combined_mask = np.isin(block, classes_to_process)
    total_target_pixels = np.sum(combined_mask)
    coef_psu = total_target_pixels / block_full_size

    props = {'coef_psu': coef_psu}
    if total_target_pixels > 0:
        for cls in classes_to_process:
            count_cls = np.sum(block == cls)
            prop_cls = (count_cls / total_target_pixels) * 100
            props[cls] = prop_cls
    else:
        for cls in classes_to_process:
            props[cls] = 255  # NoData marker

    return props


def create_grid_class_proportions(input_raster, csv_output, gpkg_output=None,
                                       block_size_m=5000, classes_to_process=None, nb_parallel_processes=14,
                                       tif_output_dir=None, v=False):
    if not classes_to_process:
        raise ValueError("classes_to_process must be a non-empty list of class values")

    classes_to_process = sorted(classes_to_process)

    if v:
        print("Opening input raster...")
    ds = gdal.Open(input_raster)
    gt = ds.GetGeoTransform()
    pixel_width = gt[1]
    pixel_height = abs(gt[5])
    xsize = ds.RasterXSize
    ysize = ds.RasterYSize

    orig_nodata = ds.GetRasterBand(1).GetNoDataValue()
    if v:
        print(f"Input raster size: {xsize} x {ysize}")
        print(f"Pixel size: {pixel_width}m x {pixel_height}m")
        print(f"Original NoData value: {orig_nodata}")

    block_size_x = int(block_size_m / pixel_width)
    block_size_y = int(block_size_m / pixel_height)
    block_full_size = block_size_x * block_size_y
    if v:
        print(f"Block size in pixels: {block_size_x} x {block_size_y}")

    blocks = []
    coords = []
    for y_off in range(0, ysize, block_size_y):
        for x_off in range(0, xsize, block_size_x):
            win_xsize = min(block_size_x, xsize - x_off)
            win_ysize = min(block_size_y, ysize - y_off)
            block = ds.GetRasterBand(1).ReadAsArray(x_off, y_off, win_xsize, win_ysize)
            blocks.append((block, orig_nodata, classes_to_process, block_full_size))
            coords.append((x_off, y_off, win_xsize, win_ysize))
    if v:
        print(f"Starting parallel processing on {len(blocks)} blocks using {nb_parallel_processes} CPUs...")
    with mp.Pool(processes=nb_parallel_processes) as pool:
        results = pool.map(process_block_array, blocks)

    # Write CSV
    csv_columns = ['x_off', 'y_off', 'win_xsize', 'win_ysize', 'coef_psu'] + [f'prop_{cls}' for cls in
                                                                              classes_to_process]
    if v:
        print(f"Writing results to CSV {csv_output}...")
    with open(csv_output, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=csv_columns)
        writer.writeheader()
        for (x_off, y_off, win_xsize, win_ysize), props in zip(coords, results):
            row = {
                'x_off': x_off,
                'y_off': y_off,
                'win_xsize': win_xsize,
                'win_ysize': win_ysize,
                'coef_psu': props['coef_psu']
            }
            for cls in classes_to_process:
                row[f'prop_{cls}'] = props[cls]
            writer.writerow(row)

    # Reconstruct shapefile polygons
    if gpkg_output:
        if v:
            print(f"Reconstructing polygons and writing to {gpkg_output}...")
        polygons = []
        for (x_off, y_off, win_xsize, win_ysize), props in zip(coords, results):
            minx = gt[0] + x_off * pixel_width
            maxy = gt[3] - y_off * pixel_height
            maxx = minx + win_xsize * pixel_width
            miny = maxy - win_ysize * pixel_height

            geom = box(minx, miny, maxx, maxy)
            props_copy = {f'prop_{cls}': props[cls] for cls in classes_to_process}
            polygons.append((geom, props_copy))

        gdf = gpd.GeoDataFrame(
            [p[1] for p in polygons],
            geometry=[p[0] for p in polygons],
            crs=ds.GetProjection()
        )
        gdf.to_file(gpkg_output)

    if tif_output_dir:
        if v:
            print("Reconstructing tif spatial integrity files")

        os.makedirs(tif_output_dir, exist_ok=True)
        for cls in classes_to_process:
            out_array = np.full((ysize, xsize), 255, dtype=np.uint8)  # use 255 as NoData
            for (x_off, y_off, win_xsize, win_ysize), props in zip(coords, results):
                block_val = props[cls]

                # Convert to percentage scale, clip to 0–100, round, and cast
                block_val = np.clip(round(block_val), 0, 100)
                block_val = np.uint8(block_val)

                # Fill the block area with this value
                out_array[y_off:y_off + win_ysize, x_off:x_off + win_xsize] = block_val

            # Save output raster
            out_path = os.path.join(tif_output_dir, f'prop_class_{cls}.tif')
            driver = gdal.GetDriverByName('GTiff')
            out_ds = driver.Create(out_path, xsize, ysize, 1, gdal.GDT_Byte)
            out_ds.SetGeoTransform(gt)
            out_ds.SetProjection(ds.GetProjection())
            out_ds.GetRasterBand(1).WriteArray(out_array)
            out_ds.GetRasterBand(1).SetNoDataValue(255)
            out_ds.FlushCache()

    return block_size_x, abs(pixel_width)

    print("All done.")

def cumsum_area_psus(psu_props_csv, strata_to_process=[2, 3],
                     stratum_of_interest=2,
                     psu_size=5000,
                     output_csv=None,
                     output_gpkg=None,
                     ref_tif=None):
    """
    Calculate pixel counts corresponding to 95% area for given strata and optionally export to CSV and/or geopackage.

    Parameters
    ----------
    psu_props_csv : str
        Path to CSV file with per block proportions of area covered by a stratum, including x_off, y_off, win_xsize, win_ysize.
    psu_size : int
        Size of the PSU block (in pixels from create_grid_class_proportions).
    strata_to_process : list
        List of stratum values for which to compute areas.
    stratum_of_interest : int
        Stratum value of interest (not directly used in current calculations).
    output_csv : str or None
        Path to save CSV output. If None, CSV is not saved.
    output_gpkg : str or None
        Path to save geopackage output. If None, geopackage is not saved.
    ref_tif : str or None
        Path to a reference raster. Used to extract geotransform and CRS when saving geopackage.
    """

    print("Pixel counting PSU area")
    # Load CSV
    df = pd.read_csv(psu_props_csv)
    for col in df.columns:
        if col.startswith('Unnamed'):
            df = df.drop(columns=[col])

    # Block area in m²
    block_area_px = psu_size  ** 2

    # Calculate areas
    for stratum in strata_to_process:
        areas = []
        for prop, coef_psu in zip(df[f'prop_{stratum}'], df['coef_psu']):
            if prop == 255:
                areas.append(-999)
            else:
                proportion = prop / 100
                pixel_count = proportion * block_area_px * coef_psu
                areas.append(pixel_count)
        df[f'area_{stratum}'] = areas

    # Sort df by stratum of interest
    df = df.sort_values(by=[f'area_{stratum_of_interest}'], ascending=False)
    df.reset_index(drop=True, inplace=True)
    tot = df[df[f'area_{stratum_of_interest}'] != -999][f'area_{stratum_of_interest}'].sum()

    # Calculate relative cumsum
    mask = df[f'area_{stratum_of_interest}'] != -999
    df[f'relcs_{stratum_of_interest}'] = -999.0  # explicitly float
    df.loc[mask, f'relcs_{stratum_of_interest}'] = (
            df.loc[mask, f'area_{stratum_of_interest}'].cumsum() / float(tot)
    )

    # Save CSV if requested
    if output_csv:
        df.to_csv(output_csv, index=False)

    # Save geopackage if requested
    if output_gpkg:
        if not ref_tif:
            raise ValueError("ref_tif must be provided to reconstruct polygons.")

        # Open reference raster to get geotransform and CRS
        ds = gdal.Open(ref_tif)
        if ds is None:
            raise FileNotFoundError(f"Cannot open reference raster: {ref_tif}")

        gt = ds.GetGeoTransform()
        crs = ds.GetProjection()

        pixel_width = gt[1]
        pixel_height = abs(gt[5])  # Usually negative in geotransform

        polygons = []
        for _, row in df.iterrows():
            minx = gt[0] + row['x_off'] * pixel_width
            maxy = gt[3] - row['y_off'] * pixel_height
            maxx = minx + row['win_xsize'] * pixel_width
            miny = maxy - row['win_ysize'] * pixel_height
            geom = box(minx, miny, maxx, miny + row['win_ysize'] * pixel_height)
            polygons.append(geom)

        gdf = gpd.GeoDataFrame(df, geometry=polygons, crs=crs)
        gdf.to_file(output_gpkg)

    print("Done.")

    return df


def discretize_PSU_strata_sqrt_rule(psu_props_csv, nb_strata, disc_col,
                                    bottom_limit, top_limit,
                                    stratum_bounds_csv=None,
                                    output_csv=None,
                                    output_gpkg=None,
                                    ref_tif=None):
    """
    Discretize PSU values into strata using the square root frequency rule.

    Parameters
    ----------
    psu_props_csv : str
        CSV output from perc95_area_psus
    nb_strata : int
        Number of strata
    disc_col : str
        Column name to discretize
    bottom_limit : float
        Lower bound for discretization
    top_limit : float
        Upper bound for discretization
    stratum_bounds_csv : str or None
        Path to save computed stratum bounds as CSV
    output_csv : str or None
        Path to save DataFrame with strata classification
    output_gpkg : str or None
        Path to save geopackage with strata classification
    ref_tif : str or None
        Path to reference raster for geopackage geometry
    """

    print("Discretizing psu based on square root rule")

    # Load CSV
    df = pd.read_csv(psu_props_csv)
    for col in df.columns:
        if col.startswith('Unnamed'):
            df = df.drop(columns=[col])

    # Filter values within limits for bound computation
    vals = df.loc[(df[disc_col] >= bottom_limit) & (df[disc_col] <= top_limit), disc_col]

    # Compute histogram
    hist, bin_edges = np.histogram(vals, bins=100)

    # Square root of frequencies
    freq_sqrt = np.sqrt(hist)

    # Cumulative sum of sqrt frequencies
    freq_cum = np.cumsum(freq_sqrt)

    # Total cumulative
    total = freq_cum[-1]

    # Bound spacing
    bound = total / nb_strata
    bounds_cumvals = [bound * i for i in range(1, nb_strata)]

    # Find bin-edge values corresponding to these cumulative bounds
    stratum_bounds = []
    for b_val in bounds_cumvals:
        idx = np.argmin(np.abs(freq_cum - b_val))
        bound_val = bin_edges[idx + 1]  # bin_edges length = hist length + 1
        stratum_bounds.append(bound_val)

    # Save bounds if requested
    if stratum_bounds_csv:
        pd.DataFrame({"stratum_bound": stratum_bounds}).to_csv(stratum_bounds_csv, index=False)

    # Create stratum column
    stratum_col = "strata_psu"
    df[stratum_col] = -999  # default to -999 for out-of-bounds

    # Mask valid rows
    valid_mask = (df[disc_col] >= bottom_limit) & (df[disc_col] <= top_limit)

    # Bin edges for discretization
    bin_edges = [bottom_limit] + stratum_bounds + [top_limit]

    # Apply discretization (labels start at 1)
    df.loc[valid_mask, stratum_col] = pd.cut(
        df.loc[valid_mask, disc_col],
        bins=bin_edges,
        labels=False,
        include_lowest=True
    ) + 1

    # Save CSV
    if output_csv:
        df.to_csv(output_csv, index=False)

    # Save geopackage
    if output_gpkg:
        if not ref_tif:
            raise ValueError("ref_tif must be provided to create geopackage.")
        ds = gdal.Open(ref_tif)
        gt = ds.GetGeoTransform()
        crs = ds.GetProjection()

        pixel_width = gt[1]
        pixel_height = abs(gt[5])

        polygons = []
        for _, row in df.iterrows():
            minx = gt[0] + row['x_off'] * pixel_width
            maxy = gt[3] - row['y_off'] * pixel_height
            maxx = minx + row['win_xsize'] * pixel_width
            miny = maxy - row['win_ysize'] * pixel_height
            polygons.append(box(minx, miny, maxx, miny + row['win_ysize'] * pixel_height))

        gdf = gpd.GeoDataFrame(df, geometry=polygons, crs=crs)
        gdf.to_file(output_gpkg)

    print("Done.")

    return df, stratum_bounds

def equal_allocation_PSUs(Nipsu, nb_PSU_strata, csv_outdir=None):
    """
    Allocate PSUs equally among strata and optionally save the allocation to CSV.

    Parameters
    ----------
    Nipsu : int
        Total number of PSUs to allocate.
    nb_PSU_strata : int
        Number of strata.
    csv_outdir : str or None
        Path to output CSV file. If None, no file is written.

    Returns
    -------
    dict
        Dictionary with stratum IDs as keys and allocated PSU counts as values.
    """

    strata = list(range(1, nb_PSU_strata + 1))
    base = Nipsu // nb_PSU_strata
    psu_allocation = {stratum: base for stratum in strata}

    if Nipsu % nb_PSU_strata > 0:
        psu_allocation[strata[0]] += Nipsu % nb_PSU_strata

    # Optional CSV output
    if csv_outdir is not None:
        df_out = pd.DataFrame({
            "PSU_stratum": list(psu_allocation.keys()),
            "n_psu": list(psu_allocation.values())
        })
        df_out.to_csv(csv_outdir, index=False)

    return psu_allocation


def sample_PSUs_by_stratum(psu_props_csv, stratum_col, psu_allocation, random_seed=42,
                           output_csv=None, output_gpkg=None, ref_tif=None):
    """
    Randomly sample rows within each stratum and optionally export as CSV and geopackage.

    Parameters
    ----------
    psu_props_csv : str
        Path to CSV.
    stratum_col : str
        Column name indicating stratum assignment.
    psu_allocation : dict
        Dictionary of {stratum_value: n_rows_to_sample}.
    random_seed : int
        Random seed for reproducibility.
    output_csv : str or None
        Path to save output CSV with 'sel_psu' column.
    output_gpkg : str or None
        Path to save output geopackage.
    ref_tif : str or None
        Reference raster for georeferencing polygons.

    Returns
    -------
    pd.DataFrame
        DataFrame with 'sel_psu' column added.
    """

    print("Sampling psus")
    # Load DataFrame
    df = pd.read_csv(psu_props_csv)
    for col in df.columns:
        if col.startswith('Unnamed'):
            df = df.drop(columns=[col])

    # Initialize selection column
    df['sel_psu'] = 0

    # Sample within each stratum
    for stratum, n in psu_allocation.items():
        stratum_mask = df[stratum_col] == stratum
        stratum_rows = df[stratum_mask]

        # Adjust n if stratum has fewer rows
        n_actual = min(n, len(stratum_rows))
        sampled_indices = stratum_rows.sample(n=n_actual, random_state=random_seed).index

        df.loc[sampled_indices, 'sel_psu'] = 1

        # Assign PSU IDs
    selected_idx = df[df["sel_psu"] == 1].index
    df.loc[:, "psu_id"] = -999
    df.loc[selected_idx, "psu_id"] = np.arange(1, len(selected_idx) + 1)

    # Save CSV if requested
    if output_csv:
        df.to_csv(output_csv, index=False)

    # Save gpkg if requested
    if output_gpkg:
        if not ref_tif:
            raise ValueError("ref_tif must be provided to create geopackage.")
        ds = gdal.Open(ref_tif)
        gt = ds.GetGeoTransform()
        crs = ds.GetProjection()

        pixel_width = gt[1]
        pixel_height = abs(gt[5])

        polygons = []
        for _, row in df.iterrows():
            minx = gt[0] + row['x_off'] * pixel_width
            maxy = gt[3] - row['y_off'] * pixel_height
            maxx = minx + row['win_xsize'] * pixel_width
            miny = maxy - row['win_ysize'] * pixel_height
            polygons.append(box(minx, miny, maxx, miny + row['win_ysize'] * pixel_height))

        gdf = gpd.GeoDataFrame(df, geometry=polygons, crs=crs)
        gdf.to_file(output_gpkg)

    print("Done.")

    return df

def draw_SSU_within_PSUs(map_path, psu_csv, n_ssu, out_gpkg, seed=0, v=False):
    """
    Randomly sample SSUs within each sampled PSU.

    Parameters
    ----------
    map_path : str
        Path to raster map.
    psu_csv : str
        Output csv of sample_PSUs_by_stratum containing PSU geometry and
        columns: ['psu_id', 'x_off', 'y_off', 'win_xsize', 'win_ysize'].
    n_ssu : int
        Number of SSUs to draw within each PSU.
    out_gpkg : str
        Output GeoPackage path.
    seed : int
        Random seed.
    v : bool
        Verbose.

    Returns
    -------
    GeoDataFrame
        SSU samples with PSU id, row, col, x, y.
    """

    ds = gdal.Open(map_path)
    gt = ds.GetGeoTransform()
    proj = ds.GetProjection()

    np.random.seed(seed)

    samples = {
        "psu_id": [],
        "row": [],
        "col": [],
        "x": [],
        "y": [],
        "geometry": []
    }

    df = pd.read_csv(psu_csv)
    psu_df = df[df['psu_id']!= -999]

    for _, psu in psu_df.iterrows():
        psu_id = psu["psu_id"]
        x0 = int(psu["x_off"])
        y0 = int(psu["y_off"])
        nx = int(psu["win_xsize"])
        ny = int(psu["win_ysize"])

        if v:
            print(f"Sampling {n_ssu} SSUs in PSU {psu_id}")

        for i in range(n_ssu):
            col = np.random.randint(x0, x0 + nx)
            row = np.random.randint(y0, y0 + ny)

            # Pixel center coordinates
            x = gt[0] + (col + 0.5) * gt[1] + (row + 0.5) * gt[2]
            y = gt[3] + (col + 0.5) * gt[4] + (row + 0.5) * gt[5]

            samples["psu_id"].append(psu_id)
            samples["row"].append(row)
            samples["col"].append(col)
            samples["x"].append(x)
            samples["y"].append(y)
            samples["geometry"].append(Point(x, y))

    gdf = gpd.GeoDataFrame(samples, geometry="geometry", crs=proj)
    gdf.to_file(out_gpkg, driver="GPKG")

    if v:
        print(f"Saved {len(gdf)} SSUs to {out_gpkg}")

    return gdf

def compute_psu_proportions(psu_csv, ssu_gpkg, ref_tif, ssu_strata,
                            output_csv=None, output_gpkg=None, v=False):
    """
    Compute class proportions within each sampled PSU from SSU samples,
    keeping all PSUs in the table (unselected PSUs get -999).
    """

    if v:
        print("Computing PSU proportions from SSU samples")

    # Load PSU table (keep all rows)
    df_psu = pd.read_csv(psu_csv)

    # Load SSU samples
    gdf_ssu = gpd.read_file(ssu_gpkg)

    # Initialize proportion columns with -999
    for s in ssu_strata:
        df_psu[f"p{s}"] = -999.0

    # Compute proportions per selected PSU
    for psu_id, group in gdf_ssu.groupby("psu_id"):
        vals = group["true_class"].values
        n = len(vals)
        for s in ssu_strata:
            prop = np.sum(vals == s) / n
            df_psu.loc[df_psu["psu_id"] == psu_id, f"p{s}"] = prop

    # Save CSV
    if output_csv:
        df_psu.to_csv(output_csv, index=False)

    # Save PSU polygons with proportions
    if output_gpkg:
        ds = gdal.Open(ref_tif)
        gt = ds.GetGeoTransform()
        proj = ds.GetProjection()

        pixel_width = gt[1]
        pixel_height = abs(gt[5])

        polygons = []
        for _, row in df_psu.iterrows():
            minx = gt[0] + row["x_off"] * pixel_width
            maxy = gt[3] - row["y_off"] * pixel_height
            maxx = minx + row["win_xsize"] * pixel_width
            miny = maxy - row["win_ysize"] * pixel_height
            polygons.append(box(minx, miny, maxx, maxy))

        gdf_psu = gpd.GeoDataFrame(df_psu, geometry=polygons, crs=proj)
        gdf_psu.to_file(output_gpkg)

    if v:
        print("Done.")

    return df_psu


def compute_metrics_2stage_design_based(psu_gdf_csv, nb_psu_strata, ssu_strata, ref_tif, metrics_csv=None, v=False):
    """
    Compute two-stage SRS metrics (area, variance, SE, CI, relative SE/CI)
    using PSU-level proportions computed from SSU samples.
    Areas and variances are converted to hectares.

    Parameters
    ----------
    psu_gdf_csv : str
        CSV of PSU table with columns ['psu_id', 'sel_psu', 'strata_psu', 'area', p{class}].
    nb_psu_strata : int
        Number of PSU stratum values.
    ssu_strata : list
        List of SSU class values.
    ref_tif : str
        Reference tif from where to gather pixel resolution
    metrics_csv : str or None
        Optional path to save summary metrics per SSU stratum.
    v : bool
        Verbose.

    Returns
    -------
    pd.DataFrame
        Summary metrics per SSU stratum in hectares: Area, Var, SE, CI, relSE, relCI.
    """

    psu_strata = np.arange(1, nb_psu_strata + 1)

    df = pd.read_csv(psu_gdf_csv)
    for col in df.columns:
        if col.startswith('Unnamed'):
            df = df.drop(columns=[col])

    mask = df['sel_psu'] == 1  # selected PSUs

    # Compute PSU total pixel area (sum of area_{ssu_stratum})
    df['area'] = df[[f'area_{s}' for s in ssu_strata]].sum(axis=1)

    # Compute SRS_A per SSU stratum (area per PSU)
    for s in ssu_strata:
        prop_col = f"p{s}"            # proportion in PSU
        area_col = f"SRS_A{s}"        # area estimate per PSU
        df.loc[mask, area_col] = df.loc[mask, 'area'] * df.loc[mask, prop_col]
        df.loc[~mask, area_col] = -999

    # Compute pixel area in m²
    ds = gdal.Open(ref_tif)
    pixel_area_m2 = abs(ds.GetGeoTransform()[1] * ds.GetGeoTransform()[5])

    # Initialize metrics dict
    all_stats = {s: {'Area': 0, 'Var': 0} for s in ssu_strata}

    for psu_stratum in psu_strata:
        nh = df.loc[(df['sel_psu'] == 1) & (df['strata_psu'] == psu_stratum), 'coef_psu'].sum()
        Nh = df.loc[df['strata_psu'] == psu_stratum, 'coef_psu'].sum()

        for s in ssu_strata:
            ssu_areas_px = df.loc[(df['sel_psu'] == 1) & (df['strata_psu'] == psu_stratum), f"SRS_A{s}"].tolist()
            if len(ssu_areas_px) == 0:
                continue

            # Convert areas to m² first
            ssu_areas_m2 = np.array(ssu_areas_px) * pixel_area_m2

            sample_var = np.var(ssu_areas_m2, ddof=1)  # sample variance in m²
            area_est = Nh / nh * np.sum(ssu_areas_m2)
            V_area = Nh ** 2 * (1 - nh / Nh) * sample_var / nh

            all_stats[s]['Area'] += area_est
            all_stats[s]['Var'] += V_area

    # Convert to hectares (1 ha = 10,000 m²)
    for s in ssu_strata:
        all_stats[s]['Area'] /= 10000
        all_stats[s]['Var'] /= 10000**2  # variance scales with square of units
        all_stats[s]['SE'] = np.sqrt(all_stats[s]['Var'])
        all_stats[s]['CI'] = all_stats[s]['SE'] * 1.96
        all_stats[s]['relSE'] = all_stats[s]['SE'] / all_stats[s]['Area']
        all_stats[s]['relCI'] = all_stats[s]['CI'] / all_stats[s]['Area']

    stats_df = pd.DataFrame.from_dict(all_stats, orient='index').reset_index().rename(columns={'index': 'ssu_stratum'})

    if metrics_csv:
        stats_df.to_csv(metrics_csv, index=False)

    if v:
        print("2-stage PSU SRS metrics computed (areas in ha).")

    return stats_df


def compute_2stage_srs_regression_estimator_metrics(psu_props_csv, nb_psu_strata, ssu_strata, block_size, pixel_size,
                                                metrics_csv=None, v=False):
    """
    Compute regression-based two-stage SRS metrics (area, variance, SE, CI, relative SE/CI)
    using PSU-level proportions, with areas returned in hectares.

    Parameters
    ----------
    psu_props_csv : str
        CSV with PSU properties.
    nb_psu_strata : int
        Number of PSU stratum values.
    ssu_strata : list
        SSU class values.
    block_size : float
        PSU block size in meters.
    pixel_size : float
        Raster pixel size in meters.
    output_csv : str or None
        Optional CSV to save PSU table.
    metrics_csv : str or None
        Optional CSV to save summary metrics.
    v : bool
        Verbose.

    Returns
    -------
    pd.DataFrame
        Summary metrics per SSU stratum in hectares.
    """
    psu_strata = np.arange(1, nb_psu_strata + 1)

    # Load PSU table
    try:
        df = pd.read_csv(psu_props_csv)
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    except:
        df = psu_props_csv


    # Block area in m²
    block_area_m2 = (block_size * pixel_size) ** 2
    block_area_ha = block_area_m2 / 10000  # convert to ha
    print(block_area_ha)

    # Initialize stats
    all_stats = {s: {'Area': 0, 'Var': 0} for s in ssu_strata}

    for stratum in psu_strata:

        Ni = df.loc[df['strata_psu'] == stratum, 'coef_psu'].sum()

        for ssu_stratum in ssu_strata:

            mask_sel = (df['sel_psu'] == 1) & (df['strata_psu'] == stratum)

            # Regression estimator inputs
            y_col = (df.loc[mask_sel, f'p{ssu_stratum}'] *
                     df.loc[mask_sel, 'coef_psu']).tolist()
            x_col = (df.loc[mask_sel, f'prop_{ssu_stratum}'] / 100 *
                     df.loc[mask_sel, 'coef_psu']).tolist()

            if len(y_col) == 0:
                continue

            xi = np.mean(x_col)
            yi = np.mean(y_col)
            Xi = np.mean(df.loc[df['strata_psu'] == stratum, f'prop_{ssu_stratum}'] / 100 *
                         df.loc[df['strata_psu'] == stratum, 'coef_psu'])

            cov = np.cov(x_col, y_col, ddof=1)[0, 1]
            sxi = np.var(x_col, ddof=1)
            bi = cov / sxi if sxi > 0 else 0

            yri = yi + bi * (Xi - xi)

            # Compute area in hectares
            area = yri * Ni * block_area_ha

            # Variance
            ni = df.loc[mask_sel, 'coef_psu'].sum()
            syi = np.var(y_col, ddof=1)
            exp_1 = (Ni ** 2 * (1 - ni / Ni)) / ni
            exp_2 = syi - 2 * bi * cov + bi ** 2 * sxi
            var_area = exp_1 * exp_2 * block_area_ha ** 2  # scale variance to ha²

            all_stats[ssu_stratum]['Area'] += area
            all_stats[ssu_stratum]['Var'] += var_area

    # Final metrics
    for s in ssu_strata:
        all_stats[s]['SE'] = np.sqrt(all_stats[s]['Var'])
        all_stats[s]['CI'] = all_stats[s]['SE'] * 1.96
        all_stats[s]['relSE'] = all_stats[s]['SE'] / all_stats[s]['Area']
        all_stats[s]['relCI'] = all_stats[s]['CI'] / all_stats[s]['Area']

    stats_df = pd.DataFrame.from_dict(all_stats, orient='index').reset_index().rename(columns={'index': 'ssu_stratum'})

    if metrics_csv:
        stats_df.to_csv(metrics_csv, index=False)

    if v:
        print("2-stage regression SRS metrics computed (areas in ha).")

    return stats_df



