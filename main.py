#!/usr/bin/env python
# coding: utf-8

## Import modules and packages
import utils_stratified_random_sampling as srs
import utils_two_stage as ts
import os
from osgeo import gdal

from utils_two_stage import draw_SSU_within_PSUs

gdal.UseExceptions()


def main():

    ## Paths and files
    demo_data_path ='C:/ICUBE/FAO_Projects/TOGO/DID_workshop/Workshop_SampleBasedAreaEstimation/demo_data'
    crop_map_true = os.path.join(demo_data_path, 'CropMapTrue.tif')
    crop_map_pred = os.path.join(demo_data_path, 'CropMapPred.tif')


    # Ideally, here some visualization of the data

    #------------------------------------
    # Stratified random sampling example
    #------------------------------------
    if False:
        # Create output directory for stratified random sampling
        srs_outdir = demo_data_path.replace('demo_data','stratifiedRandomSampling_outputs')
        os.makedirs(srs_outdir, exist_ok=True)

        # Step 1. Compute pixel counts of predicted map
        strata = [0,1]
        output_csv = os.path.join(srs_outdir, 'pixelcounts_predicted_map.csv')
        pixel_counts_pred = srs.compute_pixel_counts(crop_map_pred, strata = strata, output_csv=output_csv) #output in pixels
        print("Pixel counts from reference map:" , pixel_counts_pred)

        # Step 2. Proportional allocation of samples, considering a min allocation for rare classes
        # Some explanation here about rare classes
        min_allocation = 100 # Minimum number of sample units to allocate
        Ni = 1000 # Total number of sample units to allocate
        allocation_csv_path = os.path.join(srs_outdir,'stratum_allocations.csv')
        allocation = srs.allocate_samples(pixel_counts_pred, min_allocation = min_allocation, Ni= Ni, output_allocation_csv=allocation_csv_path)
        print("Sample unit allocation per stratum: ", allocation)

        # Step 3. Draw samples from a map
        samples_pred_gpkg = os.path.join(srs_outdir,'stratified_random_sample.gpkg')
        samples_pred = srs.draw_samples(crop_map_pred,allocation, samples_pred_gpkg, seed = 0,v=True)
        print(samples_pred)
        # Here also display as a map visual

        # Step 4. Here some talk about how we would be using reference image interpretation, intead we draw from the True map
        samples_true_gpkg = os.path.join(srs_outdir, 'stratified_random_sample_annotated.gpkg')
        nodata_class = 0
        samples_true = srs.extract_true_class_values(samples_pred_gpkg,crop_map_true,samples_true_gpkg, nodata_class, v=True)
        print(samples_true)

        # Step 5. Compute sample-based area estimates and uncertainties
        pred, true = list(samples_true.stratum_pred), list(samples_true.true_class)
        metrics_csv_path = os.path.join(srs_outdir, 'stratified_random_sample_metrics.csv')
        metrics = srs.compute_stratified_random_sampling_metrics(pixel_counts_pred,pred,true, output_csv=metrics_csv_path)
        print(metrics)


    #-----------------------------------------------------------
    # Two stage sampling 
    #-----------------------------------------------------------

    # Creating output directory for two stage sampling results
    ts_outdir = demo_data_path.replace('demo_data','twoStageSampling_outputs')
    os.makedirs(ts_outdir, exist_ok=True)

    # Setting some generic parameters
    grid_size_m = 2500 # Spatial resolution of each PSU (in meters)
    strata = [0,1] # The strata of interest
    grid_csv_path = os.path.join(ts_outdir, f'PSU_grid_{grid_size_m}m.csv') # This CVS will store all our PSU actions
    grid_gpkg_path = os.path.join(ts_outdir, f'PSU_grid_{grid_size_m}m.gpkg')

    # Step 1. Creating a grid over the study region
    nb_cores = os.cpu_count() - 2
    psu_size_true, pixel_size = ts.create_grid_class_proportions(crop_map_pred, grid_csv_path,grid_gpkg_path,block_size_m=grid_size_m, tif_output_dir=None, classes_to_process=strata,nb_parallel_processes=nb_cores, v=True)

    # Here visualize grid over study region

    # Step 2. Sorting the grids per cropland proportion, computing the cumulative sum of proportions in descending order
    stratum_of_interest = 1
    ts.cumsum_area_psus(grid_csv_path,strata,stratum_of_interest,psu_size_true,grid_csv_path,grid_gpkg_path, crop_map_pred)

    # Step 3. Discretize PSUs into 3 PSU strata over 95% cumulative cropland region
    nb_PSU_strata = 3
    disc_col = f'relcs_{stratum_of_interest}'
    bottom_limit, top_limit = 0, 0.95 # How much of the total cropland we want to account for (1 = all croplands)
    PSU_stratum_bounds_csv = os.path.join(ts_outdir, 'PSU_stratum_bounds.csv')
    _, bds = ts.discretize_PSU_strata_sqrt_rule(grid_csv_path,nb_PSU_strata, disc_col, bottom_limit, top_limit, PSU_stratum_bounds_csv,grid_csv_path, grid_gpkg_path, crop_map_pred)

    # Step 4. Sample PSUS and SSUs
    seed = 0

    # PSU allocation
    Nipsu = 50 # Total number of primary sampling units to be visited
    PSU_allocation_csv = os.path.join(ts_outdir, 'PSU_allocation.csv')
    psu_allocation = ts.equal_allocation_PSUs(Nipsu, nb_PSU_strata, PSU_allocation_csv)
    print(psu_allocation)

    # PSU sampling
    ts.sample_PSUs_by_stratum(grid_csv_path, "strata_psu", psu_allocation,seed,grid_csv_path,grid_gpkg_path,crop_map_pred)

    # Sampling SSUs within PSUs
    Ni = 1000  # Keep same than stratified random sampling to see differences in area and uncertainties
    if Ni % Nipsu != 0:
        raise ValueError(f"Ni ({Ni}) must be divisible by Nipsu ({Nipsu}) for equal SSU allocation.")
    n_ssu = Ni // Nipsu # This is the number of SSUs within each PSU
    ssu_samples_gpkg = os.path.join(ts_outdir, 'SSU_samples.gpkg')
    draw_SSU_within_PSUs(crop_map_pred,grid_csv_path, n_ssu, ssu_samples_gpkg, seed, v= False)

    # Here comment on this is when we go on the ground to collecte reference data - instead, collecting from true_map_tif
    nodata_class = 0
    srs.extract_true_class_values(ssu_samples_gpkg, crop_map_true, ssu_samples_gpkg,nodata_class,False)

    # Compute PSU level proportions from sampling
    ts.compute_psu_proportions(grid_csv_path,ssu_samples_gpkg,crop_map_pred,strata,grid_csv_path,grid_gpkg_path,v=False)

    # COmpute metrics
    ts_metrics_csv = os.path.join(ts_outdir, 'two_stage_design_based_metrics.csv')
    metrics = ts.compute_metrics_2stage_design_based(grid_csv_path,nb_PSU_strata, strata, crop_map_pred, ts_metrics_csv)
    print(metrics)

    # Compute regression estimator metrics
    ts_metrics_regest_csv = os.path.join(ts_outdir, 'two_stage_regression_estimator_metrics.csv')
    metrics_regest = ts.compute_2stage_srs_regression_estimator_metrics(grid_csv_path,nb_PSU_strata,strata,psu_size_true,pixel_size, ts_metrics_regest_csv)
    print(metrics_regest)


if __name__ == "__main__":
    main()


