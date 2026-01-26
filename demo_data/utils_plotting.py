#!/usr/bin/env python
# coding: utf-8

import geopandas as gpd
import folium
from shapely.geometry import Point, LineString, Polygon, MultiPolygon


def plot_togo_layers_geom(layers,
                          color_col_list,
                          palette_list,
                          legend_name_list=None,
                          zoom_start=7,
                          map_height="400px",
                          map_width="100%"):
    """
    Plot multiple GeoDataFrame layers (any geometry) over Togo, each with its own color column and palette.

    Parameters
    ----------
    layers : list of GeoDataFrame
        List of GeoDataFrames to plot.
    color_col_list : list of str
        List of column names (one per layer) used for coloring.
    palette_list : list of dict
        List of palettes (one per layer), mapping class value to color.
    legend_name_list : list of str, optional
        List of legend titles per layer. Defaults to "Layer 1", "Layer 2", etc.
    """

    if legend_name_list is None:
        legend_name_list = [f"Layer {i + 1}" for i in range(len(layers))]

    # --- Load Togo boundary ---
    world = gpd.read_file(
        "https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip"
    )
    togo = world[world["ADMIN"] == "Togo"]
    togo = togo.to_crs("ESRI:102022")
    togo_4326 = togo.to_crs(epsg=4326)

    # --- Reproject layers ---
    layers_4326 = [gdf.to_crs(epsg=4326) for gdf in layers]

    # --- Create map ---
    bounds = togo_4326.total_bounds
    center = [(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2]
    m = folium.Map(location=center, zoom_start=zoom_start, tiles="OpenStreetMap",
                   width=map_width, height=map_height)

    # --- Add Togo boundary ---
    folium.GeoJson(
        togo_4326,
        name="Togo boundary",
        style_function=lambda x: {"color": "black", "weight": 2, "fill": False}
    ).add_to(m)

    # --- Add layers ---
    for i, gdf in enumerate(layers_4326):
        color_col = color_col_list[i]
        palette = palette_list[i]
        fg = folium.FeatureGroup(name=legend_name_list[i])
        for cls, color in palette.items():
            sub = gdf[gdf[color_col] == cls]
            for _, row in sub.iterrows():
                geom = row.geometry
                if isinstance(geom, Point):
                    folium.CircleMarker(
                        location=[geom.y, geom.x],
                        radius=4,
                        color=color,
                        fill=True,
                        fill_color=color,
                        fill_opacity=0.8,
                        popup=f"{color_col}: {cls}"
                    ).add_to(fg)
                elif isinstance(geom, LineString):
                    folium.PolyLine(
                        locations=[(y, x) for x, y in geom.coords],
                        color=color,
                        weight=3,
                        popup=f"{color_col}: {cls}"
                    ).add_to(fg)
                elif isinstance(geom, (Polygon, MultiPolygon)):
                    folium.GeoJson(
                        geom.__geo_interface__,
                        style_function=lambda x, c=color: {
                            "fillColor": c,
                            "color": c,
                            "weight": 2,
                            "fillOpacity": 0.5
                        },
                        popup=f"{color_col}: {cls}"
                    ).add_to(fg)
                else:
                    folium.GeoJson(
                        geom.__geo_interface__,
                        style_function=lambda x, c=color: {
                            "fillColor": c,
                            "color": c,
                            "weight": 2,
                            "fillOpacity": 0.5
                        },
                        popup=f"{color_col}: {cls}"
                    ).add_to(fg)
        fg.add_to(m)

    # --- Add legend ---
    legend_html = ""
    for i, palette in enumerate(palette_list):
        legend_name = legend_name_list[i]
        legend_html += f"""
        <div style="position: fixed; 
                    bottom:{50 + 110 * i}px; left: 50px; width: 150px; height: auto; 
                    background-color: white; z-index:9999; 
                    border:2px solid grey; padding: 10px;">
        <b>{legend_name}</b><br>
        """
        for k, v in palette.items():
            legend_html += f'<i style="background:{v};width:10px;height:10px;display:inline-block;"></i> {k}<br>'
        legend_html += "</div>"

    m.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl().add_to(m)

    return m

