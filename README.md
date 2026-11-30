# POUS: electricity outage analysis

Analyse county-level poweroutage.us (POUS) data to:
- identify outage events
- estimate events' duration and magnitude
- explore associations with storms

See below for a timeseries of a detected outage event in Goliad, Texas, 2017.

![](./example-event.png)

The [Snakefile](Snakefile) contains the working analysis pipeline, supported by
the Python helpers in [src/pous](src/pous). The [notebooks](notebooks) are
exploratory prototypes; use the Snakemake rules to run the analysis.

## Installation

From the repository root, create and activate the Python 3.11 environment:

```bash
micromamba create -f environment.yaml -y
micromamba activate POUS
```

Archive extraction requires the `unzip` command; PDF rulegraphs require Graphviz
(`dot`). Run all commands below from the repository root.

## Input data

Supply the following files under `data/input/`; the rules do not download them.
The `data/` directory is ignored by Git. Include the companion files for each
shapefile, such as `.dbf`, `.shx` and `.prj`.

| Path relative to `data/input/` | Purpose |
| --- | --- |
| `outage/POUS_Export_CountyByUtility_Hourly_{YEAR}04-{YEAR}10.zip` | One hourly POUS CSV archive per year, 2017–2022 |
| `counties/geometry/cb_2018_us_county_500k.shp` | US Census county boundaries |
| `counties/population/co-est2022-alldata.csv` | US Census 2022 county population estimates |
| `countries/ne_110m_admin_0_countries.shp` | Natural Earth country boundaries for plots and storm filtering |
| `states/state_codes.csv` | Plot labels: `state_fips_code`, `state_name`, `state_alpha_2_code` |
| `storm_tracks/IBTrACS.gpq` | Prepared storm tracks for storm matching |
| `max_wind_fields/IBTrACS_2017-2022.nc` | Prepared maximum wind fields for wind-speed analysis |

The storm and wind files are needed only for their respective branches.
POUS parsing expects UTF-16 CSVs with `RecordDateTime`, `CountyFIPS`,
`CustomersOut` and `CustomersTracked`. Utilities are aggregated by county/hour;
`OutageFraction` is `CustomersOut / CustomersTracked`, clipped to [0, 1].

## Workflow

This overview shows the main branches of the workflow.

```mermaid
flowchart TD
    A[extract_raw_outage_csv] --> B[parse_raw_outage_csv]
    B --> C[resample_outages]
    C --> E[identify_events]
    P[parse_county_population] --> E
    E --> F[plot_events_summary]
    E --> G[plot_events]
    C --> G
    E --> H[cluster_events]
    H --> I[plot_clusters]
    C --> I
    E --> J[cluster_events_by_storm]
    C --> J
    J --> K[plot_storm_events_bar_chart]
    J --> L[collate_event_duration_wind_speed]
    L --> M[plot_event_duration_against_wind_speed]
    J --> M
```

- `extract_raw_outage_csv` extracts each yearly POUS archive into a temporary CSV named by year.
- `parse_raw_outage_csv` aggregates utilities by county/hour, calculates outage fractions, and saves yearly Parquet tables.
- `resample_outages` combines the yearly tables, fills missing hourly records with zeros, and averages into the chosen time bins.
- `parse_county_population` extracts county names, FIPS codes, and 2022 population estimates from the Census CSV into a Parquet table.
- `identify_events` detects above-threshold outages separated by a two-day nominal period and records their duration, location, population, and magnitude.
- `plot_events_summary` plots event-frequency maps, duration histograms, and duration–magnitude density charts.
- `cluster_events_by_storm` matches events to buffered storm tracks in space and time, saving storm-level summaries, event data, and plots.
- `collate_event_duration_wind_speed` associates storm-linked county events with modelled maximum wind speeds at the nearest grid point.
- `plot_event_duration_against_wind_speed` plots outage duration against maximum wind speed using scatter and density charts, with a fitted linear trend.
- `plot_storm_events_bar_chart` compares the largest storm-induced outages by estimated person-hours of electricity supply lost.
- `plot_events` plots selected county-event time series with inferred outage durations overlaid.
- `cluster_events` uses DBSCAN to assign temporal and spatial cluster labels to outage events.
- `plot_clusters` plots selected event clusters as outage time series with inset maps of affected counties.

## Running the pipeline

Request an output path explicitly: there is no default `all` rule. For example,
use daily means and a 5% outage threshold (`1D/0.05`):

```bash
snakemake --cores 1 --dry-run data/output/outage/1D/0.05/events.pq
snakemake --cores 1 data/output/outage/1D/0.05/events.pq
snakemake --cores 1 data/output/outage/1D/0.05/event_duration_histogram.png
snakemake --cores 1 data/output/outage/1D/0.05/6/1.2/plots
snakemake --cores 1 data/output/outage/1D/0.05/storm_clusters_hours_lost.png
snakemake --cores 1 data/output/outage/1D/0.05/duration_wind_speed_scatter.png
```

Outputs live under `data/output/outage/`: yearly and resampled Parquet tables,
event tables, cluster tables, and PNG plots.

Path components set `RESAMPLE_FREQ`, `THRESHOLD`, and, for DBSCAN, `TIME_DAYS`
and `SPACE_DEG` (6 days and 1.2° above).  Change `YEARS` and fixed analysis
settings directly in the Snakefile.
